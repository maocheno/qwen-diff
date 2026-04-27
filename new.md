# dChest_910C_renamed_improved 改动说明

本文档记录从 `dChest_910C_renamed` 到 `dChest_910C_renamed_improved` 的核心改动，
供后续将旧版代码迁移到新版时参考。

---

## 一、核心思路

**旧版**：Block Diffusion 训练时，将整条打包序列（含 Prompt + Response）全部翻倍，
形成 `[Noisy(Sample1), Clean(Sample1), Noisy(Sample2), Clean(Sample2), ...]` 的交错结构。
Prompt 中的视觉 tokens 也随之被复制，导致视觉编码器需要处理两倍的图像 patch，
注意力计算的序列长度同样翻倍（包含视觉 tokens 的那部分）。

**新版**：只对 Response 部分翻倍，Prompt（含视觉 tokens）只写入一次，
形成 `[Prompt | Noisy_Response | Clean_Response]` 的结构（per sample）。
视觉编码器仅运行一次，节省了约 `prompt_tokens / (prompt_tokens + response_tokens)` 比例的视觉计算量，
对于高分辨率医疗图像（单图 ~2870 tokens）收益显著。

---

## 二、modeling_MedVisor.py 改动

### 2.1 新增函数

#### `block_diff_mask_with_prompt(p, r, block_size, device)`（约第 299 行）

为 `[Prompt(p) | Noisy_Response(r) | Clean_Response(r)]` 单样本结构生成注意力 mask。

Mask 规则：
- **Prompt[i]**：Block-wise causal（块内双向，块间因果），与推理时 prefill 行为一致。
- **Noisy_Response[j]**（所在 block = `b`）：
  - 可见所有 Prompt tokens
  - 可见 Clean_Response 的 block `0..b-1`（严格 offset-block-causal，不含同块 clean）
  - 可见同 Noisy block 内所有 token（块内双向）
- **Clean_Response[j]**（所在 block = `b`）：
  - 可见所有 Prompt tokens
  - 可见 Clean_Response 的 block `0..b`（块间因果 + 块内双向）

> 旧版 `block_diff_mask` 无 Prompt 感知，且 Noisy 与 Clean 是交错分布的；
> 新版将 Prompt 单独提前，结构更清晰，且 Noisy block 看 clean 时用的是 **严格 offset**（`>`，不含同块），
> 与旧版 `M_OBC` 语义保持一致。

#### `block_attn_mask_with_prompt(sample_prompt_lens, sample_response_lens, block_size, device, max_len)`（约第 352 行）

在 batch 维度上拼装上述 per-sample mask，返回 `(bsz, max_len, max_len)` bool tensor，
超出各样本实际长度的位置填 False。

---

### 2.2 `prepare_for_bd_training` 重写（约第 1933 / 2026 行）

| 维度 | 旧版 | 新版 |
|------|------|------|
| 序列结构 | `[Noisy, Clean]` 交错，Prompt 也翻倍 | `[Prompt \| Noisy_R \| Clean_R]` 串联，Prompt 只写一次 |
| 输出序列长度 | `2 * seq_len` | `seq_len`（bd_packing 模式）或 `2 * seq_len`（legacy） |
| bd_packing 支持 | 无 | 有；`r_len == 0` 的纯 padding 样本直接跳过，末尾补一个 fake 样本占位 |
| 注意力 mask | `block_attn_mask`（无 Prompt 感知） | `block_attn_mask_with_prompt`（含 Prompt block-wise causal） |
| 位置 ID 写法 | scatter 到交错位置 | 按 `[Prompt \| Noisy_R \| Clean_R]` 顺序线性写入 |

新版 `prepare_for_bd_training` 关键逻辑：
```python
for s_len in num_tokens[i].tolist():
    p_len = ...   # prompt 长度
    r_len = ...   # response 长度

    if bd_packing and r_len == 0:
        src_ptr += s_len
        continue  # 跳过 padding-only 样本

    # 写 Prompt（一次）
    concat_inputs_ids[i, write_ptr:write_ptr+p_len] = inputs_ids[i, src_ptr:src_ptr+p_len]
    write_ptr += p_len

    # 写 Noisy Response
    concat_inputs_ids[i, write_ptr:write_ptr+r_len] = noisy_inputs_ids[i, rsp_src:rsp_src+r_len]
    logits_to_keep[i, write_ptr:write_ptr+r_len] = logits_to_keep_half[i, rsp_src:rsp_src+r_len]
    write_ptr += r_len

    # 写 Clean Response（复制原始）
    concat_inputs_ids[i, write_ptr:write_ptr+r_len] = inputs_ids[i, rsp_src:rsp_src+r_len]
    write_ptr += r_len

# 末尾 padding fake 样本
if bd_packing and remaining > 0:
    row_plens.append(remaining); row_rlens.append(0)
```

---

### 2.3 `forward` 改动（训练分支，约第 2124 行）

旧版在 forward 中额外调用 `expand_vision_inputs_for_bd` 将视觉 patch 翻倍；
**新版删除了这一步**，视觉输入原样透传，视觉编码器只运行一次。

```python
# 旧版（删除）
pixel_values, pixel_values_videos, image_grid_thw, video_grid_thw = \
    self.expand_vision_inputs_for_bd(...)

# 新版（不调用，直接透传原始 pixel_values）
```

---

### 2.4 `block_diffusion_packing` config 开关

新版 `prepare_for_bd_training` 中读取 `self.config.block_diffusion_packing`（bool）：
- `True`：bd_packing 模式，`max_ext_len = seq_len`，配合 LLaMA-Factory 的打包逻辑使用。
- `False`（默认/legacy）：`max_ext_len = 2 * seq_len`，向后兼容旧训练脚本。

---

## 三、LLaMA-Factory 配套改动

### 3.1 `data_args` 新增字段（`hparams/data_args.py`）

```python
block_diffusion_packing: bool = False
```

在 yaml 中启用：
```yaml
block_diffusion_packing: true
```

### 3.2 `supervised.py` 打包逻辑（`data/processor/supervised.py`）

开启 `block_diffusion_packing` 后，贪婪打包时对每条 sample 的**有效长度**按以下方式计算：

```python
# 旧版
effective_len = len(input_ids)   # prompt + response

# 新版（bd_packing 模式）
effective_len = p_len + 2 * r_len  # prompt + 2 * response
```

打包 bin 的容量上限仍为 `cutoff_len`，但 `cutoff_len` 的含义变为：
**模型 forward 实际处理的序列长度**（= `prompt + 2 * response` 之和），
因此 yaml 中 `cutoff_len` 无需额外调大（它本身就对应最终 extended 长度的 budget）。

传入 `collator` 和模型 forward 的 packed 序列长度仍为 `prompt + response`（未 extend），
`extend` 操作在模型 forward 内部完成。

### 3.3 block-size padding（`data/processor/supervised.py` ~第 89 行）

开启 `block_diffusion_packing` 时，padding 到 block_size 整数倍的对象应为
**extended 长度**（`p_len + 2 * r_len`），而非原始 `len(input_ids)`：

```python
# 旧版（仅按原始长度 pad）
pad_len = (block_length - len(input_ids) % block_length) % block_length

# 新版（bd_packing 时按 extended 长度计算）
ext_len = p_len + 2 * r_len
pad_len = (block_length - ext_len % block_length) % block_length
# 然后对 input_ids（原始空间）补 pad_len 个 pad_token
```

---

## 四、迁移检查清单

将旧版代码迁移到新版时，按以下顺序逐项确认：

- [ ] 新增 `block_diff_mask_with_prompt` 和 `block_attn_mask_with_prompt` 两个函数
- [ ] `prepare_for_bd_training` 改为 `[Prompt | Noisy_R | Clean_R]` 线性写入逻辑
- [ ] `forward` 训练分支中删除 `expand_vision_inputs_for_bd` 的调用
- [ ] `config` 支持 `block_diffusion_packing` 字段
- [ ] LLaMA-Factory `data_args` 添加 `block_diffusion_packing: bool = False`
- [ ] `supervised.py` 打包时对 bd_packing 模式使用 `p_len + 2 * r_len` 作为有效长度
- [ ] `supervised.py` block-size padding 时使用 extended 长度对齐
- [ ] yaml 配置添加 `block_diffusion_packing: true` 并确认 `cutoff_len` 等于期望的 extended 序列上限
