from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache


def resolve_mask_id(model, tokenizer, override: Optional[int] = None) -> int:
    if override is not None:
        return int(override)
    mask_id = getattr(getattr(model, "config", None), "mask_token_id", None)
    if mask_id is not None:
        return int(mask_id)
    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is not None:
        return int(mask_id)
    ids = tokenizer("<|MASK|>", add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError("Cannot determine mask_id. Pass mask_id explicitly.")
    return int(ids[0])


def trim_diffusion_ids(generated_ids: torch.Tensor, eos_token_id=None, mask_id: Optional[int] = None) -> torch.Tensor:
    stop_ids = []
    if eos_token_id is not None:
        if isinstance(eos_token_id, (list, tuple, set)):
            stop_ids.extend(int(token_id) for token_id in eos_token_id)
        else:
            stop_ids.append(int(eos_token_id))
    if mask_id is not None:
        stop_ids.append(int(mask_id))

    stop_positions = []
    for token_id in stop_ids:
        positions = (generated_ids == token_id).nonzero(as_tuple=True)[0]
        if positions.numel() > 0:
            stop_positions.append(int(positions[0].item()))
    if stop_positions:
        generated_ids = generated_ids[: min(stop_positions)]
    return generated_ids


def create_block_diffusion_mask(num_blocks: int, block_length: int, device) -> torch.Tensor:
    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=device))
    full_mask = block_mask.repeat_interleave(block_length, dim=0).repeat_interleave(block_length, dim=1)
    return full_mask[None, None, :, :]


def get_num_transfer_tokens(block_length: int, steps: int) -> torch.Tensor:
    base = block_length // steps
    remainder = block_length % steps
    num_transfer_tokens = torch.zeros(steps, dtype=torch.int64) + base
    num_transfer_tokens[:remainder] += 1
    return num_transfer_tokens


def sample_with_temperature_topk_topp(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0):
    batch_size, seq_len, vocab_size = logits.shape
    logits_2d = logits.reshape(-1, vocab_size)

    if temperature == 0:
        tokens = torch.argmax(logits_2d, dim=-1, keepdim=True)
        probs = F.softmax(logits_2d, dim=-1)
        token_probs = torch.gather(probs, -1, tokens)
    else:
        logits_scaled = logits_2d / temperature
        if top_k > 0:
            values, _ = torch.topk(logits_scaled, top_k)
            logits_scaled = torch.where(logits_scaled < values[:, -1:], float("-inf"), logits_scaled)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_mask = cumulative_probs > top_p
            sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
            sorted_mask[:, 0] = False
            mask_indices = torch.scatter(torch.zeros_like(logits_scaled, dtype=torch.bool), -1, sorted_indices, sorted_mask)
            logits_scaled = logits_scaled.masked_fill(mask_indices, float("-inf"))
        probs = F.softmax(logits_scaled, dim=-1)
        tokens = torch.multinomial(probs, num_samples=1)
        token_probs = torch.gather(probs, -1, tokens)

    return tokens.view(batch_size, seq_len), token_probs.view(batch_size, seq_len)


def _remask(cur_x: torch.Tensor, mask_index: torch.Tensor, x0: torch.Tensor, x0_p: torch.Tensor, n_transfer, strategy: str, threshold: float) -> torch.Tensor:
    n_transfer = int(n_transfer.item()) if isinstance(n_transfer, torch.Tensor) else int(n_transfer)
    transfer_index = torch.zeros_like(cur_x, dtype=torch.bool)

    for j in range(cur_x.shape[0]):
        if not mask_index[j].any():
            continue

        if strategy == "sequential":
            mask_positions = mask_index[j].nonzero(as_tuple=True)[0]
            k = min(n_transfer, len(mask_positions))
            transfer_index[j, mask_positions[:k]] = True
        elif strategy == "low_confidence_static":
            confidence = torch.where(mask_index[j], x0_p[j], torch.tensor(-torch.inf, device=cur_x.device))
            num_masks = mask_index[j].sum().item()
            k = min(n_transfer, num_masks)
            if k > 0 and not torch.all(torch.isinf(confidence)):
                _, idx = torch.topk(confidence, k)
                transfer_index[j, idx] = True
        elif strategy == "low_confidence_dynamic":
            confidence = torch.where(mask_index[j], x0_p[j], torch.tensor(-torch.inf, device=cur_x.device))
            high_conf = confidence > threshold
            if high_conf.sum() >= n_transfer:
                transfer_index[j] = high_conf
            else:
                num_masks = mask_index[j].sum().item()
                k = min(n_transfer, num_masks)
                if k > 0:
                    _, idx = torch.topk(confidence, k)
                    transfer_index[j, idx] = True
        else:
            raise ValueError(f"Unknown remasking strategy: {strategy}")

    return transfer_index


@torch.no_grad()
def echo_generate(
    model,
    inputs,
    mask_id: int,
    tokenizer,
    gen_length: int = 512,
    block_length: int = 4,
    denoising_steps: int = 1,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    remasking_strategy: str = "low_confidence_dynamic",
    confidence_threshold: float = 0.85,
    fused_decode: bool = True,
):
    model.eval()

    input_ids = inputs["input_ids"]
    pixel_values = inputs.get("pixel_values", None)
    image_grid_thw = inputs.get("image_grid_thw", None)
    pixel_values_videos = inputs.get("pixel_values_videos", None)
    video_grid_thw = inputs.get("video_grid_thw", None)

    prompt_length = input_ids.shape[1]
    num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
    total_length = num_blocks * block_length

    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :prompt_length] = input_ids

    kv_cache = DynamicCache()
    global_attn_mask = create_block_diffusion_mask(num_blocks, block_length, model.device)

    prefill_mask = global_attn_mask[:, :, :prompt_length, :prompt_length]
    model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=prefill_mask,
        past_key_values=kv_cache,
        use_cache=True,
        store_kv=True,
    )
    prefill_blocks = prompt_length // block_length
    aligned_prefill_len = prefill_blocks * block_length
    if aligned_prefill_len < prompt_length:
        kv_cache.crop(aligned_prefill_len)

    num_transfer_tokens = get_num_transfer_tokens(block_length, denoising_steps).to(model.device)
    use_fused = fused_decode and denoising_steps == 1

    if use_fused:
        prev_finalized_x = None
        for num_block in range(prefill_blocks, num_blocks):
            block_start = num_block * block_length
            block_end = (num_block + 1) * block_length
            if block_start >= total_length:
                break

            cur_x = x[:, block_start:block_end].clone()
            cache_position = torch.arange(block_start, block_end, device=model.device, dtype=torch.long)
            mask_index = cur_x == mask_id

            if mask_index.sum() == 0:
                cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    cache_position=cache_position,
                    past_key_values=kv_cache,
                    use_cache=True,
                    store_kv=True,
                )
                prev_finalized_x = cur_x
                x[:, block_start:block_end] = cur_x
                continue

            if prev_finalized_x is not None:
                prev_block_start = block_start - block_length
                combined_input = torch.cat([prev_finalized_x, cur_x], dim=1)
                combined_cache_pos = torch.arange(prev_block_start, block_end, device=model.device, dtype=torch.long)
                combined_attn_mask = global_attn_mask[:, :, prev_block_start:block_end, :block_end]
                outputs = model(
                    input_ids=combined_input,
                    attention_mask=combined_attn_mask,
                    cache_position=combined_cache_pos,
                    past_key_values=kv_cache,
                    use_cache=True,
                    store_kv=True,
                    store_kv_len=block_length,
                )
                logits = outputs.logits[:, -block_length:]
            else:
                cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                outputs = model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    cache_position=cache_position,
                    past_key_values=kv_cache,
                    use_cache=True,
                    store_kv=False,
                )
                logits = outputs.logits

            x0, x0_p = sample_with_temperature_topk_topp(logits, temperature=temperature, top_k=top_k, top_p=top_p)
            transfer_index = _remask(cur_x, mask_index, x0, x0_p, num_transfer_tokens[0], remasking_strategy, confidence_threshold)
            cur_x[transfer_index] = x0[transfer_index]

            prev_finalized_x = cur_x.clone()
            x[:, block_start:block_end] = cur_x

            valid_start = max(0, prompt_length - block_start)
            if valid_start < cur_x.shape[1] and tokenizer.eos_token_id is not None and (cur_x[:, valid_start:] == tokenizer.eos_token_id).any().item():
                break
    else:
        for num_block in range(prefill_blocks, num_blocks):
            block_start = num_block * block_length
            block_end = (num_block + 1) * block_length
            if block_start >= total_length:
                break

            cur_x = x[:, block_start:block_end].clone()
            cache_position = torch.arange(block_start, block_end, device=model.device, dtype=torch.long)

            for step in range(denoising_steps + 1):
                mask_index = cur_x == mask_id

                if mask_index.sum() == 0:
                    cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                    model(
                        input_ids=cur_x,
                        attention_mask=cur_attn_mask,
                        cache_position=cache_position,
                        past_key_values=kv_cache,
                        use_cache=True,
                        store_kv=True,
                    )
                    break

                cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                outputs = model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    cache_position=cache_position,
                    past_key_values=kv_cache,
                    use_cache=True,
                    store_kv=False,
                )
                logits = outputs.logits

                x0, x0_p = sample_with_temperature_topk_topp(logits, temperature=temperature, top_k=top_k, top_p=top_p)
                transfer_index = _remask(cur_x, mask_index, x0, x0_p, num_transfer_tokens[step], remasking_strategy, confidence_threshold)
                cur_x[transfer_index] = x0[transfer_index]

            x[:, block_start:block_end] = cur_x

            valid_start = max(0, prompt_length - block_start)
            if valid_start < cur_x.shape[1] and tokenizer.eos_token_id is not None and (cur_x[:, valid_start:] == tokenizer.eos_token_id).any().item():
                break

    return x


@torch.no_grad()
def block_diffusion_generate_vl(
    model,
    inputs,
    mask_id: int,
    gen_length: int = 128,
    block_length: int = 8,
    denoising_steps: int = 8,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    remasking_strategy: str = "low_confidence_dynamic",
    confidence_threshold: float = 0.85,
    stopping_criteria_idx: Optional[Sequence[int]] = None,
    use_cache: bool = True,
):
    model.eval()

    input_ids = inputs["input_ids"]
    pixel_values = inputs.get("pixel_values", None)
    image_grid_thw = inputs.get("image_grid_thw", None)
    pixel_values_videos = inputs.get("pixel_values_videos", None)
    video_grid_thw = inputs.get("video_grid_thw", None)

    prompt_length = input_ids.shape[1]
    num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
    total_length = num_blocks * block_length

    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :prompt_length] = input_ids

    past_key_values = DynamicCache() if use_cache else None
    global_attn_mask = create_block_diffusion_mask(num_blocks, block_length, model.device)

    if use_cache:
        prefill_mask = global_attn_mask[:, :, :prompt_length, :prompt_length]
        model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=prefill_mask,
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
        )
        prefill_blocks = prompt_length // block_length
        aligned_prefill_len = prefill_blocks * block_length
        if aligned_prefill_len < prompt_length:
            past_key_values.crop(aligned_prefill_len)
    else:
        prefill_blocks = prompt_length // block_length

    num_transfer_tokens = get_num_transfer_tokens(block_length, denoising_steps).to(model.device)

    for num_block in range(prefill_blocks, num_blocks):
        block_start = num_block * block_length
        block_end = (num_block + 1) * block_length
        if block_start >= total_length:
            break

        cur_x = x[:, block_start:block_end].clone()
        cache_position = torch.arange(block_start, block_end, device=model.device, dtype=torch.long)

        for step in range(denoising_steps + 1):
            mask_index = cur_x == mask_id

            if mask_index.sum() == 0:
                if use_cache:
                    cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                    model(
                        input_ids=cur_x,
                        attention_mask=cur_attn_mask,
                        cache_position=cache_position,
                        past_key_values=past_key_values,
                        use_cache=True,
                        store_kv=True,
                    )
                break

            if use_cache:
                cur_attn_mask = global_attn_mask[:, :, block_start:block_end, :block_end]
                outputs = model(
                    input_ids=cur_x,
                    attention_mask=cur_attn_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=False,
                )
                logits = outputs.logits
            else:
                full_input = x[:, :block_end].clone()
                full_input[:, block_start:block_end] = cur_x
                context_mask = global_attn_mask[:, :, :block_end, :block_end]
                outputs = model(
                    input_ids=full_input,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos,
                    video_grid_thw=video_grid_thw,
                    attention_mask=context_mask,
                    past_key_values=None,
                    use_cache=False,
                    store_kv=False,
                )
                logits = outputs.logits[:, block_start:block_end]

            x0, x0_p = sample_with_temperature_topk_topp(logits, temperature=temperature, top_k=top_k, top_p=top_p)
            transfer_index = _remask(cur_x, mask_index, x0, x0_p, num_transfer_tokens[step], remasking_strategy, confidence_threshold)
            cur_x[transfer_index] = x0[transfer_index]

        x[:, block_start:block_end] = cur_x

        if stopping_criteria_idx is not None:
            valid_start_idx = prompt_length - block_start if block_start < prompt_length else 0
            if valid_start_idx < cur_x.shape[1]:
                new_tokens = cur_x[:, valid_start_idx:]
                if any((new_tokens == stop_idx).any().item() for stop_idx in stopping_criteria_idx):
                    break

    return x
