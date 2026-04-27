from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

from lmms_eval.api.instance import Instance
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.qwen.d_qwen3_vl_diffusion import (
    block_diffusion_generate_vl,
    echo_generate,
    resolve_mask_id,
    trim_diffusion_ids,
)
from lmms_eval.models.simple.qwen3_vl import Qwen3_VL


@register_model("d_qwen3_vl")
class D_Qwen3_VL(Qwen3_VL):
    DEFAULT_GEN_KWARGS = {
        "max_new_tokens": 512,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 0,
    }

    def __init__(
        self,
        pretrained: str = "/data/share/250911/checkpint-qwen/checkpoint-1500",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "cuda",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 2250000,
        total_pixels: Optional[int] = None,
        max_num_frames: int = 32,
        fps: Optional[float] = None,
        system_prompt: Optional[str] = "You are a helpful assistant.",
        interleave_visuals: Optional[bool] = False,
        enable_thinking: Optional[bool] = None,
        reasoning_prompt: Optional[str] = None,
        diffusion_mode: str = "echo",
        gen_length: int = 512,
        block_length: int = 4,
        denoising_steps: int = 1,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        remasking_strategy: str = "low_confidence_dynamic",
        confidence_threshold: float = 0.85,
        fused_decode: bool = False,
        mask_id: Optional[int] = None,
        torch_dtype: Union[str, torch.dtype] = "bfloat16",
        **kwargs,
    ) -> None:
        super(Qwen3_VL, self).__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        if int(batch_size) != 1:
            raise ValueError("d_qwen3_vl currently supports batch_size=1 because block-diffusion decoding is single-sample.")
        if diffusion_mode not in {"echo", "block"}:
            raise ValueError("diffusion_mode must be either 'echo' or 'block'")

        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        dtype = self._resolve_torch_dtype(torch_dtype)
        self._model = AutoModelForCausalLM.from_pretrained(
            pretrained,
            torch_dtype=dtype,
            device_map=self.device_map,
            trust_remote_code=True,
        ).eval()

        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.max_num_frames = max_num_frames
        self.fps = fps
        self.enable_thinking = enable_thinking
        self.reasoning_prompt = reasoning_prompt.replace("\\n", "\n") if reasoning_prompt else None

        self.processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=True, max_pixels=max_pixels, min_pixels=min_pixels)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=True)
        self.system_prompt = system_prompt
        self.interleave_visuals = interleave_visuals

        self._config = self.model.config
        self._max_length = 2048
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self.diffusion_mode = diffusion_mode
        self.gen_length = int(gen_length)
        self.block_length = int(block_length)
        self.denoising_steps = int(denoising_steps)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.remasking_strategy = remasking_strategy
        self.confidence_threshold = float(confidence_threshold)
        self.fused_decode = fused_decode
        self.mask_id = resolve_mask_id(self.model, self.tokenizer, mask_id)

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @staticmethod
    def _resolve_torch_dtype(torch_dtype: Union[str, torch.dtype]) -> torch.dtype:
        if isinstance(torch_dtype, torch.dtype):
            return torch_dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if torch_dtype not in dtype_map:
            raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")
        return dtype_map[torch_dtype]

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for d_qwen3_vl")

    def _diffusion_kwargs(self, gen_kwargs):
        current = dict(gen_kwargs)
        gen_length = current.get("gen_length", current.get("max_new_tokens", self.gen_length))
        return {
            "gen_length": int(gen_length),
            "block_length": int(current.get("block_length", self.block_length)),
            "denoising_steps": int(current.get("denoising_steps", self.denoising_steps)),
            "temperature": float(current.get("temperature", self.temperature)),
            "top_k": int(current.get("top_k", self.top_k)),
            "top_p": float(current.get("top_p", self.top_p)),
            "remasking_strategy": current.get("remasking_strategy", self.remasking_strategy),
            "confidence_threshold": float(current.get("confidence_threshold", self.confidence_threshold)),
            "fused_decode": current.get("fused_decode", self.fused_decode),
            "use_cache": current.get("use_cache", self.use_cache),
        }

    def _generate_diffusion(self, inputs, gen_kwargs):
        diffusion_kwargs = self._diffusion_kwargs(gen_kwargs)
        if self.diffusion_mode == "echo":
            return echo_generate(
                model=self.model,
                inputs=inputs,
                mask_id=self.mask_id,
                tokenizer=self.tokenizer,
                gen_length=diffusion_kwargs["gen_length"],
                block_length=diffusion_kwargs["block_length"],
                denoising_steps=diffusion_kwargs["denoising_steps"],
                temperature=diffusion_kwargs["temperature"],
                top_k=diffusion_kwargs["top_k"],
                top_p=diffusion_kwargs["top_p"],
                remasking_strategy=diffusion_kwargs["remasking_strategy"],
                confidence_threshold=diffusion_kwargs["confidence_threshold"],
                fused_decode=diffusion_kwargs["fused_decode"],
            )

        stopping_ids = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else None
        return block_diffusion_generate_vl(
            model=self.model,
            inputs=inputs,
            mask_id=self.mask_id,
            gen_length=diffusion_kwargs["gen_length"],
            block_length=diffusion_kwargs["block_length"],
            denoising_steps=diffusion_kwargs["denoising_steps"],
            temperature=diffusion_kwargs["temperature"],
            top_k=diffusion_kwargs["top_k"],
            top_p=diffusion_kwargs["top_p"],
            remasking_strategy=diffusion_kwargs["remasking_strategy"],
            confidence_threshold=diffusion_kwargs["confidence_threshold"],
            stopping_criteria_idx=stopping_ids,
            use_cache=diffusion_kwargs["use_cache"],
        )

    def _decode_diffusion_output(self, output_ids, inputs, until=None):
        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, prompt_len:]
        generated_ids = trim_diffusion_ids(generated_ids, eos_token_id=self.tokenizer.eos_token_id, mask_id=self.mask_id)
        ans = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if until:
            for term in until:
                if len(term) > 0:
                    ans = ans.split(term)[0]
        return ans, int(generated_ids.shape[0])

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = self._build_collator(requests, _collate)
        chunks = list(re_ords.get_batched(n=self.batch_size, batch_fn=None))

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._preprocess_chunk, chunks[0]) if chunks else None

            for idx in range(len(chunks)):
                inputs, contexts, gen_kwargs, until = future.result()

                if idx + 1 < len(chunks):
                    future = executor.submit(self._preprocess_chunk, chunks[idx + 1])

                if self.device_map == "auto":
                    inputs = inputs.to("cuda")
                else:
                    inputs = inputs.to(self.device)

                output_ids = self._generate_diffusion(inputs, gen_kwargs)
                ans, _ = self._decode_diffusion_output(output_ids, inputs, until)
                ans = self._strip_thinking(ans)
                res.append(ans)
                self.cache_hook.add_partial("generate_until", (contexts[0], gen_kwargs), ans)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def _build_collator(self, requests, collate_fn):
        from lmms_eval import utils

        return utils.Collator([reg.args for reg in requests], collate_fn, grouping=True)
