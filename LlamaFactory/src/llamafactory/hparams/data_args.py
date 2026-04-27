# Copyright 2025 HuggingFace Inc. and the LlamaFactory team.
#
# This code is inspired by the HuggingFace's transformers library.
# https://github.com/huggingface/transformers/blob/v4.40.0/examples/pytorch/language-modeling/run_clm.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional


@dataclass
class DataArguments:
    r"""Arguments pertaining to what data we are going to input our model for training and evaluation."""

    template: Optional[str] = field(
        default=None,
        metadata={"help": "Which template to use for constructing prompts in training and inference."},
    )
    dataset: Optional[str] = field(
        default=None,
        metadata={"help": "The name of dataset(s) to use for training. Use commas to separate multiple datasets."},
    )
    eval_dataset: Optional[str] = field(
        default=None,
        metadata={"help": "The name of dataset(s) to use for evaluation. Use commas to separate multiple datasets."},
    )
    dataset_dir: str = field(
        default="data",
        metadata={"help": "Path to the folder containing the datasets."},
    )
    media_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the folder containing the images, videos or audios. Defaults to `dataset_dir`."},
    )
    cutoff_len: int = field(
        default=2048,
        metadata={"help": "The cutoff length of the tokenized inputs in the dataset."},
    )
    train_on_prompt: bool = field(
        default=False,
        metadata={"help": "Whether or not to disable the mask on the prompt."},
    )
    mask_history: bool = field(
        default=False,
        metadata={"help": "Whether or not to mask the history and train on the last turn only."},
    )
    streaming: bool = field(
        default=False,
        metadata={"help": "Enable dataset streaming."},
    )
    buffer_size: int = field(
        default=16384,
        metadata={"help": "Size of the buffer to randomly sample examples from in dataset streaming."},
    )
    mix_strategy: Literal["concat", "interleave_under", "interleave_over"] = field(
        default="concat",
        metadata={"help": "Strategy to use in dataset mixing (concat/interleave) (undersampling/oversampling)."},
    )
    interleave_probs: Optional[str] = field(
        default=None,
        metadata={"help": "Probabilities to sample data from datasets. Use commas to separate multiple datasets."},
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "Overwrite the cached training and evaluation sets."},
    )
    preprocessing_batch_size: int = field(
        default=1000,
        metadata={"help": "The number of examples in one group in pre-processing."},
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the pre-processing."},
    )
    max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "For debugging purposes, truncate the number of examples for each dataset."},
    )
    eval_num_beams: Optional[int] = field(
        default=None,
        metadata={"help": "Number of beams to use for evaluation. This argument will be passed to `model.generate`"},
    )
    ignore_pad_token_for_loss: bool = field(
        default=True,
        metadata={"help": "Whether or not to ignore the tokens corresponding to the pad label in loss computation."},
    )
    val_size: float = field(
        default=0.0,
        metadata={"help": "Size of the validation set, should be an integer or a float in range `[0,1)`."},
    )
    eval_on_each_dataset: bool = field(
        default=False,
        metadata={"help": "Whether or not to evaluate on each dataset separately."},
    )
    packing: Optional[bool] = field(
        default=None,
        metadata={"help": "Enable sequences packing in training. Will automatically enable in pre-training."},
    )
    neat_packing: bool = field(
        default=False,
        metadata={"help": "Enable sequence packing without cross-attention."},
    )
    tool_format: Optional[str] = field(
        default=None,
        metadata={"help": "Tool format to use for constructing function calling examples."},
    )
    default_system: Optional[str] = field(
        default=None,
        metadata={"help": "Override the default system message in the template."},
    )
    enable_thinking: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether or not to enable thinking mode for reasoning models."},
    )
    tokenized_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Path to save or load the tokenized datasets. "
                "If tokenized_path not exists, it will save the tokenized datasets. "
                "If tokenized_path exists, it will load the tokenized datasets."
            )
        },
    )
    data_shared_file_system: bool = field(
        default=False,
        metadata={"help": "Whether or not to use a shared file system for the datasets."},
    )
    truncate_mode: Literal["drop", "cut"] = field(
        default="cut",
        metadata={"help": "The strategy to truncate samples longer than `cutoff_len`."},
    )
    block_length: Optional[int] = field(
        default=None,
        metadata={"help": "The block length for blockwise attention models."},
    )
    train_on_padding: bool = field(
        default=False,
        metadata={"help": "Whether or not to compute loss on padding tokens when using block_length."},
    )
    teacher_trajectory_dir: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Root directory that contains per-sample teacher trajectory files "
                "saved by save_teacher_trajectories_parallel.py. "
                "Expected layout: {teacher_trajectory_dir}/{sample_id}/reserved_logits.pt. "
                "When set together with neat_packing, the collator will load and pass "
                "teacher_logits to the model forward for offline distillation."
            )
        },
    )
    distill_step_weight: bool = field(
        default=True,
        metadata={
            "help": (
                "Ablation switch for offline distillation. "
                "When True (default), apply step-based per-token KL weights: tokens revealed "
                "at later denoising steps (higher step_map value) receive a larger gradient. "
                "Set to False to use uniform weights for all tokens (baseline KL)."
            )
        },
    )
    distill_eos_ce: bool = field(
        default=True,
        metadata={
            "help": (
                "Ablation switch for offline distillation. "
                "When True (default), add a hard-label cross-entropy loss on EOS token positions "
                "on top of the KL loss (P0 fix for EOS generation). "
                "Set to False to use pure KL loss only."
            )
        },
    )
    distill_kl_mode: str = field(
        default="forward",
        metadata={
            "help": (
                "KL direction for offline distillation. "
                "Choices: 'forward' (KL(teacher||student), mode-covering, default), "
                "'reverse' (KL(student||teacher), mode-seeking, produces sharper student "
                "distributions — better suited for dynamic-threshold decoding), "
                "'jsd' (Jensen–Shannon divergence, symmetric, bounded in [0, ln2], stable)."
            )
        },
    )
    distill_step0_weight: float = field(
        default=1.0,
        metadata={
            "help": (
                "Per-token KL weight for step-0 tokens in offline distillation. "
                "Step-0 tokens are revealed in the very first denoising pass under the same "
                "full-mask condition as the student, so the teacher and student distributions "
                "are nearly identical and the KL signal is near-zero. "
                "Reducing this value (e.g. 0.3) down-weights these redundant positions and "
                "concentrates gradient budget on tokens revealed at later steps. "
                "Only effective when distill_step_weight=True."
            )
        },
    )
    distill_eos_mode: str = field(
        default="both",
        metadata={
            "help": (
                "How to handle EOS token positions in offline distillation. "
                "Choices: "
                "'kl_upweight' — EOS receives ×10 weight in KL loss only; "
                "'ce_only'     — EOS has normal KL weight but gets an additional hard-label CE loss; "
                "'both'        — EOS gets ×10 KL upweight AND hard-label CE (default); "
                "'none'        — EOS is treated as an ordinary token (no special handling)."
            )
        },
    )
    block_diffusion_packing: bool = field(
        default=False,
        metadata={
            "help": (
                "Enable optimised packing for block-diffusion training. "
                "When true, the per-sample knapsack cost is computed as "
                "extended_len = prompt_len + 2 * response_len instead of original_len, "
                "so that sum(extended_len_i) <= cutoff_len. "
                "The model's prepare_for_bd_training will then use max_ext_len = seq_len "
                "(instead of 2 * seq_len), making FlexAttention process exactly cutoff_len tokens "
                "with near-zero padding waste. "
                "Set cutoff_len in the YAML to 2 * old_cutoff_len to maintain the same "
                "FlexAttention sequence length as the standard mode."
            )
        },
    )

    def __post_init__(self):
        def split_arg(arg):
            if isinstance(arg, str):
                return [item.strip() for item in arg.split(",")]
            return arg

        self.dataset = split_arg(self.dataset)
        self.eval_dataset = split_arg(self.eval_dataset)

        if self.media_dir is None:
            self.media_dir = self.dataset_dir

        if self.dataset is None and self.val_size > 1e-6:
            raise ValueError("Cannot specify `val_size` if `dataset` is None.")

        if self.eval_dataset is not None and self.val_size > 1e-6:
            raise ValueError("Cannot specify `val_size` if `eval_dataset` is not None.")

        if self.interleave_probs is not None:
            if self.mix_strategy == "concat":
                raise ValueError("`interleave_probs` is only valid for interleaved mixing.")

            self.interleave_probs = list(map(float, split_arg(self.interleave_probs)))
            if self.dataset is not None and len(self.dataset) != len(self.interleave_probs):
                raise ValueError("The length of dataset and interleave probs should be identical.")

            if self.eval_dataset is not None and len(self.eval_dataset) != len(self.interleave_probs):
                raise ValueError("The length of eval dataset and interleave probs should be identical.")

        if self.streaming and self.val_size > 1e-6 and self.val_size < 1:
            raise ValueError("Streaming mode should have an integer val size.")

        if self.streaming and self.max_samples is not None:
            raise ValueError("`max_samples` is incompatible with `streaming`.")

        if self.mask_history and self.train_on_prompt:
            raise ValueError("`mask_history` is incompatible with `train_on_prompt`.")

        if self.neat_packing:
            self.packing = True

        if self.block_diffusion_packing:
            self.packing = True
            self.neat_packing = True  # block_diffusion_packing implies neat_packing semantics

        if self.packing:
            self.cutoff_len -= 1  # avoid pad_to_multiple_of, needs improve

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
