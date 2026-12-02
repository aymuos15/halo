"""A random-init tiny Qwen3 checkpoint with an offline word-level tokenizer whose chat template renders tools in the
hermes ``<tool_call>`` format, built from a config with no download, for the in-process chat backend's CPU tests."""

from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from tests.common.models import TINY_QWEN3_CONFIG
from tests.common.tiny_models import padded_vocab_size, word_level_tokenizer

TOOL_CHAT_TEMPLATE = (
    "{% if tools %}<tools> {% for tool in tools %}{{ tool.function.name }} {% endfor %}</tools> "
    "<tool_call> {% endif %}{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)
_NAMED_WORDS = ("user", "assistant", "system", "tool", "ls", "rm", "cp", "mkdir", "DONE", "STATUS", "CHANGES", "none")
# Filled to the model's padded vocabulary, so every id the random model samples decodes to a word.
_WORDS = _NAMED_WORDS + tuple(f"w{i}" for i in range(126 - len(_NAMED_WORDS)))
# The prompts the tests render reach a few hundred words, past TINY_QWEN3_CONFIG's position budget.
_MAX_POSITIONS = 4096


def _tool_chat_tokenizer():
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.chat_template = TOOL_CHAT_TEMPLATE
    return tokenizer


def build_tiny_tool_chat_checkpoint(out_dir: Path, *, seed: int = 0) -> Path:
    torch.manual_seed(seed)
    tokenizer = _tool_chat_tokenizer()
    config = Qwen3Config(
        **{**TINY_QWEN3_CONFIG, "vocab_size": padded_vocab_size(tokenizer), "max_position_embeddings": _MAX_POSITIONS},
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen3ForCausalLM(config)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir


def build_tiny_lora_adapter(base_dir: Path, out_dir: Path, *, seed: int = 0) -> Path:
    """A LoRA adapter on ``base_dir`` with random ``lora_B`` weights, so applying it changes what the model generates."""
    torch.manual_seed(seed)
    model = Qwen3ForCausalLM.from_pretrained(base_dir)
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.5)
    peft_model.save_pretrained(out_dir)
    _tool_chat_tokenizer().save_pretrained(out_dir)
    return out_dir
