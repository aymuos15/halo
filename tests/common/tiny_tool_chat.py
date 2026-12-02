"""A random-init tiny Qwen3 checkpoint with an offline word-level tokenizer whose chat template renders tools in the
hermes ``<tool_call>`` format, built from a config with no download, and a scripted model that writes fixed turns
through ``generate``, for the in-process chat backend's CPU tests."""

from collections.abc import Sequence
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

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


TOOL_CALL_TOKENS = ("<tool_call>", "</tool_call>")


class ScriptedChatConfig(PretrainedConfig):
    model_type = "halo_scripted_chat"


class ScriptedChatModel(PreTrainedModel, GenerationMixin):
    """Writes ``turns[i]`` (token ids) as the reply to a prompt holding ``i`` earlier assistant turns, then its EOS:
    each step's logits pick the next scripted id, so ``generate`` runs its own loop, padding and stopping. EOS is the
    runner-up at every step, so a penalty that boosts it shows."""

    config_class = ScriptedChatConfig

    def __init__(self, config: ScriptedChatConfig, turns: Sequence[Sequence[int]], assistant_id: int, eos_id: int):
        super().__init__(config)
        self.turns = [list(turn) for turn in turns]
        self.assistant_id = assistant_id
        self.eos_id = eos_id
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def prepare_inputs_for_generation(self, input_ids, attention_mask=None, **kwargs):
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def forward(self, input_ids, attention_mask=None, **kwargs) -> CausalLMOutputWithPast:
        logits = torch.full((*input_ids.shape, self.config.vocab_size), -1e4)
        for row, ids in enumerate(input_ids.tolist()):
            starts = [i for i, token in enumerate(ids) if token == self.assistant_id]
            turn, written = self.turns[len(starts) - 1], len(ids) - starts[-1] - 1
            logits[row, -1, self.eos_id] = 0.5
            logits[row, -1, turn[written] if written < len(turn) else self.eos_id] = 1.0
        return CausalLMOutputWithPast(logits=logits)


def build_scripted_tool_chat(turns: Sequence[str]):
    """``(model, tokenizer)``: a tokenizer with ``<tool_call>`` and ``</tool_call>`` as special tokens and each turn
    piece as one token, and a model whose ``i``-th reply is turn ``i``, its pieces split on those markers."""
    tokenizer = _tool_chat_tokenizer()
    tokenizer.add_special_tokens({"additional_special_tokens": list(TOOL_CALL_TOKENS)})
    pieces = [[p for p in _split_markers(turn) if p.strip()] for turn in turns]
    tokenizer.add_tokens(sorted({p for turn in pieces for p in turn} - set(TOOL_CALL_TOKENS)))
    ids = [[tokenizer.convert_tokens_to_ids(p) for p in turn] for turn in pieces]
    config = ScriptedChatConfig(
        vocab_size=len(tokenizer), eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id
    )
    model = ScriptedChatModel(config, ids, tokenizer.convert_tokens_to_ids("assistant"), tokenizer.eos_token_id)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return model.eval(), tokenizer


def _split_markers(text: str) -> list[str]:
    for marker in TOOL_CALL_TOKENS:
        text = text.replace(marker, f"\0{marker}\0")
    return text.split("\0")
