"""Local LLM question writer: a small instruct model on CPU (extra: smolvec[local])."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from smolvec.errors import ConfigError
from smolvec.questions.base import INSTRUCTION, LLMWriter

# Chosen by scripts/bench_writers.py (docs/benchmarks.md, Phase 4).
DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Seconds per question on a laptop CPU, for the pre-flight (measured by the benchmark).
SECONDS_PER_QUESTION = {
    "Qwen/Qwen2.5-0.5B-Instruct": 5.0,
    "Qwen/Qwen2.5-1.5B-Instruct": 40.0,
}
DEFAULT_SECONDS_PER_QUESTION = 30.0
MAX_NEW_TOKENS = 48
SYSTEM = INSTRUCTION + " Reply with the question only."

Generator = Callable[[list[str], bool], list[str]]


def prompt_messages(text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Text:\n{text}"},
    ]


class LocalWriter(LLMWriter):
    name = "local"
    remote = False

    def __init__(self, model: str, generator: Generator) -> None:
        super().__init__()
        self.model = model
        self._generator = generator

    def generate(self, texts: list[str], sample: bool) -> list[str]:
        return self._generator(texts, sample)


def transformers_generator(model_name: str, batch_size: int = 8, seed: int = 0) -> Generator:
    """Greedy (or sampled, for retries) generation with a transformers chat model on CPU."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ConfigError(
            "The local question writer needs transformers and torch: pip install 'smolvec[local]'"
        ) from e
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm: Any = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    lm.eval()
    gen = torch.Generator().manual_seed(seed)

    def run(texts: list[str], sample: bool) -> list[str]:
        out: list[str] = []
        for start in range(0, len(texts), batch_size):
            prompts = [
                tok.apply_chat_template(
                    prompt_messages(t), tokenize=False, add_generation_prompt=True
                )
                for t in texts[start : start + batch_size]
            ]
            enc = tok(prompts, return_tensors="pt", padding=True)
            kw: dict[str, Any] = {
                "max_new_tokens": MAX_NEW_TOKENS,
                "pad_token_id": tok.pad_token_id,
            }
            if sample:
                torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=gen)))
                kw.update(do_sample=True, temperature=0.8, top_p=0.95)
            else:
                kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.no_grad():
                ids = lm.generate(**enc, **kw)
            new = ids[:, enc["input_ids"].shape[1] :]
            out.extend(tok.batch_decode(new, skip_special_tokens=True))
        return out

    return run


def load_local(model: str = DEFAULT_LOCAL_MODEL, generator: Generator | None = None) -> LocalWriter:
    return LocalWriter(model, generator or transformers_generator(model))


def local_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def local_seconds(model: str, n: int) -> float:
    """Rough time to write `n` questions (retries add ~10%)."""
    return 1.1 * n * SECONDS_PER_QUESTION.get(model, DEFAULT_SECONDS_PER_QUESTION)


def budget_chunks(model: str, requested: int, budget_minutes: float, minimum: int) -> int:
    """How many chunks the local writer gets: as many as fit in the time budget, at least
    `minimum`, at most `requested` (CPU-only laptops are the normal case)."""
    per = 1.1 * SECONDS_PER_QUESTION.get(model, DEFAULT_SECONDS_PER_QUESTION)
    fit = int(budget_minutes * 60 / per)
    return max(min(minimum, requested), min(requested, fit))
