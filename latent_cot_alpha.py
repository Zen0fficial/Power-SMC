"""Fresh latent-CoT alpha inference on top of the upstream Power-SMC sampler.

This module deliberately does not reuse the previous alpha-inference algorithm.
It keeps only practical project plumbing: local JSON/JSONL QA loading, prompt
formatting, and model-id resolution.  The inference loop is:

1. build or reuse a Power-SMC particle bank for each prompt;
2. sample latent CoT prefixes from the bank after teacher-forcing the observed
   answer text;
3. sample alpha given the latent completions using a Liang-Jin Monte Carlo MH
   ratio for the remaining sequence-level normalizers.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from constants import BASE, COT, PROMPT
from smc_samp_utils import SMCSamplingConfig, smc_power_sample_memopt


MODEL_NAME_MAP = {
    "qwen": "Qwen/Qwen2.5-7B",
    "qwen_instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen_math": "Qwen/Qwen2.5-Math-7B",
    "qwen_math_grpo": "stellalisy/rethink_rlvr_reproduce-ground_truth-qwen2.5_math_7b-lr5e-7-kl0.00-step150",
    "phi": "microsoft/Phi-3.5-mini-instruct",
    "phi_grpo": "microsoft/Phi-3.5-mini-instruct",
    "tulu": "allenai/Llama-3.1-Tulu-3-8B-DPO",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}

DEFAULT_SPLIT_MARKERS = (
    "\\boxed",
    "Final answer:",
    "final answer:",
    "The final answer is",
    "the final answer is",
    "The answer is",
    "the answer is",
    "Answer:",
)


@dataclass
class QAExample:
    question: str
    answer: str


@dataclass
class PromptedExample:
    question: str
    answer: str
    prompt_text: str
    prompt_ids: torch.Tensor


@dataclass
class ParticleBank:
    alpha: float
    log_w: torch.Tensor
    generated_logp: torch.Tensor
    observed_completion_logp: torch.Tensor
    latent_texts: List[str]
    ended_with_eos: torch.Tensor


@dataclass
class LatentDraw:
    index: int
    logp: float
    latent_ess: float
    latent_text: str


@dataclass
class LatentAlphaConfig:
    initial_alpha: float = 4.0
    num_steps: int = 20
    proposal_std: float = 0.2
    alpha_min: float = 1.0001
    alpha_max: float = 8.0
    prior_type: str = "flat"
    prior_mean: float = 4.0
    prior_std: float = 1.0

    max_new_tokens: int = 2048
    bank_particles: int = 64
    smc_ess_threshold: float = 0.5
    alpha_refresh_ess_threshold: float = 0.5
    latent_refresh_ess_threshold: float = 0.05
    block_size: int = 64
    alpha_ramp_tokens: int = 400
    min_new_tokens: int = 0
    use_cow_cache: bool = True
    shared_prompt_cache: bool = True

    answer_template: str = "\nFinal answer: {answer}"
    append_eos_to_answer: bool = True
    split_markers: Tuple[str, ...] = DEFAULT_SPLIT_MARKERS
    store_latent_text_in_trace: bool = False


def resolve_model_name(model: str, model_id: Optional[str] = None) -> str:
    if model_id:
        return model_id
    if model not in MODEL_NAME_MAP:
        raise ValueError(f"Unknown model key '{model}'. Pass --model_id to override.")
    return MODEL_NAME_MAP[model]


def format_prompt(question: str, model: str, tokenizer, cot: bool = True) -> str:
    if model in {"qwen", "qwen_math"}:
        return PROMPT + question + (COT if cot else BASE)
    if model in {
        "qwen_instruct",
        "qwen_math_grpo",
        "phi",
        "phi_grpo",
        "tulu",
        "llama",
    }:
        content = PROMPT + question + (COT if cot else BASE)
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
    raise ValueError(f"Unsupported model key '{model}'.")


def _string_field(example: Dict[str, Any], key: Optional[str], fallbacks) -> str:
    keys = (key,) if key else fallbacks
    for candidate in keys:
        if candidate in example:
            value = example[candidate]
            return value if isinstance(value, str) else json.dumps(value)
    raise KeyError(f"Could not find any of {keys} in example keys {example.keys()}.")


def load_local_qa(
    path: str,
    *,
    limit: Optional[int] = None,
    offset: int = 0,
    question_key: Optional[str] = None,
    answer_key: Optional[str] = None,
) -> List[QAExample]:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    if offset < 0:
        raise ValueError("offset must be non-negative.")

    if data_path.suffix == ".jsonl":
        raw = []
        with data_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    raw.append(json.loads(line))
    else:
        with data_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            raw = payload
        elif isinstance(payload, dict) and isinstance(payload.get("examples"), list):
            raw = payload["examples"]
        else:
            raise ValueError("Expected JSON list or dict with an 'examples' list.")

    raw = raw[offset:]
    if limit is not None:
        raw = raw[:limit]

    return [
        QAExample(
            question=_string_field(ex, question_key, ("question", "prompt", "input")),
            answer=_string_field(
                ex,
                answer_key,
                ("answer", "response", "completion", "output"),
            ),
        )
        for ex in raw
    ]


def build_prompted_examples(
    tokenizer,
    examples: Iterable[QAExample],
    *,
    model_key: str,
    device: torch.device,
    cot: bool = True,
    progress: bool = True,
) -> List[PromptedExample]:
    items = list(examples)
    iterator = tqdm(items, desc="Formatting prompts") if progress else items
    prompted = []
    for ex in iterator:
        prompt_text = format_prompt(ex.question, model_key, tokenizer, cot=cot)
        prompt_ids = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(device)
        prompted.append(
            PromptedExample(
                question=ex.question,
                answer=ex.answer,
                prompt_text=prompt_text,
                prompt_ids=prompt_ids,
            )
        )
    return prompted


def _render_answer(answer: str, cfg: LatentAlphaConfig) -> str:
    if "{answer}" in cfg.answer_template:
        return cfg.answer_template.replace("{answer}", answer)
    return cfg.answer_template + answer


def _split_latent(text: str, markers: Sequence[str]) -> str:
    split_at = -1
    for marker in markers:
        if marker:
            split_at = max(split_at, text.rfind(marker))
    if split_at >= 0:
        return text[:split_at].rstrip()
    return text.rstrip()


def _continuation_ids(tokenizer, prompt_text: str, continuation: str, append_eos: bool):
    prompt_ids = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0]
    full_ids = tokenizer(
        prompt_text + continuation,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0]
    prompt_len = prompt_ids.numel()
    if full_ids.numel() < prompt_len or not torch.equal(full_ids[:prompt_len], prompt_ids):
        raise ValueError("Prompt is not a strict token prefix of prompt+continuation.")
    ids = full_ids[prompt_len:]
    eos_id = tokenizer.eos_token_id
    if append_eos:
        if eos_id is None:
            raise ValueError("tokenizer.eos_token_id is required to append EOS.")
        if ids.numel() == 0 or int(ids[-1].item()) != int(eos_id):
            ids = torch.cat([ids, torch.tensor([eos_id], dtype=torch.long)])
    return ids


@torch.no_grad()
def _teacher_forced_logprob(model, prompt_ids: torch.Tensor, continuation_ids: torch.Tensor):
    if continuation_ids.dim() == 1:
        continuation_ids = continuation_ids.unsqueeze(0)
    if continuation_ids.numel() == 0:
        return 0.0

    out = model(input_ids=prompt_ids, use_cache=True)
    past = getattr(out, "past_key_values", None)
    logits = out.logits[:, -1, :]
    total = 0.0
    for token in continuation_ids[0]:
        logprobs = F.log_softmax(logits.float(), dim=-1)
        total += float(logprobs[0, int(token.item())].item())
        out = model(
            input_ids=token.view(1, 1),
            past_key_values=past,
            use_cache=True,
        )
        past = getattr(out, "past_key_values", None)
        logits = out.logits[:, -1, :]
    return total


def _generated_ids(seq: torch.Tensor, prompt_len: int, eos_id, pad_id):
    generated = seq[prompt_len:].detach().cpu()
    stop = generated.numel()
    for idx, token in enumerate(generated.tolist()):
        if eos_id is not None and int(token) == int(eos_id):
            stop = idx
            break
        if pad_id is not None and int(token) == int(pad_id):
            stop = idx
            break
    return generated[:stop]


def _smc_config(alpha: float, cfg: LatentAlphaConfig) -> SMCSamplingConfig:
    return SMCSamplingConfig(
        max_new_tokens=cfg.max_new_tokens,
        alpha=alpha,
        n_particles=cfg.bank_particles,
        ess_threshold=cfg.smc_ess_threshold,
        temperature=1.0 / alpha,
        block_size=cfg.block_size,
        force_eos_after_done=True,
        alpha_ramp_tokens=cfg.alpha_ramp_tokens,
        min_new_tokens=cfg.min_new_tokens,
        repetition_penalty=1.0,
        top_k=0,
        top_p=1.0,
        min_tokens_to_keep=1,
        penalize_prompt=False,
        hard_truncation=True,
        soft_truncation_value=-50.0,
        stop_on_boxed=False,
        boxed_check_window_tokens=256,
        use_cow_cache=cfg.use_cow_cache,
        shared_prompt_cache=cfg.shared_prompt_cache,
    )


@torch.no_grad()
def build_bank(model, tokenizer, ex: PromptedExample, alpha: float, cfg, generator=None):
    smc_out = smc_power_sample_memopt(
        model,
        tokenizer,
        ex.prompt_ids,
        _smc_config(alpha, cfg),
        generator=generator,
    )
    seqs = smc_out["sequences"]
    prompt_len = ex.prompt_ids.size(1)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    answer_suffix = _render_answer(ex.answer, cfg)

    latent_texts: List[str] = []
    observed_completion_logp: List[float] = []
    ended_with_eos: List[bool] = []
    for seq in seqs:
        generated = _generated_ids(seq, prompt_len, eos_id, pad_id)
        full_tail = seq[prompt_len:].detach().cpu()
        ended_with_eos.append(
            bool(eos_id is not None and (full_tail == int(eos_id)).any().item())
        )
        completion = tokenizer.decode(generated.tolist(), skip_special_tokens=True)
        latent = _split_latent(completion, cfg.split_markers)
        continuation = latent + answer_suffix
        cont_ids = _continuation_ids(
            tokenizer,
            ex.prompt_text,
            continuation,
            cfg.append_eos_to_answer,
        ).to(ex.prompt_ids.device)
        observed_completion_logp.append(
            _teacher_forced_logprob(model, ex.prompt_ids, cont_ids)
        )
        latent_texts.append(latent)

    return ParticleBank(
        alpha=float(alpha),
        log_w=torch.log(smc_out["w"].detach().cpu().float().clamp_min(1e-32)),
        generated_logp=smc_out["cum_logp"].detach().cpu().float(),
        observed_completion_logp=torch.tensor(observed_completion_logp, dtype=torch.float32),
        latent_texts=latent_texts,
        ended_with_eos=torch.tensor(ended_with_eos, dtype=torch.bool),
    )


def _ess(log_probs: torch.Tensor) -> float:
    probs = torch.exp(log_probs)
    return float(1.0 / torch.sum(probs * probs).item())


def _normalized(log_w: torch.Tensor):
    log_norm = torch.logsumexp(log_w, dim=0)
    return log_w - log_norm, float(log_norm.item())


def latent_distribution(bank: ParticleBank, alpha: float):
    if not math.isclose(bank.alpha, alpha, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("Bank alpha does not match current alpha.")
    log_raw = bank.log_w + alpha * (bank.observed_completion_logp - bank.generated_logp)
    log_probs, log_norm = _normalized(log_raw)
    return log_probs, log_norm, _ess(log_probs)


def sample_latent(bank: ParticleBank, alpha: float, rng: np.random.Generator) -> LatentDraw:
    log_probs, _, latent_ess = latent_distribution(bank, alpha)
    probs = torch.exp(log_probs).numpy()
    idx = int(rng.choice(len(probs), p=probs))
    return LatentDraw(
        index=idx,
        logp=float(bank.observed_completion_logp[idx].item()),
        latent_ess=float(latent_ess),
        latent_text=bank.latent_texts[idx],
    )


def _log_prior(alpha: float, cfg: LatentAlphaConfig):
    if alpha <= cfg.alpha_min or alpha >= cfg.alpha_max:
        return -math.inf
    if cfg.prior_type == "flat":
        return 0.0
    if cfg.prior_type == "normal":
        z = (alpha - cfg.prior_mean) / cfg.prior_std
        return -0.5 * z * z - math.log(cfg.prior_std) - 0.5 * math.log(2.0 * math.pi)
    raise ValueError(f"Unsupported prior_type '{cfg.prior_type}'.")


def _propose_alpha(alpha: float, cfg: LatentAlphaConfig, rng: np.random.Generator):
    eta = math.log(alpha - cfg.alpha_min)
    return cfg.alpha_min + math.exp(eta + float(rng.normal(0.0, cfg.proposal_std)))


def _log_q_reverse_minus_forward(alpha: float, proposed: float, cfg: LatentAlphaConfig):
    return math.log(proposed - cfg.alpha_min) - math.log(alpha - cfg.alpha_min)


def tilt_bank(bank: ParticleBank, proposed_alpha: float):
    delta = proposed_alpha - bank.alpha
    log_raw = bank.log_w + delta * bank.generated_logp
    log_w, log_z_ratio = _normalized(log_raw)
    return (
        ParticleBank(
            alpha=float(proposed_alpha),
            log_w=log_w,
            generated_logp=bank.generated_logp,
            observed_completion_logp=bank.observed_completion_logp,
            latent_texts=bank.latent_texts,
            ended_with_eos=bank.ended_with_eos,
        ),
        log_z_ratio,
        _ess(log_w),
    )


def run_latent_alpha_sampler(
    model,
    tokenizer,
    examples: List[PromptedExample],
    cfg: LatentAlphaConfig,
    *,
    seed: Optional[int] = None,
    progress: bool = True,
) -> Dict[str, Any]:
    if not examples:
        raise ValueError("At least one example is required.")
    if not (cfg.alpha_min < cfg.initial_alpha < cfg.alpha_max):
        raise ValueError("initial_alpha must lie inside (alpha_min, alpha_max).")

    rng = np.random.default_rng(seed)
    torch_generator = None
    if seed is not None:
        torch_generator = torch.Generator(device=examples[0].prompt_ids.device)
        torch_generator.manual_seed(int(seed))

    alpha = float(cfg.initial_alpha)
    log_prior = _log_prior(alpha, cfg)
    if not math.isfinite(log_prior):
        raise ValueError("initial_alpha has zero prior density.")

    build_iter = tqdm(examples, desc="Building Power-SMC banks") if progress else examples
    banks = [build_bank(model, tokenizer, ex, alpha, cfg, torch_generator) for ex in build_iter]

    trace = []
    accepts = 0
    step_iter = tqdm(range(cfg.num_steps), desc="Sampling alpha") if progress else range(cfg.num_steps)
    for step in step_iter:
        latent_threshold = cfg.latent_refresh_ess_threshold * cfg.bank_particles
        latent_refreshes = 0
        for idx, (ex, bank) in enumerate(zip(examples, banks)):
            _, _, latent_ess = latent_distribution(bank, alpha)
            if cfg.latent_refresh_ess_threshold > 0 and latent_ess < latent_threshold:
                banks[idx] = build_bank(model, tokenizer, ex, alpha, cfg, torch_generator)
                latent_refreshes += 1

        draws = [sample_latent(bank, alpha, rng) for bank in banks]
        complete_logp = float(sum(draw.logp for draw in draws))
        latent_ess_values = [draw.latent_ess for draw in draws]

        proposed = _propose_alpha(alpha, cfg, rng)
        proposed_prior = _log_prior(proposed, cfg)
        if math.isfinite(proposed_prior):
            tilted = [tilt_bank(bank, proposed) for bank in banks]
            proposed_banks = [item[0] for item in tilted]
            log_z_ratios = [item[1] for item in tilted]
            alpha_ess_values = [item[2] for item in tilted]
            log_like_ratio = (proposed - alpha) * complete_logp - float(sum(log_z_ratios))
            log_accept_ratio = (
                proposed_prior
                - log_prior
                + _log_q_reverse_minus_forward(alpha, proposed, cfg)
                + log_like_ratio
            )
        else:
            proposed_banks = banks
            log_z_ratios = []
            alpha_ess_values = []
            log_like_ratio = -math.inf
            log_accept_ratio = -math.inf

        accepted = math.log(float(rng.uniform())) < log_accept_ratio
        alpha_refreshes = 0
        reused = 0
        if accepted:
            alpha = proposed
            log_prior = proposed_prior
            next_banks = []
            refresh_threshold = cfg.alpha_refresh_ess_threshold * cfg.bank_particles
            latent_threshold = cfg.latent_refresh_ess_threshold * cfg.bank_particles
            for ex, bank, alpha_ess in zip(examples, proposed_banks, alpha_ess_values):
                refresh = alpha_ess < refresh_threshold
                if not refresh and cfg.latent_refresh_ess_threshold > 0:
                    _, _, latent_ess = latent_distribution(bank, alpha)
                    refresh = latent_ess < latent_threshold
                if refresh:
                    next_banks.append(build_bank(model, tokenizer, ex, alpha, cfg, torch_generator))
                    alpha_refreshes += 1
                else:
                    next_banks.append(bank)
                    reused += 1
            banks = next_banks
            accepts += 1

        record = {
            "step": step,
            "current_alpha": alpha,
            "proposed_alpha": proposed,
            "accepted": accepted,
            "log_accept_ratio": log_accept_ratio,
            "log_like_ratio": log_like_ratio,
            "complete_data_logprob_sum": complete_logp,
            "log_z_ratio_estimate": float(sum(log_z_ratios)) if log_z_ratios else None,
            "promptwise_log_z_ratio": log_z_ratios,
            "promptwise_alpha_ess": alpha_ess_values,
            "promptwise_latent_ess": latent_ess_values,
            "num_latent_refreshed_banks": latent_refreshes,
            "num_alpha_refreshed_banks": alpha_refreshes,
            "num_reused_banks": reused,
            "selected_latent_indices": [draw.index for draw in draws],
            "selected_latent_logprobs": [draw.logp for draw in draws],
        }
        if cfg.store_latent_text_in_trace:
            record["selected_latent_texts"] = [draw.latent_text for draw in draws]
        trace.append(record)

        if progress:
            step_iter.set_postfix(
                alpha=f"{alpha:.3f}",
                acc=f"{accepts / (step + 1):.2f}",
                refresh=alpha_refreshes + latent_refreshes,
            )

    return {
        "config": asdict(cfg),
        "num_observations": len(examples),
        "initial_alpha": cfg.initial_alpha,
        "final_alpha": alpha,
        "acceptance_rate": accepts / max(len(trace), 1),
        "trace": trace,
    }
