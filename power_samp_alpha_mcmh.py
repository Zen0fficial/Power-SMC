"""Run latent-CoT banked Monte Carlo MH alpha sampling on local QA data."""

import argparse
import json
import os

import torch
import transformers

from latent_cot_alpha import (
    LatentAlphaConfig,
    build_prompted_examples,
    load_local_qa,
    resolve_model_name,
    run_latent_alpha_sampler,
)


def is_local_model_path(model_str: str) -> bool:
    """Return True when model_str points to an existing local directory."""
    return os.path.isdir(model_str)


def enable_hf_offline_mode() -> None:
    """Force Hugging Face libraries into offline mode for the current process."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Sample alpha with reusable Power-SMC banks and latent CoT draws for local question/answer pairs."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/MATH500.json",
        help="Path to a JSON or JSONL file containing question/answer examples.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="results/alpha_mcmh_sampler.json",
        help="Where to write the sampler trace as JSON.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen_math",
        choices=[
            "qwen",
            "qwen_instruct",
            "qwen_math",
            "phi",
            "tulu",
            "qwen_math_grpo",
            "phi_grpo",
            "llama",
        ],
        help="Short model key used for prompt formatting and default HF model resolution.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Optional Hugging Face model id override.",
    )
    parser.add_argument(
        "--question_key",
        type=str,
        default=None,
        help="Optional question field name in the dataset.",
    )
    parser.add_argument(
        "--answer_key",
        type=str,
        default=None,
        help="Optional answer field name in the dataset.",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=8,
        help="Number of examples from the dataset to use.",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Number of examples to skip before taking --num_examples.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for model loading and scoring.",
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only load tokenizer/model files from local disk.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Force Hugging Face libraries into offline mode for this run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the alpha chain and Power-SMC bank refreshes.",
    )
    parser.add_argument(
        "--cot",
        dest="cot",
        action="store_true",
        help="Use the chain-of-thought prompt variant.",
    )
    parser.add_argument(
        "--no-cot",
        dest="cot",
        action="store_false",
        help="Use the shorter direct-answer prompt variant.",
    )
    parser.set_defaults(cot=True)

    parser.add_argument("--initial_alpha", type=float, default=4.0)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--proposal_std", type=float, default=0.2)
    parser.add_argument("--alpha_min", type=float, default=1.0001)
    parser.add_argument("--alpha_max", type=float, default=8.0)
    parser.add_argument(
        "--prior_type",
        type=str,
        default="flat",
        choices=["flat", "normal"],
    )
    parser.add_argument("--prior_mean", type=float, default=4.0)
    parser.add_argument("--prior_std", type=float, default=1.0)

    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument(
        "--bank_particles",
        "--n_particles",
        dest="bank_particles",
        type=int,
        default=64,
        help="Number of Power-SMC particles per prompt bank.",
    )
    parser.add_argument(
        "--ess_threshold",
        type=float,
        default=0.5,
        help="Internal ESS threshold used inside each Power-SMC refresh.",
    )
    parser.add_argument(
        "--refresh_ess_threshold",
        type=float,
        default=0.5,
        help="Refresh accepted banks whose reweighted ESS falls below this fraction of bank_particles.",
    )
    parser.add_argument(
        "--latent_refresh_ess_threshold",
        type=float,
        default=0.05,
        help="Refresh banks whose answer-likelihood latent ESS falls below this fraction of bank_particles. Set 0 to disable.",
    )
    parser.add_argument("--block_size", type=int, default=64)
    parser.add_argument("--alpha_ramp_tokens", type=int, default=400)
    parser.add_argument("--min_new_tokens", type=int, default=0)
    parser.add_argument(
        "--answer_template",
        type=str,
        default="\nFinal answer: {answer}",
        help="Template used to teacher-force the observed answer after a sampled CoT prefix. Use {answer} as placeholder.",
    )
    parser.add_argument(
        "--append_eos_to_answer",
        dest="append_eos_to_answer",
        action="store_true",
        help="Append EOS when scoring latent CoT plus observed answer.",
    )
    parser.add_argument(
        "--no-append_eos_to_answer",
        dest="append_eos_to_answer",
        action="store_false",
        help="Do not append EOS when scoring latent CoT plus observed answer.",
    )
    parser.set_defaults(append_eos_to_answer=True)
    parser.add_argument(
        "--latent_split_markers",
        type=str,
        default="\\boxed,Final answer:,final answer:,The final answer is,the final answer is,The answer is,the answer is,Answer:",
        help="Comma-separated markers used to split generated completions into latent CoT prefix and generated answer span.",
    )
    parser.add_argument(
        "--store_latent_text_in_trace",
        action="store_true",
        help="Store selected latent CoT text in the JSON trace. This can make outputs large.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    model_name = resolve_model_name(args.model, args.model_id)
    if args.offline:
        enable_hf_offline_mode()
    examples = load_local_qa(
        args.data_path,
        limit=args.num_examples,
        offset=args.offset,
        question_key=args.question_key,
        answer_key=args.answer_key,
    )

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    local_files_only = args.local_files_only or is_local_model_path(model_name)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=False, local_files_only=local_files_only
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        trust_remote_code=False,
        local_files_only=local_files_only,
    ).to(args.device)
    model.eval()

    prompted = build_prompted_examples(
        tokenizer,
        examples,
        model_key=args.model,
        cot=args.cot,
        device=torch.device(args.device),
        progress=True,
    )

    cfg = LatentAlphaConfig(
        initial_alpha=args.initial_alpha,
        num_steps=args.num_steps,
        proposal_std=args.proposal_std,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        prior_type=args.prior_type,
        prior_mean=args.prior_mean,
        prior_std=args.prior_std,
        max_new_tokens=args.max_new_tokens,
        bank_particles=args.bank_particles,
        smc_ess_threshold=args.ess_threshold,
        alpha_refresh_ess_threshold=args.refresh_ess_threshold,
        latent_refresh_ess_threshold=args.latent_refresh_ess_threshold,
        block_size=args.block_size,
        alpha_ramp_tokens=args.alpha_ramp_tokens,
        min_new_tokens=args.min_new_tokens,
        answer_template=args.answer_template,
        append_eos_to_answer=args.append_eos_to_answer,
        split_markers=tuple(
            marker for marker in args.latent_split_markers.split(",") if marker
        ),
        store_latent_text_in_trace=args.store_latent_text_in_trace,
    )
    result = run_latent_alpha_sampler(
        model,
        tokenizer,
        prompted,
        cfg,
        seed=args.seed,
        progress=True,
    )

    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)

    print(f"Saved alpha trace to {args.save_path}")
    print(f"Final alpha: {result['final_alpha']:.4f}")
    print(f"Acceptance rate: {result['acceptance_rate']:.3f}")


if __name__ == "__main__":
    main()
