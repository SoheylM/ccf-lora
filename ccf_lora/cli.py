"""Command-line interface (`ccf-repair`) for drop-in PEFT LoRA adapter repair."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Literal, cast

import torch

from ccf_lora.core import CCFRepairer
from ccf_lora.probes import load_no_robots_probes, load_probes_jsonl


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ccf-repair",
        description=(
            "Contrastive Covariance Filtering (CCF): closed-form post-hoc repair "
            "for PEFT LoRA adapters."
        ),
    )
    parser.add_argument("--base", required=True, help="Base HuggingFace model ID or local path.")
    parser.add_argument("--adapter", required=True, help="Path to trained PEFT LoRA adapter dir.")
    parser.add_argument("--domain", required=True, help="Domain probes JSONL file.")
    parser.add_argument(
        "--general",
        default=None,
        help="General probes JSONL file. If omitted, loads HuggingFaceH4/no_robots train split.",
    )
    parser.add_argument("--out", required=True, help="Output directory for repaired adapter(s).")
    parser.add_argument(
        "--mu",
        default="1.0",
        help="Comma-separated trade-off values (e.g. '0.25,1.0,4.0'). Default: 1.0.",
    )
    parser.add_argument(
        "--w-dec",
        default="auto",
        help="Decision-position weight in [0, 1] or 'auto' (default: auto).",
    )
    parser.add_argument("--n-domain", type=int, default=256, help="Max domain probes (default: 256).")
    parser.add_argument("--n-general", type=int, default=128, help="Max general probes (default: 128).")
    parser.add_argument("--max-length", type=int, default=8192, help="Max token length (default: 8192).")
    parser.add_argument("--eps-rel", type=float, default=0.1, help="Dimension-scaled ridge (default: 0.1).")
    parser.add_argument("--adapter-name", default="default", help="PEFT adapter name (default: default).")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Model forward dtype (default: auto).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Forward device: 'auto', 'cuda', 'mps', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--stats-device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="FP64 covariance/Cholesky device (default: auto).",
    )
    parser.add_argument(
        "--memory-budget-gb",
        type=float,
        default=16.0,
        help="Covariance memory budget in GB per chunk (default: 16.0).",
    )
    return parser.parse_args(argv)


def _select_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _select_dtype(requested: str, device: str) -> torch.dtype:
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    if requested == "float32":
        return torch.float32
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    try:
        from peft import PeftModel
        from safetensors.torch import load_file, save_file
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "The `ccf-repair` CLI requires HuggingFace dependencies. "
            "Install with: pip install 'ccf-lora[hf]'"
        ) from exc

    mus = [float(x.strip()) for x in args.mu.split(",") if x.strip()]
    if not mus:
        raise ValueError("Provide at least one --mu value.")

    w_dec: float | Literal["auto"] = (
        "auto" if args.w_dec == "auto" else float(args.w_dec)
    )
    device = _select_device(args.device)
    dtype = _select_dtype(args.dtype, device)

    domain_probes = load_probes_jsonl(args.domain, limit=args.n_domain)
    if args.general is not None:
        general_probes: Any = load_probes_jsonl(args.general, limit=args.n_general)
    else:
        general_probes = load_no_robots_probes(n=args.n_general)

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base_model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base_model, args.adapter, adapter_name=args.adapter_name)
    model.to(device).eval()

    repairer = CCFRepairer(
        model,
        tokenizer,
        w_dec=w_dec,
        eps_rel=args.eps_rel,
        max_length=args.max_length,
        adapter_name=args.adapter_name,
        memory_budget_gb=args.memory_budget_gb,
        stats_device=cast(Literal["auto", "cuda", "cpu"], args.stats_device),
    )
    repairer.collect(domain_probes, general_probes)

    adapter_dir = Path(args.adapter)
    safetensors_path = adapter_dir / "adapter_model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Expected {safetensors_path} in PEFT adapter directory.")
    orig_sd = load_file(str(safetensors_path))

    # Map module prefix -> safetensors key for lora_A
    key_by_module: dict[str, str] = {}
    for key in orig_sd:
        if ".lora_A." in key:
            key_by_module[key.split(".lora_A.")[0]] = key

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "base": args.base,
        "adapter": str(adapter_dir),
        "n_domain": len(domain_probes),
        "n_general": len(general_probes),
        "runs": {},
    }

    for mu in mus:
        res = repairer.apply(mu=mu, inplace=False)
        out_dir = out_root / f"mu{mu:g}"
        out_dir.mkdir(parents=True, exist_ok=True)
        new_sd = dict(orig_sd)
        replaced = 0
        for mod_name, a_prime in res.repaired_lora_a.items():
            # Match either full PEFT name or suffix without leading 'base_model.model.'
            st_key = key_by_module.get(mod_name)
            if st_key is None:
                for cand_prefix, cand_key in key_by_module.items():
                    if mod_name.endswith(cand_prefix) or cand_prefix.endswith(mod_name):
                        st_key = cand_key
                        break
            if st_key is not None:
                new_sd[st_key] = a_prime.to(dtype=orig_sd[st_key].dtype).contiguous()
                replaced += 1
        save_file(new_sd, str(out_dir / "adapter_model.safetensors"))
        cfg_src = adapter_dir / "adapter_config.json"
        if cfg_src.exists():
            shutil.copy2(cfg_src, out_dir / "adapter_config.json")
        summary["runs"][f"mu{mu:g}"] = {
            "mu": mu,
            "w_dec": res.w_dec,
            "num_modules": res.num_modules,
            "num_groups": res.num_groups,
            "replaced_tensors": replaced,
            "mean_relative_change": round(res.mean_relative_change, 6),
        }
        print(
            f"[ccf-repair] mu={mu:g} | groups={res.num_groups} | "
            f"replaced={replaced}/{res.num_modules} | "
            f"mean_rel_change={res.mean_relative_change:.4f} -> {out_dir}"
        )

    (out_root / "ccf_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
