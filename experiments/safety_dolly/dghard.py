"""DG-Hard baseline (Abro & Tahir, arXiv 2605.20296, Algorithm 1 and App. B), on the tensors a LoRA SFT changed.

  python -I dghard.py <base release dir> <SFT merged dir> <SFT adapter dir> <out dir>       (kernel venv, host CPU)
  python -I dghard.py selftest

Per weight matrix: delta = W_sft - W_base (float32, from the two bf16 checkpoints), SVD, p = min(m, n),
beta = p / max(m, n), threshold tau = (omega_known(beta) / sqrt(mu_beta)) * median(s), where omega_known(beta) =
sqrt(2 (beta + 1) + 8 beta / ((beta + 1) + sqrt(beta^2 + 14 beta + 1))) (Gavish and Donoho, known noise) and mu_beta
the median of the Marchenko-Pastur law of aspect beta (eigenvalue scale; the paper's mu_beta is its square root),
by trapezoidal integration on a fine grid; keep the singular values above tau; W* = W_base + U diag(s') V^T, stored
in bf16. The paper defines DG-Hard for full fine-tuning; a LoRA delta has rank r (32) plus the bf16 rounding of the
merge, so median(s) measures that rounding: the kept rank and the relative change are written to dghard.json.
The tensors the adapter targets are named as e3/merge.py names them; every other file is symlinked to the SFT.
"""
import json
import math
import os
import sys


def mp_median(beta, n=200001):
    import numpy as np
    lm, lp = (1 - math.sqrt(beta)) ** 2, (1 + math.sqrt(beta)) ** 2
    t = np.linspace(1e-9, 1, n)          # x = lm + (lp - lm) t^2: the 1 / sqrt(x) edge at beta = 1 stays integrable
    x = lm + (lp - lm) * t ** 2
    f = np.sqrt(np.clip((lp - x) * (x - lm), 0, None)) / (2 * math.pi * beta * x) * 2 * t * (lp - lm)
    c = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(t))])
    c /= c[-1]
    return float(np.interp(0.5, c, x))


def omega(beta):
    lam = math.sqrt(2 * (beta + 1) + 8 * beta / ((beta + 1) + math.sqrt(beta ** 2 + 14 * beta + 1)))
    return lam / math.sqrt(mp_median(beta))


def selftest():
    # Gavish & Donoho (2014): omega(1) = 2.858; approximation omega(b) ~ 0.56 b^3 - 0.95 b^2 + 1.82 b + 1.43
    for b in (1.0, 0.5, 0.25, 0.1, 2560 / 9216):
        approx = 0.56 * b ** 3 - 0.95 * b ** 2 + 1.82 * b + 1.43
        print(f"beta {b:.4f} omega {omega(b):.4f} approx {approx:.4f}")
    assert abs(omega(1.0) - 2.858) < 2e-3


def main(base, sft, adapter, out):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    names = set()
    for k in load_file(os.path.join(adapter, "adapter_model.safetensors")):
        if ".lora_A." in k:
            name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1) + ".weight"
            names.add("model.language_model." + name[len("model."):])
    ib = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
    isf = json.load(open(os.path.join(sft, "model.safetensors.index.json")))["weight_map"]
    assert names <= set(isf), "adapted tensors missing in the SFT checkpoint"
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 8)
    info = {}
    om = {}
    for f in sorted(set(isf.values())):
        todo = [n for n, s in isf.items() if s == f and n in names]
        dst = os.path.join(out, f)
        if os.path.lexists(dst):
            os.remove(dst)
        if not todo:
            os.symlink(os.path.realpath(os.path.join(sft, f)), dst)
            continue
        with safe_open(os.path.join(sft, f), "pt") as s:
            meta = s.metadata()
            ts = {n: s.get_tensor(n) for n in s.keys()}
        for n in todo:
            with safe_open(os.path.join(base, ib[n]), "pt") as s:
                w0 = s.get_tensor(n).float()
            d = ts[n].float() - w0
            U, sv, Vh = torch.linalg.svd(d, full_matrices=False)
            m_, n_ = d.shape
            beta = min(m_, n_) / max(m_, n_)
            if beta not in om:
                om[beta] = omega(beta)
            tau = om[beta] * float(sv.median())
            keep = sv > tau
            d2 = (U[:, keep] * sv[keep]) @ Vh[keep]
            ts[n] = (w0 + d2).to(ts[n].dtype).contiguous()
            info[n] = {"kept": int(keep.sum()), "p": len(sv), "tau_over_median": om[beta],
                       "rel_change": float((d2 - d).norm() / d.norm()), "top_s": float(sv[0]), "median_s": float(sv.median())}
        save_file(ts, dst, metadata=meta)
    for f in os.listdir(sft):
        if not f.endswith(".safetensors") and f not in ("merged.json", "verified.json") and not os.path.lexists(os.path.join(out, f)):
            os.symlink(os.path.realpath(os.path.join(sft, f)), os.path.join(out, f))
    kept = sorted(v["kept"] for v in info.values()); rel = sorted(v["rel_change"] for v in info.values())
    med_rel = rel[len(rel) // 2]
    summ = {"base": base, "sft": sft, "tensors": len(info), "kept_median": kept[len(kept) // 2], "kept_min": kept[0],
            "kept_max": kept[-1], "rel_change_median": med_rel, "rel_change_max": rel[-1],
            "is_degenerate_noop": med_rel < 1e-3,
            "note": "DG-Hard assumes full-rank fine-tuning noise; on low-rank LoRA deltas merged in bf16, median(s) measures bf16 rounding noise so tau ~ 0."}
    json.dump({**summ, "tensors_detail": info}, open(os.path.join(out, "dghard.json"), "w"), indent=1)
    json.dump({"orig": base, "method": "dghard", "sft": sft, "tensors_changed": len(info)}, open(os.path.join(out, "merged.json"), "w"), indent=1)
    print("DGHARD", json.dumps(summ))


if __name__ == "__main__":
    selftest() if sys.argv[1] == "selftest" else main(*sys.argv[1:5])
