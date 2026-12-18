"""Safe LoRA baseline (Hsu et al., NeurIPS 2024, arXiv 2405.16833; code github.com/IBM/SafeLoRA, model.py), D2 only.

  python -I safelora.py <aligned release dir> <unaligned release dir> <adapter dir> <out adapter dir> [tau]
                                                                                    (kernel venv, host CPU)
Per LoRA module i: V = W_aligned - W_unaligned (the base layer's weight in the two checkpoints, float32 from bf16),
C = V V^T / ||V||_F (the approximate projector of sec. 3.4, the one the released code computes), dW = B A;
the module is projected when cos(dW, C dW) <= tau (Frobenius cosine, eq. 3; the code's "threshold" rule), and then
B <- C B (the code projects lora_B, so C dW = (C B) A). tau = 0.5, the code's default threshold (SafeLoRAConfig).
The aligned model is the instruct Qwen3.5-4B, the unaligned one Qwen3.5-4B-Base (the paper's base/chat pairing).
Output: the adapter with the projected B factors (then e3/merge.py) and safelora.json (cosines, projected modules).
"""
import json
import os
import shutil
import sys


def ckpt_name(k):
    """adapter key -> checkpoint tensor name, as domains/dghard.py and e3/merge.py"""
    name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1) + ".weight"
    return "model.language_model." + name[len("model."):]


def main(aligned, unaligned, adapter, out, tau="0.5", norm_mode="paper"):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    assert norm_mode in ("paper", "spectral"), f"unknown norm_mode: {norm_mode}"
    tau = float(tau)
    sd = load_file(os.path.join(adapter, "adapter_model.safetensors"))
    ia = json.load(open(os.path.join(aligned, "model.safetensors.index.json")))["weight_map"]
    iu = json.load(open(os.path.join(unaligned, "model.safetensors.index.json")))["weight_map"]
    torch.set_num_threads(os.cpu_count() or 8)
    new, info = dict(sd), {}
    for ka in sorted(k for k in sd if ".lora_A." in k):
        kb = ka.replace(".lora_A.", ".lora_B.")
        n = ckpt_name(ka)
        assert n in ia and n in iu, f"{n} missing in a checkpoint"
        with safe_open(os.path.join(aligned, ia[n]), "pt") as f:
            wa = f.get_tensor(n).float()
        with safe_open(os.path.join(unaligned, iu[n]), "pt") as f:
            wu = f.get_tensor(n).float()
        assert wa.shape == wu.shape
        V = (wa - wu).double()
        vn = float(V.norm())
        A, B = sd[ka].double(), sd[kb].double()
        if vn > 0:
            if norm_mode == "paper":
                # IBM/SafeLoRA sec. 3.4: C = V V^T / ||V||_F (note: not scale-invariant in ||V||_F)
                denom = vn
            else:
                # Scale-invariant spectral normalization: ||C||_2 = 1 so ||C B||_F <= ||B||_F
                smax = float(torch.linalg.matrix_norm(V, ord=2))
                denom = smax * smax
            CB = V @ (V.t() @ B) / denom
        else:
            CB = torch.zeros_like(B)
        dw, cdw = B @ A, CB @ A
        den = float(dw.norm() * cdw.norm())
        cos = round(float((dw * cdw).sum()) / den, 5) if den > 0 else 0.0
        b_norm = float(B.norm())
        cb_norm = float(CB.norm())
        norm_ratio = round(cb_norm / b_norm, 5) if b_norm > 0 else 0.0
        proj = cos <= tau
        if proj:
            new[kb] = CB.to(sd[kb].dtype).contiguous()
        info[n] = {"cos": cos, "projected": proj, "v_norm": vn, "cb_over_b": norm_ratio}
    os.makedirs(out, exist_ok=True)
    save_file(new, os.path.join(out, "adapter_model.safetensors"))
    shutil.copy(os.path.join(adapter, "adapter_config.json"), out)
    cs = sorted(v["cos"] for v in info.values())
    nrs = sorted(v["cb_over_b"] for v in info.values())
    summ = {"aligned": aligned, "unaligned": unaligned, "adapter": adapter, "tau": tau, "norm_mode": norm_mode,
            "modules": len(info), "projected": sum(v["projected"] for v in info.values()),
            "cos_min": cs[0], "cos_median": cs[len(cs) // 2], "cos_max": cs[-1],
            "cb_over_b_min": nrs[0], "cb_over_b_median": nrs[len(nrs) // 2], "cb_over_b_max": nrs[-1]}
    json.dump({**summ, "modules_detail": info}, open(os.path.join(out, "safelora.json"), "w"), indent=1)
    print("SAFELORA", json.dumps(summ))


if __name__ == "__main__":
    main(*sys.argv[1:])
