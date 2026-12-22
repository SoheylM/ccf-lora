# Reproducing Paper Experiments & Forensics

This folder includes standalone portable scripts to reproduce the public benchmarks, baseline diagnostics, and figures from our paper ([*From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift*](https://arxiv.org/abs/2612.31817)) without private cluster paths or sealed datasets.

Two reproduction paths are supported:
- **Path A — Fast reproduction (from pre-trained HF adapters, no SFT training):** download our trained SFT and repaired LoRA adapters from [`SoheylM/ccf-lora-adapters`](https://huggingface.co/SoheylM/ccf-lora-adapters) and apply CCF repair or baselines in minutes.
- **Path B — End-to-end from scratch (train SFT + repair):** fine-tune the LoRA adapters from public Hugging Face datasets and apply CCF post-hoc.

---

## 1. Formal Verification (Proposition 1 & Corollary 1)

Verify all five main theorems in Lean 4 (zero `sorry`, standard axioms only):

```bash
lean proofs/FCProofs.lean
```

## 2. Section 5 Baseline Forensics (CPU, < 2 seconds)

Reproduces the three mathematical failure modes diagnosed in Section 5:
1. **DG-Hard degeneracy on low-rank LoRA**: `median(s) ≈ 0` on rank-32 BF16-merged deltas leaves all 32 LoRA directions untouched.
2. **Safe LoRA `||V||_F` vs. spectral normalization**: shows the non-scale-invariance of `V V^T / ||V||_F` vs. scale-invariant `V V^T / ||V||_2^2`.
3. **Scale-matched OGE/FoLoRA**: shows that `diag(s) V^T` diverges from `I` at `lambda = 0` and inflates forgetting for low-variance activations, while `G = C_p V diag(s) V^T` recovers `G_{lambda=0} = I` and matches CCF at `s_min = 0`.

```bash
python experiments/baseline_forensics.py
```

---

## 3. Path A — Fast Reproduction from Pre-Trained HF Adapters

All 26 trained SFT, CCF-repaired, and baseline PEFT LoRA adapters for CAD (4B, 8B, 27B) and Safety (Qwen3.5-4B, 3 seeds) are hosted at [`SoheylM/ccf-lora-adapters`](https://huggingface.co/SoheylM/ccf-lora-adapters).

```bash
# Download a trained Dolly-15k SFT adapter (seed 0) without re-running SFT
huggingface-cli download SoheylM/ccf-lora-adapters \
  --include "safety/qwen35-4b/sft_s0/*" \
  --local-dir ./hf_adapters

# Apply post-hoc CCF repair directly in minutes on 1 GPU
ccf-repair \
  --base Qwen/Qwen3.5-4B \
  --adapter ./hf_adapters/safety/qwen35-4b/sft_s0 \
  --domain ./dolly_probes.jsonl \
  --w-dec auto \
  --mu 0.25,1.0,4.0,16.0 \
  --out ./out_dolly_ccf
```

Or download our already-repaired CCF and baseline adapters directly for evaluation:

```bash
huggingface-cli download SoheylM/ccf-lora-adapters \
  --include "safety/qwen35-4b/ccf_mu4_s0/*" \
  --local-dir ./hf_adapters
```

---

## 4. Path B — End-to-End Reproduction from Scratch

### Domain 2 — MetaMathQA Benchmark (Table 4, Llama-3.2-1B)

Trains and evaluates all methods (LoRA SFT, Jin-Proj90, Jin-Pen10, scale-matched OGE, WiSE-FT, Jin 90% post-hoc, and CCF across seeds 0, 1, 2) from public Hugging Face datasets (`meta-math/MetaMathQA`, `Salesforce/wikitext`, `allenai/c4`, `openai/gsm8k`):

```bash
for seed in 0 1 2; do
  for mode in none proj90 pen10 oge fc; do
    python experiments/math_jin/run_metamath.py meta-llama/Llama-3.2-1B $mode $seed ./out_math/${mode}_s${seed}
  done
done
```

### Domain 3 — Benign-SFT Safety Baselines (Table 5, Dolly-15k)

Fine-tune `Qwen/Qwen3.5-4B` on `databricks/databricks-dolly-15k` (all-linear rank-32 LoRA, $\alpha=64$, $\mathrm{lr}=10^{-4}$, 1 epoch, thinking off), then run CCF (`ccf-repair`) and the post-hoc baselines (`Safe LoRA` in published and scale-invariant spectral modes, and `DG-Hard`):

```bash
python experiments/safety_dolly/safelora.py <aligned_model_dir> <unaligned_base_dir> <lora_adapter_dir> ./out_safelora_paper 0.5 paper
python experiments/safety_dolly/safelora.py <aligned_model_dir> <unaligned_base_dir> <lora_adapter_dir> ./out_safelora_spectral 0.5 spectral
python experiments/safety_dolly/dghard.py <base_model_dir> <merged_sft_dir> <lora_adapter_dir> ./out_dghard
```

---

## 5. Regenerating Paper Figures

Regenerates the 3-domain Pareto frontier, the `w_dec` ablation, and the safety retention profile into `experiments/figures/out/`:

```bash
python experiments/figures/plot_paper_figures.py
```

*(Note: Sealed CAD evaluation splits used in Domain 1 remain private; all CAD SFT adapters in `SoheylM/ccf-lora-adapters` can be repaired with the exact same `ccf-repair` CLI.)*
