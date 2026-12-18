# Reproducing Paper Experiments & Forensics

This folder contains standalone, portable scripts to reproduce the public benchmarks, baseline diagnostics, and figures from our arXiv preprint (*From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift*) without any private cluster paths or sealed datasets.

## 1. Formal Verification (Proposition 1)

Verify all four theorems in Lean 4 (zero `sorry`, standard axioms only):

```bash
lean proofs/FCProofs.lean
```

## 2. Section 5 Baseline Forensics (CPU, < 2 seconds)

Reproduces the three mathematical failure modes diagnosed in Section 5:
1. **DG-Hard degeneracy on low-rank LoRA**: `median(s) ≈ 0` on rank-32 BF16-merged deltas leaves all 32 LoRA directions untouched.
2. **Safe LoRA `||V||_F` vs. spectral normalization**: demonstrates non-scale-invariance of `V V^T / ||V||_F` vs. scale-invariant `V V^T / ||V||_2^2`.
3. **Scale-matched OGE/FoLoRA**: shows that `diag(s) V^T` diverges from `I` at `lambda = 0` and inflates forgetting under low-variance activations, whereas `G = C_p V diag(s) V^T` recovers `G_{lambda=0} = I` and matches CCF at `s_min = 0`.

```bash
python experiments/baseline_forensics.py
```

## 3. Domain 2 — MetaMathQA Benchmark (Table 4, Llama-3.2-1B)

Reproduces Table 4 (LoRA SFT, Jin-Proj90, Jin-Pen10, scale-matched OGE, WiSE-FT, Jin 90% post-hoc, and CCF across seeds 0, 1, 2) using public Hugging Face datasets (`meta-math/MetaMathQA`, `Salesforce/wikitext`, `allenai/c4`, `openai/gsm8k`):

```bash
for seed in 0 1 2; do
  for mode in none proj90 pen10 oge fc; do
    python experiments/math_jin/run_metamath.py meta-llama/Llama-3.2-1B $mode $seed ./out_math/${mode}_s${seed}
  done
done
```

## 4. Domain 3 — Benign-SFT Safety Baselines (Table 5, Dolly-15k)

Apply CCF directly to a trained PEFT LoRA adapter using the `ccf-repair` CLI:

```bash
ccf-repair \
  --base Qwen/Qwen3.5-4B \
  --adapter ./qwen35_dolly_lora \
  --domain ./dolly_probes.jsonl \
  --w-dec auto \
  --mu 0.25,1.0,4.0,16.0 \
  --out ./out_dolly_ccf
```

And run the post-hoc baselines (`Safe LoRA` in published and scale-invariant spectral modes, and `DG-Hard`):

```bash
python experiments/safety_dolly/safelora.py <aligned_model_dir> <unaligned_base_dir> <lora_adapter_dir> ./out_safelora_paper 0.5 paper
python experiments/safety_dolly/safelora.py <aligned_model_dir> <unaligned_base_dir> <lora_adapter_dir> ./out_safelora_spectral 0.5 spectral
python experiments/safety_dolly/dghard.py <base_model_dir> <merged_sft_dir> <lora_adapter_dir> ./out_dghard
```

## 5. Regenerating Paper Figures

Regenerates the 3-domain Pareto frontier, the `w_dec` ablation, and the safety retention profile into `experiments/figures/out/`:

```bash
python experiments/figures/plot_paper_figures.py
```

*(Note: Sealed CAD evaluation splits used in Domain 1 remain private; all CAD SFT adapters can be repaired with the exact same `ccf-repair` CLI.)*
