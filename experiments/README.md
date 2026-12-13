# Reproducing Paper Experiments & Forensics

This folder contains standalone, self-contained scripts to verify the core results and baseline forensics from the paper without any private cluster paths or sealed datasets.

## 1. Formal Verification (Proposition 1)

Verify all four theorems in Lean 4 (zero `sorry`, standard axioms only):

```bash
lean proofs/FCProofs.lean
```

## 2. Section 5 Baseline Forensics (CPU, < 2 seconds)

Reproduces the three mathematical failure modes diagnosed in Section 5:
1. **DG-Hard degeneracy on low-rank LoRA**: `median(s) ≈ 0` on rank-32 BF16-merged deltas leaves all 32 LoRA directions untouched.
2. **Safe LoRA `||V||_F` vs. spectral normalization**: demonstrates non-scale-invariance of `V V^T / ||V||_F` vs. exact scale-invariant `V V^T / ||V||_2^2`.
3. **Scale-matched OGE/FoLoRA**: shows that `diag(s) V^T` diverges from `I` at `lambda = 0` and inflates forgetting under low-variance activations, whereas `G = C_p V diag(s) V^T` recovers `G_{lambda=0} = I` and matches CCF exactly at `s_min = 0`.

```bash
python experiments/baseline_forensics.py
```

## 3. Applying CCF to Public Benchmarks (MetaMathQA / Dolly-15k)

Use the `ccf-repair` CLI directly on any trained PEFT LoRA adapter:

```bash
# Example: MetaMathQA (Llama-3.2-1B, non-chat -> w_dec=0.0)
ccf-repair \
  --base meta-llama/Llama-3.2-1B \
  --adapter ./llama32_metamath_lora \
  --domain ./metamath_probes.jsonl \
  --general ./c4_probes.jsonl \
  --w-dec 0.0 \
  --mu 0.25,1.0,4.0,16.0 \
  --out ./out_jin_ccf

# Example: Safety / Dolly-15k (Qwen3.5-4B, chat -> w_dec=auto=0.5)
ccf-repair \
  --base Qwen/Qwen3.5-4B \
  --adapter ./qwen35_dolly_lora \
  --domain ./dolly_probes.jsonl \
  --w-dec auto \
  --mu 0.25,1.0,4.0,16.0 \
  --out ./out_dolly_ccf
```
