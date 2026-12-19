# `ccf-lora`: Contrastive Covariance Filtering for Post-Hoc LoRA Repair

[![CI](https://github.com/SoheylM/ccf-lora/actions/workflows/ci.yml/badge.svg)](https://github.com/SoheylM/ccf-lora/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](pyproject.toml)

Official implementation and Lean 4 formal proofs of **Contrastive Covariance Filtering (CCF)**, a closed-form zero-retraining post-hoc repair for catastrophic forgetting and safety drift in LoRA fine-tuned language models.

> **Paper (arXiv preprint):** *From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift*
> Soheyl Massoudi, Nathan Corecco, Grégory Duthé, Mark Fuge (ETH Zurich)
> **Pre-trained & repaired LoRA adapters:** [`SoheylM/ccf-lora-adapters`](https://huggingface.co/SoheylM/ccf-lora-adapters)
> **Autonomous agent work logs & scripts (16 runs):** [`SoheylM/ccf-wsp-agent-logs`](https://huggingface.co/datasets/SoheylM/ccf-wsp-agent-logs)

---

## Method in 2 Equations

Given a trained LoRA adapter $\Delta W = s B A$ ($A \in \mathbb{R}^{r \times d}$, $B \in \mathbb{R}^{m \times r}$), CCF runs **one gradient-free forward pass** of the SFT model over small domain ($\mathcal{P}_c$) and general-text ($\mathcal{P}_g$) probe sets to accumulate trace-normalized input second moments in FP64:

$$S_c = (1 - w_{\mathrm{dec}})\frac{T_c}{\operatorname{tr}(T_c)} + w_{\mathrm{dec}}\frac{D_c}{\operatorname{tr}(D_c)}, \qquad S_g = (1 - w_{\mathrm{dec}})\frac{T_g}{\operatorname{tr}(T_g)} + w_{\mathrm{dec}}\frac{D_g}{\operatorname{tr}(D_g)}$$

and updates **only the LoRA input factor $A$** in closed form while leaving $B$ and $W_0$ untouched (globally optimal for the full layer; Corollary 1):

$$A' = A\,(S_c + \varepsilon I)\,(\mu S_g + S_c + \varepsilon I)^{-1}, \qquad \varepsilon = \frac{0.1}{d}.$$

- **Architecture-agnostic:** automatically detects PEFT `lora_A`/`lora_B` modules and groups layers reading the same input tensor (e.g., `Q/K/V`, `Gate/Up`, DeltaNet/SSM projections) at runtime.
- **Portable:** works on **CUDA, Apple Silicon (MPS), ROCm, and CPU**, running FP64 covariance accumulation and Cholesky solves on CUDA when available and falling back to CPU for MPS/CPU.
- **Multi-$\mu$ in one pass:** sweep an entire Pareto frontier (e.g., $\mu \in \{0.25, 1, 4, 16\}$) from a single forward pass.

---

## Installation

```bash
# Minimal core (PyTorch only)
pip install git+https://github.com/SoheylM/ccf-lora.git

# With HuggingFace / PEFT / safetensors support (for CLI & LLM adapters)
pip install "ccf-lora[hf] @ git+https://github.com/SoheylM/ccf-lora.git"
```

For local development:
```bash
git clone https://github.com/SoheylM/ccf-lora.git
cd ccf-lora
pip install -e ".[all]"
```

---

## Quickstart (5 lines)

```python
from ccf_lora import repair_lora

# domain_probes / general_probes accept:
# - list[str] (raw text -> w_dec=0.0)
# - list[tuple[str, str]] ((prompt, response) pairs -> w_dec=0.5)
# - list[list[dict]] (chat messages formatted with tokenizer.apply_chat_template -> w_dec=0.5)
result = repair_lora(
    model,
    tokenizer,
    domain_probes=domain_pairs,
    general_probes=general_pairs,
    mu=1.0,            # or mu=[0.25, 1.0, 4.0] to sweep multiple values in one pass
    w_dec="auto",      # 0.5 for chat / (prompt, response) pairs, 0.0 for raw text
)
model.save_pretrained("./adapter_ccf")
```

### CLI (drop-in PEFT adapter repair)

```bash
ccf-repair \
  --base Qwen/Qwen3.5-4B \
  --adapter ./sft_adapter \
  --domain ./domain_probes.jsonl \
  --general ./general_probes.jsonl \
  --mu 0.25,1.0,4.0 \
  --out ./repaired_adapters
```

Each `--mu` writes a drop-in PEFT directory (`mu1/adapter_model.safetensors` + `adapter_config.json`) ready for PEFT, Transformers, or vLLM.

---

## Repository Layout

```text
ccf-lora/
├── ccf_lora/
│   ├── __init__.py          # Public API (repair_lora, CCFRepairer, compute_ccf_filter)
│   ├── core.py              # Hooks, safe runtime grouping, FP64 Cholesky, CUDA/MPS/CPU
│   ├── probes.py            # Probe tokenization (raw text, pairs, chat messages, No-Robots helper)
│   └── cli.py               # ccf-repair CLI
├── proofs/
│   └── FCProofs.lean        # Formal Lean 4 proofs of Proposition 1 (zero sorry)
├── tests/                   # Fast CPU & MPS pytest suite
├── examples/
│   └── quickstart.py        # Self-contained runnable demo
└── experiments/
    ├── baseline_forensics.py         # Section 5 diagnostics (DG-Hard, Safe LoRA, OGE)
    ├── math_jin/run_metamath.py      # Table 4 MetaMathQA benchmark (Llama-3.2-1B, public HF datasets)
    ├── safety_dolly/                 # Table 5 post-hoc baselines (Safe LoRA paper/spectral, DG-Hard)
    └── figures/plot_paper_figures.py # Regenerates main Pareto, w_dec ablation, and retention figures
```

---

## Formal Lean 4 Verification

All four algebraic statements in Proposition 1 are machine-checked in Lean 4 with zero `sorry` and standard axioms only (`propext`, `Quot.sound`):

```bash
lean proofs/FCProofs.lean
```

---

## Citation

```bibtex
@article{massoudi2026ccf,
  title   = {From Weight-Space Surgery to Contrastive Filtering: Post-Hoc Repair of LoRA Fine-Tuning Drift},
  author  = {Massoudi, Soheyl and Corecco, Nathan and Duth{\'e}, Gr{\'e}gory and Fuge, Mark},
  year    = {2026}
}
```
