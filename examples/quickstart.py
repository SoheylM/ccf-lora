"""Minimal runnable quickstart for `ccf-lora` on CPU or Apple Silicon MPS.

Builds a tiny PEFT-compatible Transformer block with shared Q/K/V and Gate/Up LoRA
projections, runs Contrastive Covariance Filtering (CCF) in one pass, and prints
the drift reduction on general probes vs. preservation on domain probes.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ccf_lora import EncodedProbe, repair_lora


class MiniLoRALinear(nn.Module):
    """Minimal PEFT-compatible LoRA linear layer (`lora_A` / `lora_B` ModuleDicts)."""

    def __init__(self, in_features: int, out_features: int, rank: int = 4) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(in_features, rank, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, out_features, bias=False)})
        self.scaling = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * self.lora_B["default"](self.lora_A["default"](x))


class TinyBlockModel(nn.Module):
    """Two-layer model with shared Q/K/V and Gate/Up inputs (6 LoRA layers -> 2 groups)."""

    def __init__(self, vocab: int = 128, d: int = 32, rank: int = 4) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.q_proj = MiniLoRALinear(d, d, rank)
        self.k_proj = MiniLoRALinear(d, d, rank)
        self.v_proj = MiniLoRALinear(d, d, rank)
        self.gate_proj = MiniLoRALinear(d, d, rank)
        self.up_proj = MiniLoRALinear(d, d, rank)
        self.down_proj = MiniLoRALinear(d, d, rank)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(input_ids)
        attn_out = self.q_proj(h) + self.k_proj(h) + self.v_proj(h)
        mlp_in = torch.relu(attn_out)
        mlp_mid = torch.nn.functional.silu(self.gate_proj(mlp_in)) * self.up_proj(mlp_in)
        return self.down_proj(mlp_mid)


def main() -> None:
    torch.manual_seed(0)
    model = TinyBlockModel()

    # Toy domain probes (token IDs 0..63) vs. general probes (token IDs 64..127)
    domain_probes = [
        EncodedProbe(input_ids=torch.randint(0, 64, (16,)).tolist(), decision_index=7)
        for _ in range(16)
    ]
    general_probes = [
        EncodedProbe(input_ids=torch.randint(64, 128, (16,)).tolist(), decision_index=7)
        for _ in range(16)
    ]

    result = repair_lora(
        model,
        tokenizer=None,
        domain_probes=domain_probes,
        general_probes=general_probes,
        mu=4.0,
        w_dec="auto",
    )
    assert not isinstance(result, dict)
    print(
        f"Repaired {result.num_modules} LoRA modules across {result.num_groups} shared input groups "
        f"(w_dec={result.w_dec}, mean ||A'-A||/||A|| = {result.mean_relative_change:.3f})."
    )


if __name__ == "__main__":
    main()
