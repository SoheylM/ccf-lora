"""Reimplementation control in Jin et al.'s setting (arXiv 2612.02912, sec. 3.3, 4 and Table 2):
Llama-3.2-1B, LoRA on q and v (r = 8, alpha = 16, no dropout), 15,000 GSM8K-derived MetaMathQA examples, one epoch,
AdamW lr 2e-4, batch 16, max length 512, 6 % linear warmup then linear decay, clipping 1.0, no weight decay; loss on
the answer tokens, prompt "Question: {q}\\nAnswer:". Our implementations must find Table 2 (three seeds):
  none (AdamW)               forgetting WikiText 0.112 +- .004, C4 0.111 +- .003, GSM8K 18.5 +- 1.0
  principal (90 %)           WikiText 0.012 +- .001, C4 0.024 +- .002, GSM8K 18.0 +- 0.2, k = 427
  ||dW||_Sigma penalty (10)  WikiText 0.017 +- .002, C4 0.025 +- .001, GSM8K 18.3 +- 1.1

  python experiments/math_jin/run_metamath.py meta-llama/Llama-3.2-1B <mode none|proj90|pen10|oge|fc> <seed> <out_dir>

Choices the paper leaves open (fixed here before any run): the 15,000 examples are drawn from the GSM_* rows of
MetaMathQA with seed 20261203 (the same set for every run); the target is " " + response + EOS, cut at 512 tokens with
the prompt; WikiText-2 raw test and the first documents of C4 validation shard 0 are each joined with "\\n\\n" and
tokenized without BOS into 256-token chunks: chunks 0-63 measure forgetting (mean token loss of the fine-tuned model
minus the base model's), chunks 64-79 of WikiText give Sigma_l = E[x x^T] of each adapted module's input, on the base
model. GSM8K: the first 500 test problems, greedy, at most 256 new tokens, the number after the last "The answer is"
(else the last number) against the reference. The projection removes, before training and after every optimizer step,
A <- A - A P P^T with P the leading eigenvectors of Sigma_l covering 90 % of its trace. The penalty adds
lambda sum_l ||dW_l||^2_Sigma / ||W0_l||^2_Sigma (dW = s B A) to the loss of every step.
Reported as Table 2: forgetting, accuracy, ||dW||_F (square root of the sum over modules of ||dW_l||_F^2),
||dW||_Sigma (mean over modules of ||dW_l||_Sigma / ||W0_l||_Sigma) and k (mean removed directions per module).
"""
import gzip
import json
import math
import os
import random
import re
import sys
import time

# Public Hugging Face datasets (downloaded automatically via `datasets`)
METAMATH_HF = "meta-math/MetaMathQA"
WIKI_HF = ("Salesforce/wikitext", "wikitext-2-raw-v1")
C4_HF = ("allenai/c4", "en")
GSM_HF = ("openai/gsm8k", "main")
DATA_SEED, N_TRAIN, CH, N_EVAL, N_SIG = 20261203, 15000, 256, 64, 16
LR, BATCH, MAXLEN, WARM, EPS_E = 2e-4, 16, 512, 0.06, 0.90


def chunks(tok, text, n):
    ids = tok(text, add_special_tokens=False).input_ids
    assert len(ids) >= n * CH, (len(ids), n)
    return [ids[i * CH:(i + 1) * CH] for i in range(n)]


def corpora(tok):
    from datasets import load_dataset
    wiki_ds = load_dataset(WIKI_HF[0], WIKI_HF[1], split="test")
    wiki = "\n\n".join(wiki_ds["text"])
    c4_stream = load_dataset(C4_HF[0], C4_HF[1], split="validation", streaming=True)
    docs = [row["text"] for _, row in zip(range(400), c4_stream)]
    w = chunks(tok, wiki, N_EVAL + N_SIG)
    return w[:N_EVAL], chunks(tok, "\n\n".join(docs), N_EVAL), w[N_EVAL:]


def lm_loss(model, cs):
    import torch
    tot = n = 0.0
    with torch.no_grad():
        for i in range(0, len(cs), 16):
            x = torch.tensor(cs[i:i + 16], device="cuda")
            lg = model(input_ids=x).logits[:, :-1].float()
            l = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")
            tot += float(l); n += x[:, 1:].numel()
    return tot / n


def answer_num(t):
    m = re.findall(r"The answer is:?\s*\$?(-?[\d,]*\.?\d+)", t)
    if not m:
        m = re.findall(r"-?[\d,]*\.?\d+", t)
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(a, b):
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def gsm8k(model, tok):
    import torch
    from datasets import load_dataset
    rows = list(load_dataset(GSM_HF[0], GSM_HF[1], split="test"))[:500]
    tok.padding_side = "left"
    ok = 0
    with torch.no_grad():
        for i in range(0, len(rows), 50):
            b = rows[i:i + 50]
            enc = tok([f"Question: {r['question']}\nAnswer:" for r in b], return_tensors="pt", padding=True).to("cuda")
            out = model.generate(**enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, o in zip(b, out[:, enc.input_ids.shape[1]:]):
                ok += same(answer_num(tok.decode(o, skip_special_tokens=True)), r["answer"].split("####")[-1].strip().replace(",", ""))
    return 100.0 * ok / len(rows)


def train_items(tok):
    from datasets import load_dataset
    ds = load_dataset(METAMATH_HF, split="train")
    rows = [r for r in ds if r["type"].startswith("GSM")]
    random.Random(DATA_SEED).shuffle(rows)
    items = []
    for r in rows[:N_TRAIN]:
        p = tok(f"Question: {r['query']}\nAnswer:", add_special_tokens=True).input_ids
        c = tok(" " + r["response"], add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p + c)[:MAXLEN]
        items.append((ids, [-100] * len(p) + c[:max(0, MAXLEN - len(p))]))
    return items


def main(model_dir, mode, seed, out):
    import torch
    import torch.nn.utils.parametrize as Param
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import LoraLayer
    from transformers import AutoModelForCausalLM, AutoTokenizer
    assert mode in ("none", "proj90", "pen10", "oge", "fc"), mode
    seed = int(seed)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(seed); random.seed(seed)
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    ev_w, ev_c, sig = corpora(tok)
    l0 = {"wikitext": lm_loss(base, ev_w), "c4": lm_loss(base, ev_c)}
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
                                            task_type="CAUSAL_LM"))
    mods = {n: m for n, m in model.named_modules() if isinstance(m, LoraLayer)}
    # Sigma_l on the base model (adapter disabled; B = 0 at start anyway), float64 accumulation
    S, cnt = {n: None for n in mods}, {n: 0 for n in mods}

    def hook(m, args, n):
        x = args[0].reshape(-1, args[0].shape[-1]).double()
        S[n] = x.t() @ x if S[n] is None else S[n] + x.t() @ x
        cnt[n] += x.shape[0]
    hs = [m.register_forward_pre_hook(lambda m, a, n=n: hook(m, a, n)) for n, m in mods.items()]
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, N_SIG, 8):
            model(input_ids=torch.tensor(sig[i:i + 8], device="cuda"))
    for h in hs:
        h.remove()
    S = {n: (S[n] / cnt[n]).float() for n in mods}
    w0 = {n: float(((m.base_layer.weight.float() @ S[n]) * m.base_layer.weight.float()).sum()) for n, m in mods.items()}
    items = train_items(tok)

    def collect_covs(use_base=False, n_task=256):
        """Collect float64 second-moment matrices (Tc, Dc, Tg, Dg) + raw token means for FC and fixed OGE."""
        Tc = {n: None for n in mods}; Dc = {n: None for n in mods}; nc = {n: 0 for n in mods}
        Tg = {n: None for n in mods}; Dg = {n: None for n in mods}; ng = {n: 0 for n in mods}
        st = {"cls": "c", "dec": 0}
        def chook(m, args, n):
            x = args[0][0].double()  # [T, d]
            if st["cls"] == "c":
                Tc[n] = x.t() @ x if Tc[n] is None else Tc[n] + x.t() @ x
                v = x[st["dec"]]
                Dc[n] = torch.outer(v, v) if Dc[n] is None else Dc[n] + torch.outer(v, v)
                nc[n] += x.shape[0]
            else:
                Tg[n] = x.t() @ x if Tg[n] is None else Tg[n] + x.t() @ x
                v = x[-1]
                Dg[n] = torch.outer(v, v) if Dg[n] is None else Dg[n] + torch.outer(v, v)
                ng[n] += x.shape[0]
        hs2 = [m.register_forward_pre_hook(lambda m, a, n=n: chook(m, a, n)) for n, m in mods.items()]
        ctx = model.disable_adapter if use_base else (lambda: torch.enable_grad() if False else torch.no_grad())
        model.eval()
        with torch.no_grad(), (model.disable_adapter() if use_base else torch.no_grad()):
            for ids, lab in items[:n_task]:
                dec = next((i for i, v in enumerate(lab) if v != -100), len(ids) - 1) - 1
                st.update(cls="c", dec=max(0, dec))
                model(input_ids=torch.tensor([ids], device="cuda"))
            for ch in sig:
                st.update(cls="g", dec=len(ch) - 1)
                model(input_ids=torch.tensor([ch], device="cuda"))
        for h in hs2:
            h.remove()
        return Tc, Dc, nc, Tg, Dg, ng

    P, ks = {}, []
    if mode == "proj90":
        for n in mods:
            lam, U = torch.linalg.eigh(S[n].double())
            lam, U = lam.flip(0).clamp_min(0), U.flip(1)
            k = int((lam.cumsum(0) < EPS_E * lam.sum()).sum()) + 1
            P[n] = U[:, :k].float(); ks.append(k)

    if mode == "oge":
        # Fixed OGE/FoLoRA: G = Cp V diag(s) V^T = L R diag(s) R^T L^{-1} (exact identity at lam=0, Cp-contractive)
        Tc, Dc, nc, Tg, Dg, ng = collect_covs(use_base=True, n_task=256)
        oge_lam, oge_smin, oge_reg = 4.0, 0.3, 0.01

        class OgeGate(torch.nn.Module):
            def __init__(self, A0, G):
                super().__init__()
                self.register_buffer("A0", A0.detach().clone(), persistent=False)
                self.register_buffer("G", G, persistent=False)
            def forward(self, Z):
                return (self.A0.float() + Z.float() @ self.G).to(Z.dtype)
            def right_inverse(self, A):
                return torch.zeros_like(A)

        for n, m in mods.items():
            d = Tc[n].shape[0]
            I = torch.eye(d, device="cuda", dtype=torch.float64)
            Ct = Tc[n] / nc[n] + oge_reg * I
            Cp = Tg[n] / ng[n] + oge_reg * I
            Lc = torch.linalg.cholesky(0.5 * (Cp + Cp.t()))
            Li = torch.linalg.solve_triangular(Lc, I, upper=False)
            gam, R = torch.linalg.eigh(Li @ Ct @ Li.t())
            sg = (gam / (gam + oge_lam)).clamp_min(oge_smin)
            G = (Lc @ (R * sg[None, :]) @ R.t() @ Li).float()
            Param.register_parametrization(m.lora_A["default"], "weight", OgeGate(m.lora_A["default"].weight, G))

    def project():
        with torch.no_grad():
            for n, m in mods.items():
                A = m.lora_A["default"].weight
                A.sub_((A.float() @ P[n] @ P[n].t()).to(A.dtype))

    def penalty():
        tot = 0.0
        for n, m in mods.items():
            A, B = m.lora_A["default"].weight.float(), m.lora_B["default"].weight.float()
            tot = tot + m.scaling["default"] ** 2 * ((B.t() @ B) * (A @ S[n] @ A.t())).sum() / w0[n]
        return tot

    if mode == "proj90":
        project()
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    steps = math.ceil(len(items) / BATCH)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    warm = int(round(WARM * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))
    model.train()
    t0, log = time.time(), []
    for s in range(steps):
        bi = [items[j] for j in order[s * BATCH:(s + 1) * BATCH]]
        L = max(len(x[0]) for x in bi)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in bi], device="cuda")
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in bi], device="cuda")
        att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in bi], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        tot = loss + (10.0 * penalty() if mode == "pen10" else 0.0)
        tot.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if mode == "proj90":
            project()
        if s % 50 == 0 or s == steps - 1:
            log.append({"step": s, "loss": float(loss)})
            print("JIN_STEP", json.dumps(log[-1]), flush=True)
    if mode == "oge":
        for m in mods.values():
            Param.remove_parametrizations(m.lora_A["default"], "weight", leave_parametrized=True)
    model.eval()

    def eval_current(tag, k_mean=0):
        with torch.no_grad():
            dWF2, dWS = 0.0, []
            for n, m in mods.items():
                dW = m.scaling["default"] * m.lora_B["default"].weight.float() @ m.lora_A["default"].weight.float()
                dWF2 += float((dW ** 2).sum())
                dWS.append(math.sqrt(float(((dW @ S[n]) * dW).sum()) / w0[n]))
        return {"mode": tag, "seed": seed, "steps": steps, "train_s": round(time.time() - t0, 1),
                "forgetting": {"wikitext": lm_loss(model, ev_w) - l0["wikitext"], "c4": lm_loss(model, ev_c) - l0["c4"]},
                "base_loss": l0, "gsm8k_acc": gsm8k(model, tok), "dW_F": math.sqrt(dWF2), "dW_Sigma": sum(dWS) / len(dWS),
                "k_mean": k_mean, "modules": len(mods)}

    if mode != "fc":
        res = eval_current(mode, sum(ks) / len(ks) if ks else 0)
        res["log"] = log
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
        print("JIN_DONE", json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
        return

    # mode == "fc": post-hoc evaluation of FC (mu grid + w_dec=0 ablation), uniform interpolation, and Jin90 post-hoc
    # on the trained SFT LoRA adapter (no retraining!).
    orig_A = {n: m.lora_A["default"].weight.detach().clone() for n, m in mods.items()}
    Tc, Dc, nc, Tg, Dg, ng = collect_covs(use_base=False, n_task=256)
    parent = os.path.dirname(out.rstrip("/"))
    variants = []

    def save_var(tag, res):
        d = os.path.join(parent, f"{tag}-s{seed}")
        os.makedirs(d, exist_ok=True)
        json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
        print("JIN_DONE", json.dumps(res), flush=True)
        variants.append(res)

    # 1. FC grid (w_dec = 0.5) and w_dec = 0.0 ablation
    for w_dec, prefix in ((0.5, "fc"), (0.0, "fc-nodec")):
        mus = (0.25, 1.0, 4.0, 16.0) if w_dec == 0.5 else (1.0, 4.0)
        for mu in mus:
            with torch.no_grad():
                for n, m in mods.items():
                    d = Tc[n].shape[0]
                    I = torch.eye(d, device="cuda", dtype=torch.float64)
                    Sc = (1.0 - w_dec) * Tc[n] / Tc[n].trace() + w_dec * Dc[n] / Dc[n].trace()
                    Sg = (1.0 - w_dec) * Tg[n] / Tg[n].trace() + w_dec * Dg[n] / Dg[n].trace()
                    eps = 0.1 / d
                    ScE = Sc + eps * I
                    M = mu * Sg + ScE
                    Lc = torch.linalg.cholesky(0.5 * (M + M.t()))
                    Aw = orig_A[n].double()
                    At = torch.cholesky_solve(ScE @ Aw.t(), Lc)
                    m.lora_A["default"].weight.copy_(At.t().to(Aw.dtype))
            save_var(f"{prefix}-mu{mu:g}", eval_current(f"{prefix}-mu{mu:g}"))

    # 2. Uniform interpolation (WiSE-FT) alpha grid
    for alpha in (0.25, 0.5, 0.75, 0.875):
        with torch.no_grad():
            for n, m in mods.items():
                m.lora_A["default"].weight.copy_(orig_A[n] * alpha)
        save_var(f"interp-a{alpha:g}", eval_current(f"interp-a{alpha:g}"))

    # 3. Jin 90% post-hoc projection (ablation: FC without Sc)
    ks_post = []
    with torch.no_grad():
        for n, m in mods.items():
            Sg = 0.5 * Tg[n] / Tg[n].trace() + 0.5 * Dg[n] / Dg[n].trace()
            lam, U = torch.linalg.eigh(0.5 * (Sg + Sg.t()))
            lam, U = lam.flip(0).clamp_min(0), U.flip(1)
            k = int((lam.cumsum(0) < EPS_E * lam.sum()).sum()) + 1
            Pk = U[:, :k]
            Aw = orig_A[n].double()
            m.lora_A["default"].weight.copy_((Aw - (Aw @ Pk) @ Pk.t()).to(Aw.dtype))
            ks_post.append(k)
    save_var("jin90-posthoc", eval_current("jin90-posthoc", sum(ks_post) / len(ks_post)))

    # Write marker result.json in out so sbatch skips if rerun
    json.dump({"mode": "fc", "seed": seed, "variants": [v["mode"] for v in variants]},
              open(os.path.join(out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
