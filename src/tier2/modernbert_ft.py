"""End-to-end 5-fold ModernBERT-large fine-tuning (P100/T4 safe, no torch.compile)."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tier1.postprocess import log_softmax
from src.tier2.heads import FullSharedPromptGaussianHead
from src.validation import compute_balanced_accuracy


def _make_modernbert_model(model_dir: Path, n_classes: int):
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, num_labels=n_classes)
    if hasattr(cfg, "reference_compile"):
        cfg.reference_compile = False
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            config=cfg,
            local_files_only=True,
            attn_implementation="sdpa",
            ignore_mismatched_sizes=True,
        )
    except (ValueError, RuntimeError):
        model = AutoModelForSequenceClassification.from_pretrained(
            model_dir,
            config=cfg,
            local_files_only=True,
            attn_implementation="eager",
            ignore_mismatched_sizes=True,
        )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    return model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))


def finetune_modernbert_cv(
    model_path: str | Path,
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    y_idx: np.ndarray,
    prompts: np.ndarray,
    folds: np.ndarray,
    oof_groups: np.ndarray,
    test_groups: np.ndarray,
    n_classes: int,
    cache_dir: Path,
    *,
    max_len: int = 768,
    epochs: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    lr: float = 3e-5,
    seed: int = 42,
) -> dict[str, float]:
    """Fine-tune ModernBERT-large across all 5 prompt-grouped folds + train Gaussian head on FT emb."""
    import torch
    from torch import nn
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    cache_dir.mkdir(parents=True, exist_ok=True)
    ft_path = cache_dir / "modernbert_large_ft.npz"
    gauss_path = cache_dir / "modernbert_ft_gauss.npz"

    if ft_path.exists() and gauss_path.exists():
        sc1 = compute_balanced_accuracy(y_idx, np.load(ft_path)["oof_logp"].argmax(axis=1))
        sc2 = compute_balanced_accuracy(y_idx, np.load(gauss_path)["oof_logp"].argmax(axis=1))
        print(f"[tier2] Loaded modernbert_large_ft={sc1:.5f} | modernbert_ft_gauss={sc2:.5f}", flush=True)
        return {"modernbert_large_ft": sc1, "modernbert_ft_gauss": sc2}

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()
    model_dir = Path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

    tr_enc = tokenizer(
        [str(t) for t in train_texts],
        truncation=True,
        max_length=max_len,
        padding=False,
    )
    te_enc = tokenizer(
        [str(t) for t in test_texts],
        truncation=True,
        max_length=max_len,
        padding=False,
    )
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def collate(enc_dict, indices):
        seqs = [enc_dict["input_ids"][i] for i in indices]
        width = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), width), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), width), dtype=torch.long)
        for r, s in enumerate(seqs):
            inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
            att[r, : len(s)] = 1
        return inp, att

    def predict_and_embed(model, enc_dict, n_items: int, eval_bs: int = 16):
        model.eval()
        logits_all = np.zeros((n_items, n_classes), dtype=np.float64)
        emb_all = None
        order = np.argsort([len(enc_dict["input_ids"][i]) for i in range(n_items)], kind="stable")
        with torch.inference_mode():
            for start in range(0, n_items, eval_bs):
                idx = order[start : start + eval_bs]
                inp, att = collate(enc_dict, idx)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    out = model(
                        input_ids=inp.to(device),
                        attention_mask=att.to(device),
                        output_hidden_states=True,
                    )
                logits_all[idx] = out.logits.float().cpu().numpy()
                last_h = out.hidden_states[-1].float().cpu()
                m = att.unsqueeze(-1).float()
                pooled = ((last_h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)).numpy()
                if emb_all is None:
                    emb_all = np.zeros((n_items, pooled.shape[1]), dtype=np.float32)
                emb_all[idx] = pooled
        return log_softmax(logits_all), emb_all

    n_folds = int(folds.max()) + 1
    oof_lp = np.zeros((len(train_texts), n_classes), dtype=np.float64)
    te_lp_acc = np.zeros((len(test_texts), n_classes), dtype=np.float64)
    oof_gauss_lp = np.zeros((len(train_texts), n_classes), dtype=np.float64)
    te_gauss_acc = np.zeros((len(test_texts), n_classes), dtype=np.float64)

    t_all = time.monotonic()
    for fold in range(n_folds):
        t_f = time.monotonic()
        torch.manual_seed(seed + fold)
        tr_idx = np.flatnonzero(folds != fold)
        va_idx = np.flatnonzero(folds == fold)

        model = _make_modernbert_model(model_dir, n_classes)
        counts = np.bincount(y_idx[tr_idx], minlength=n_classes).astype(np.float32)
        cw = counts.sum() / np.maximum(n_classes * counts, 1.0)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(cw, dtype=torch.float32, device=device),
            label_smoothing=0.05,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        steps_per_epoch = max(1, (len(tr_idx) + batch_size - 1) // batch_size)
        total_steps = max(1, (steps_per_epoch * epochs) // grad_accum)
        sched = get_cosine_schedule_with_warmup(
            opt, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_va_score = -1.0
        best_va_lp = None
        best_state = None
        rng = np.random.default_rng(seed + fold)

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(tr_idx)
            opt.zero_grad(set_to_none=True)
            for step, start in enumerate(range(0, len(perm), batch_size), 1):
                b_idx = perm[start : start + batch_size]
                inp, att = collate(tr_enc, b_idx)
                yb = torch.tensor(y_idx[b_idx], dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):
                    logits = model(input_ids=inp.to(device), attention_mask=att.to(device)).logits
                    loss = loss_fn(logits, yb) / grad_accum
                scaler.scale(loss).backward()
                if step % grad_accum == 0 or start + batch_size >= len(perm):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()

            # Evaluate epoch on validation fold
            va_enc_sub = {"input_ids": [tr_enc["input_ids"][i] for i in va_idx]}
            va_lp_ep, _ = predict_and_embed(model, va_enc_sub, len(va_idx))
            sc_ep = compute_balanced_accuracy(y_idx[va_idx], va_lp_ep.argmax(axis=1))
            print(
                f"[modernbert] fold {fold + 1}/{n_folds} ep {ep + 1}/{epochs} | val BalAcc={sc_ep:.5f}",
                flush=True,
            )
            if sc_ep > best_va_score:
                best_va_score = sc_ep
                best_va_lp = va_lp_ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None and best_va_lp is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

        # Extract fine-tuned embeddings for train/val/test to fit Shared-Prompt Gaussian head
        tr_enc_sub = {"input_ids": [tr_enc["input_ids"][i] for i in tr_idx]}
        va_enc_sub = {"input_ids": [tr_enc["input_ids"][i] for i in va_idx]}
        _, tr_emb = predict_and_embed(model, tr_enc_sub, len(tr_idx))
        va_lp_best, va_emb = predict_and_embed(model, va_enc_sub, len(va_idx))
        te_lp_best, te_emb = predict_and_embed(model, te_enc, len(test_texts))

        oof_lp[va_idx] = va_lp_best
        te_lp_acc += te_lp_best / n_folds

        g_head = FullSharedPromptGaussianHead(wpca_dim=192)
        g_va_lp, g_te_lp = g_head.fit_predict(
            tr_emb,
            y_idx[tr_idx],
            prompts[tr_idx],
            va_emb,
            oof_groups[va_idx],
            te_emb,
            test_groups,
            n_classes,
        )
        oof_gauss_lp[va_idx] = g_va_lp
        te_gauss_acc += g_te_lp / n_folds

        g_sc = compute_balanced_accuracy(y_idx[va_idx], g_va_lp.argmax(axis=1))
        print(
            f"[modernbert] fold {fold + 1}/{n_folds} done ({time.monotonic() - t_f:.1f}s) | "
            f"FT={best_va_score:.5f} | FT+Gauss={g_sc:.5f}",
            flush=True,
        )

        del model, best_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_lp = log_softmax(oof_lp)
    te_lp_acc = log_softmax(te_lp_acc)
    oof_gauss_lp = log_softmax(oof_gauss_lp)
    te_gauss_acc = log_softmax(te_gauss_acc)

    np.savez_compressed(ft_path, oof_logp=oof_lp, test_logp=te_lp_acc)
    np.savez_compressed(gauss_path, oof_logp=oof_gauss_lp, test_logp=te_gauss_acc)

    sc_ft = compute_balanced_accuracy(y_idx, oof_lp.argmax(axis=1))
    sc_g = compute_balanced_accuracy(y_idx, oof_gauss_lp.argmax(axis=1))
    print(
        f"[modernbert] COMPLETE ({time.monotonic() - t_all:.1f}s) | "
        f"OOF FT={sc_ft:.5f} | OOF FT+Gauss={sc_g:.5f}",
        flush=True,
    )
    return {"modernbert_large_ft": sc_ft, "modernbert_ft_gauss": sc_g}
