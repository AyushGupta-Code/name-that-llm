"""GPU multi-layer hidden-state & token-likelihood feature extractors for Qwen3 / causal backbones."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.tier1.features import capped_agglo

STYLE_INSTRUCTION = (
    "Instruct: Identify the language model that generated the text based on its writing style.\n"
    "Query: "
)


def resolve_kaggle_model_dir(
    model_ref: str,
    fallback_keywords: Sequence[str] = (),
) -> Path:
    """Locate an attached Kaggle Model directory across both Kaggle mount layouts."""
    direct = Path(model_ref)
    if direct.exists() and (direct / "config.json").is_file():
        return direct

    parts = [p for p in model_ref.strip("/").split("/") if p]
    candidates: list[Path] = []
    if len(parts) >= 4:
        # e.g. qwen-lm/qwen-3-embedding/Transformers/4b/1
        owner, model_name, fw = parts[0], parts[1], parts[2].lower()
        rest = parts[3:]
        candidates.append(Path("/kaggle/input") / model_name / fw / Path(*rest))
        candidates.append(Path("/kaggle/input") / model_name / parts[2] / Path(*rest))
        candidates.append(Path("/kaggle/input/models") / owner / model_name / fw / Path(*rest))
        candidates.append(Path("/kaggle/input/models") / owner / model_name / parts[2] / Path(*rest))
        candidates.append(Path("/kaggle/input") / Path(*parts))
        candidates.append(Path("/kaggle/input/models") / Path(*parts))

    for cand in candidates:
        if cand.exists() and (cand / "config.json").is_file():
            return cand

    # Fallback recursive scan under /kaggle/input
    root = Path("/kaggle/input")
    if root.exists():
        kws = [k.lower() for k in fallback_keywords] if fallback_keywords else [parts[1].lower()]
        for cfg in root.rglob("config.json"):
            s = str(cfg.parent).lower()
            if all(k in s for k in kws):
                return cfg.parent

    raise FileNotFoundError(
        f"Could not locate model '{model_ref}'. Checked: {[str(c) for c in candidates]}"
    )


def infer_embedding_prompt_groups(
    embeddings: np.ndarray,
    cap: int = 18,
    thr: float = 0.62,
) -> np.ndarray:
    """Cluster texts into prompt groups via L2-normalized embedding cosine similarity."""
    emb = np.asarray(embeddings, dtype=np.float32)
    n = len(emb)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_norm = emb / np.maximum(norms, 1e-8)
    sim = emb_norm @ emb_norm.T
    return capped_agglo(sim, cap=cap, thr=thr)


def _select_depths(num_hidden_layers: int, n_depths: int = 8) -> tuple[int, ...]:
    """Select evenly spaced transformer depths (1-indexed hidden_states indices)."""
    if num_hidden_layers <= n_depths:
        return tuple(range(1, num_hidden_layers + 1))
    # Concentrate slightly more in mid-to-late style layers while keeping early lexical layers
    grid = np.linspace(max(2, num_hidden_layers // 12), num_hidden_layers, n_depths)
    depths = sorted({round(float(x)) for x in grid})
    return tuple(depths)


def _compute_token_lm_stats(logits_slice, target_ids, valid_mask) -> np.ndarray:
    """Compute per-sequence token-level log-prob / entropy / rank stats (1 seq at a time for low VRAM)."""
    import torch.nn.functional as F

    stats_list = []
    for i in range(logits_slice.shape[0]):
        m = valid_mask[i]
        n_tok = int(m.sum().item())
        if n_tok < 2:
            stats_list.append(np.zeros(22, dtype=np.float32))
            continue

        # Slice ONLY valid tokens for one sequence -> ~150-300 MB peak instead of 5+ GB
        seq_logits = logits_slice[i, m].float()  # (T, V)
        seq_targets = target_ids[i, m]  # (T,)
        log_probs = F.log_softmax(seq_logits, dim=-1)  # (T, V)
        token_lp = log_probs.gather(-1, seq_targets.unsqueeze(-1)).squeeze(-1)  # (T,)
        entropy = -(log_probs.exp() * log_probs).sum(dim=-1)  # (T,)
        max_lp = log_probs.max(dim=-1).values
        lp_gap = max_lp - token_lp
        top20_vals = log_probs.topk(k=20, dim=-1).values
        t1 = float((lp_gap <= 1e-5).float().mean().item())
        t5 = float((token_lp >= top20_vals[:, 4] - 1e-5).float().mean().item())
        t20 = float((token_lp >= top20_vals[:, 19] - 1e-5).float().mean().item())

        lp = token_lp.cpu().numpy()
        ent = entropy.cpu().numpy()
        gap = lp_gap.cpu().numpy()
        del seq_logits, log_probs, token_lp, entropy, max_lp, lp_gap, top20_vals

        hi_ent_mask = ent >= np.percentile(ent, 75)
        hi_lp = lp[hi_ent_mask] if np.any(hi_ent_mask) else lp
        hi_gap = gap[hi_ent_mask] if np.any(hi_ent_mask) else gap

        q10, q25, q50, q75, q90 = np.percentile(lp, [10, 25, 50, 75, 90])
        eq50, eq90 = np.percentile(ent, [50, 90])

        mid = n_tok // 2
        lp_drift = float(lp[mid:].mean() - lp[:mid].mean())
        ent_drift = float(ent[mid:].mean() - ent[:mid].mean())

        row = np.array(
            [
                float(lp.mean()),
                float(lp.std()),
                float(q10),
                float(q25),
                float(q50),
                float(q75),
                float(q90),
                float(ent.mean()),
                float(ent.std()),
                float(eq50),
                float(eq90),
                float(gap.mean()),
                float(gap.std()),
                float(hi_lp.mean()),
                float(hi_lp.std()),
                float(hi_gap.mean()),
                t1,
                t5,
                t20,
                lp_drift,
                ent_drift,
                float(np.log1p(n_tok)),
            ],
            dtype=np.float32,
        )
        stats_list.append(row)
    return np.stack(stats_list, axis=0)


def extract_multilayer_features(
    model_path: str | Path,
    texts: Sequence[str],
    *,
    instruction: str = "",
    max_len: int = 512,
    n_depths: int = 8,
    token_budget: int = 4096,
    extract_lm_stats: bool = False,
    pool_mode: str = "last_and_mean",
) -> dict[str, np.ndarray]:
    """Extract multi-layer hidden states (+ optional token LM likelihood stats) OOM-safely on GPU.

    Returns dict with:
      - 'layer_feats': float32 array (N, n_depths * D) or (N, 2 * n_depths * D)
      - 'semantic_emb': float32 array (N, D) final-layer L2-normalized embedding for clustering
      - 'lm_stats': optional float32 array (N, 22) when extract_lm_stats=True
    """
    import torch
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.monotonic()
    model_dir = Path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else pad_id

    n_gpus = torch.cuda.device_count()
    load_kwargs: dict = {
        "local_files_only": True,
        "dtype": torch.float16 if n_gpus >= 1 else torch.float32,
        "attn_implementation": "sdpa",
    }
    if n_gpus >= 1:
        max_memory = {
            i: f"{max(1, int(torch.cuda.get_device_properties(i).total_memory * 0.86 / 2**30))}GiB"
            for i in range(n_gpus)
        }
        load_kwargs["device_map"] = "auto"
        load_kwargs["max_memory"] = max_memory

    cls = AutoModelForCausalLM if extract_lm_stats else AutoModel
    try:
        model = cls.from_pretrained(model_dir, **load_kwargs).eval()
    except (ValueError, RuntimeError):
        load_kwargs["attn_implementation"] = "eager"
        model = cls.from_pretrained(model_dir, **load_kwargs).eval()

    first_dev = next(model.parameters()).device
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    n_layers = int(cfg.num_hidden_layers)
    hidden_size = int(cfg.hidden_size)
    depths = _select_depths(n_layers, n_depths=n_depths)
    print(
        f"[extract] {model_dir.name} | gpus={n_gpus} | layers={n_layers} | depths={depths} | lm_stats={extract_lm_stats}",
        flush=True,
    )

    prefix_ids = tokenizer(instruction, add_special_tokens=False)["input_ids"] if instruction else []
    prefix_len = len(prefix_ids)
    encoded: list[list[int]] = []
    for raw in texts:
        text = raw if isinstance(raw, str) else str(raw)
        body = tokenizer(text, truncation=True, max_length=max_len - prefix_len - 1, add_special_tokens=False)["input_ids"]
        seq = prefix_ids + body + [eos_id]
        encoded.append(seq)

    n = len(encoded)
    order = np.argsort([len(s) for s in encoded], kind="stable")
    mult = 2 if pool_mode == "last_and_mean" else 1
    layer_feats = np.zeros((n, len(depths) * mult * hidden_size), dtype=np.float16)
    semantic_emb = np.zeros((n, hidden_size), dtype=np.float32)
    lm_stats = np.zeros((n, 22), dtype=np.float32) if extract_lm_stats else None

    budget = int(token_budget)
    done = 0
    with torch.inference_mode():
        while done < n:
            end = done + 1
            while end < n and (end - done + 1) * len(encoded[order[end]]) <= budget:
                end += 1
            batch_idx = order[done:end]
            width = max(len(encoded[i]) for i in batch_idx)
            inp = torch.full((len(batch_idx), width), pad_id, dtype=torch.long)
            att = torch.zeros((len(batch_idx), width), dtype=torch.long)
            lengths = torch.zeros(len(batch_idx), dtype=torch.long)
            for r, i in enumerate(batch_idx):
                seq = encoded[i]
                inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                att[r, : len(seq)] = 1
                lengths[r] = len(seq)

            try:
                out = model(
                    input_ids=inp.to(first_dev),
                    attention_mask=att.to(first_dev),
                    output_hidden_states=True,
                    use_cache=False,
                )
                hs = out.hidden_states
                row_ar = torch.arange(len(batch_idx))
                last_pos = lengths - 1
                body_mask = att.bool().clone()
                if prefix_len > 0:
                    body_mask[:, :prefix_len] = False
                body_mask[row_ar, last_pos] = False
                empty_body = body_mask.sum(dim=1) == 0
                if empty_body.any():
                    body_mask[empty_body] = att[empty_body].bool()

                per_depth = []
                for d in depths:
                    h = hs[d].detach().float().cpu()
                    last_vec = h[row_ar, last_pos]
                    if pool_mode == "last_and_mean":
                        bm = body_mask.unsqueeze(-1).float()
                        mean_vec = (h * bm).sum(dim=1) / bm.sum(dim=1).clamp(min=1.0)
                        per_depth.append(torch.cat([last_vec, mean_vec], dim=-1))
                    elif pool_mode == "mean":
                        bm = body_mask.unsqueeze(-1).float()
                        per_depth.append((h * bm).sum(dim=1) / bm.sum(dim=1).clamp(min=1.0))
                    else:
                        per_depth.append(last_vec)

                cat_feats = torch.cat(per_depth, dim=-1).numpy().astype(np.float16)
                layer_feats[batch_idx] = cat_feats

                final_h = hs[-1].detach().float().cpu()
                sem = final_h[row_ar, last_pos].numpy()
                sem /= np.maximum(np.linalg.norm(sem, axis=1, keepdims=True), 1e-8)
                semantic_emb[batch_idx] = sem

                if extract_lm_stats and lm_stats is not None:
                    logits = out.logits[:, :-1, :]
                    targets = inp[:, 1:].to(logits.device)
                    val_mask = att[:, 1:] == 1
                    if prefix_len > 0:
                        val_mask[:, : max(0, prefix_len - 1)] = False
                    lm_stats[batch_idx] = _compute_token_lm_stats(
                        logits, targets, val_mask.to(logits.device)
                    )
                del out, hs
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch_idx) == 1:
                    raise
                budget = max(width, budget // 2)
                print(f"[extract] OOM -> reducing token_budget to {budget}", flush=True)
                continue

            done = end
            if done % 500 < len(batch_idx) or done == n:
                print(
                    f"[extract] {model_dir.name}: {done}/{n} ({time.monotonic() - t0:.1f}s)",
                    flush=True,
                )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    result: dict[str, np.ndarray] = {
        "layer_feats": layer_feats,
        "semantic_emb": semantic_emb,
    }
    if lm_stats is not None:
        result["lm_stats"] = lm_stats
    return result
