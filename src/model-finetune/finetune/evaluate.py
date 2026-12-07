"""Evaluation that mirrors how the app uses SigLIP.

For every source (cnfood241, bd33, ccap) and text language (en; zh for CNFOOD):
    top1 / top5          photo vs every class name of that source (hard, many look-alikes)
    menu_top1 / menu_mrr photo vs its true dish + (menu_size - 1) random other dishes of the same
                         source: the app's situation, a menu of about 10 items
    menu_ece             calibration of the app's per-item softmax P(choice) on those menus
    p_match_pos / _neg   mean sigmoid(scale * cos + bias) for the true dish / a random other dish
    match_ece            calibration of that sigmoid as a yes/no probability (pos + neg pairs)
"""

from __future__ import annotations

import numpy as np
import torch

from finetune.data import EvalImages, ShardStore, eval_text


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def ranking_metrics(sim: np.ndarray, true_col: np.ndarray, scale: float, bias: float, menu_size: int,
                    seed: int = 0) -> dict[str, float]:
    """sim [N images, C classes] cosine; true_col [N] column of the true class."""
    n, c = sim.shape
    rows = np.arange(n)
    true_sim = sim[rows, true_col]
    rank_all = (sim > true_sim[:, None]).sum(1)                       # 0 = best
    out = {"n": int(n), "n_classes": int(c),
           "top1": float((rank_all == 0).mean()), "top5": float((rank_all < 5).mean())}

    rng = np.random.default_rng(seed)
    k = min(menu_size, c)
    menu_cols = np.empty((n, k), dtype=np.int64)
    for i in range(n):
        others = rng.choice(c - 1, size=k - 1, replace=False)
        others = others + (others >= true_col[i])                     # skip the true column
        menu_cols[i] = np.concatenate([[true_col[i]], others])
    msim = sim[rows[:, None], menu_cols]                              # true item is column 0
    mrank = (msim[:, 1:] > msim[:, :1]).sum(1)
    logits = msim * scale
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    out.update({"menu_size": int(k), "menu_top1": float((mrank == 0).mean()),
                "menu_top3": float((mrank < 3).mean()), "menu_mrr": float((1.0 / (mrank + 1)).mean()),
                "menu_ece": ece(p.max(1), (p.argmax(1) == 0).astype(float))})

    neg_col = menu_cols[:, 1] if k > 1 else true_col
    sig = lambda x: 1.0 / (1.0 + np.exp(-(x * scale + bias)))       # noqa: E731
    p_pos, p_neg = sig(true_sim), sig(sim[rows, neg_col])
    out.update({"p_match_pos": float(p_pos.mean()), "p_match_neg": float(p_neg.mean()),
                "match_ece": ece(np.concatenate([p_pos, p_neg]), np.concatenate([np.ones(n), np.zeros(n)]))})
    return out


@torch.no_grad()
def embed_images(wrapper, store: ShardStore, indices: np.ndarray, processor, device, dtype, batch_size: int,
                 num_workers: int) -> torch.Tensor:
    loader = torch.utils.data.DataLoader(EvalImages(store, processor, indices), batch_size=batch_size,
                                         num_workers=num_workers, pin_memory=device.type == "cuda")
    feats = []
    for px in loader:
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            feats.append(wrapper.image_features(px.to(device, non_blocking=True)).float().cpu())
    return torch.cat(feats) if feats else torch.zeros(0)


@torch.no_grad()
def embed_texts(wrapper, texts: list[str], tokenizer, device, dtype, batch_size: int = 256) -> torch.Tensor:
    out = []
    for s in range(0, len(texts), batch_size):
        tok = tokenizer(texts[s:s + batch_size], padding="max_length", max_length=64, truncation=True, return_tensors="pt")
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            out.append(wrapper.text_features(tok["input_ids"].to(device)).float().cpu())
    return torch.cat(out)


def evaluate(wrapper, store: ShardStore, classes: list[dict], processor, device, dtype, menu_size: int,
             batch_size: int = 64, num_workers: int = 4, seed: int = 0) -> dict[str, dict[str, float]]:
    """-> {"<source>/<lang>": metrics}."""
    wrapper.eval()
    scale, bias = float(wrapper.log_scale.detach().exp()), float(wrapper.bias.detach())
    results: dict[str, dict[str, float]] = {}
    for source, idx in store.by_source().items():
        src_classes = [c for c in classes if c["source"] == source]
        img = embed_images(wrapper, store, idx, processor, device, dtype, batch_size, num_workers)
        langs = ["en", "zh"] if any(c.get("names_zh") for c in src_classes) else ["en"]
        for lang in langs:
            # one column per distinct text: classes with the same name (e.g. two ccap captions that
            # normalise to the same dish) are the same answer for a text matcher
            class_text = {c["id"]: eval_text(c, lang) for c in src_classes}
            texts = sorted(set(class_text.values()))
            col = {t: j for j, t in enumerate(texts)}
            true_col = np.array([col[class_text[int(store.class_ids[i])]] for i in idx])
            txt = embed_texts(wrapper, texts, processor.tokenizer, device, dtype)
            sim = (img @ txt.T).numpy()
            results[f"{source}/{lang}"] = ranking_metrics(sim, true_col, scale, bias, menu_size, seed)
    return results


def selection_score(results: dict[str, dict[str, float]]) -> float:
    """Model selection on val: mean menu top-1 over the English texts of the training sources."""
    keys = [k for k in ("cnfood241/en", "bd33/en") if k in results]
    return float(np.mean([results[k]["menu_top1"] for k in keys])) if keys else 0.0
