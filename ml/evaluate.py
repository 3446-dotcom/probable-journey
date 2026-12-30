"""Evaluation metrics for README benchmarks: EER, ROC-AUC, threshold sweep, and DER."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import numpy as np


def compute_roc_auc(y_true: Iterable[int], y_scores: Iterable[float]) -> float:
    """Compute ROC-AUC using rank-sum (Mann-Whitney U), requiring no external deps."""
    yt = np.asarray(list(y_true), dtype=np.int64)
    ys = np.asarray(list(y_scores), dtype=np.float64)
    pos = ys[yt == 1]
    neg = ys[yt == 0]
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both positive and negative trials are required to compute ROC-AUC.")

    # Exact pairwise comparison with 0.5 for ties
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return wins / float(pos.size * neg.size)


def compute_eer(y_true: Iterable[int], y_scores: Iterable[float]) -> Dict[str, float]:
    """Compute Equal Error Rate (EER) and the cosine threshold where FAR ~= FRR."""
    yt = np.asarray(list(y_true), dtype=np.int64)
    ys = np.asarray(list(y_scores), dtype=np.float64)
    if yt.size == 0:
        raise ValueError("Empty trial arrays.")

    thresholds = np.unique(np.concatenate([ys, np.linspace(ys.min(), ys.max(), 200)]))
    best_diff = float("inf")
    best_eer = 1.0
    best_thr = float(thresholds[0])
    best_far = 1.0
    best_frr = 1.0

    pos_total = max(1, int(np.sum(yt == 1)))
    neg_total = max(1, int(np.sum(yt == 0)))

    for thr in thresholds:
        preds = (ys >= thr).astype(np.int64)
        far = float(np.sum((preds == 1) & (yt == 0))) / float(neg_total)
        frr = float(np.sum((preds == 0) & (yt == 1))) / float(pos_total)
        diff = abs(far - frr)
        if diff < best_diff:
            best_diff = diff
            best_eer = 0.5 * (far + frr)
            best_thr = float(thr)
            best_far = far
            best_frr = frr

    return {
        "eer": round(best_eer, 6),
        "threshold": round(best_thr, 4),
        "far": round(best_far, 6),
        "frr": round(best_frr, 6),
    }


def compute_der_simple(
    reference_segments: List[Tuple[float, float, str]],
    hypothesis_segments: List[Tuple[float, float, str]],
    step_sec: float = 0.01,
) -> Dict[str, float]:
    """Compute frame-level Diarization Error Rate (DER) with miss, false alarm, and confusion.

    Note: for official benchmark submissions with Hungarian speaker mapping, use pyannote.metrics.
    """
    if not reference_segments:
        return {"der": 0.0, "miss_rate": 0.0, "false_alarm_rate": 0.0, "confusion_rate": 0.0}

    max_end = max(
        max(s[1] for s in reference_segments),
        max((s[1] for s in hypothesis_segments), default=0.0),
    )
    n_steps = max(1, int(np.ceil(max_end / step_sec)))

    ref_total = 0
    missed = 0
    false_alarm = 0
    confusion = 0

    for i in range(n_steps):
        t = (i + 0.5) * step_sec
        ref_spk = {spk for start, end, spk in reference_segments if start <= t < end}
        hyp_spk = {spk for start, end, spk in hypothesis_segments if start <= t < end}

        ref_total += len(ref_spk)
        if len(ref_spk) > len(hyp_spk):
            missed += len(ref_spk) - len(hyp_spk)
        elif len(hyp_spk) > len(ref_spk):
            false_alarm += len(hyp_spk) - len(ref_spk)

        common = min(len(ref_spk), len(hyp_spk))
        matched = len(ref_spk & hyp_spk)
        confusion += max(0, common - matched)

    denom = max(1, ref_total)
    miss_rate = missed / denom
    fa_rate = false_alarm / denom
    conf_rate = confusion / denom
    return {
        "der": round(miss_rate + fa_rate + conf_rate, 6),
        "miss_rate": round(miss_rate, 6),
        "false_alarm_rate": round(fa_rate, 6),
        "confusion_rate": round(conf_rate, 6),
    }


def evaluate_verification_suite(y_true: Iterable[int], y_scores: Iterable[float]) -> Dict[str, object]:
    eer_info = compute_eer(y_true, y_scores)
    auc = compute_roc_auc(y_true, y_scores)
    return {
        "roc_auc": round(auc, 6),
        **eer_info,
    }


if __name__ == "__main__":
    # Quick synthetic sanity check
    rng = np.random.default_rng(42)
    genuine = rng.normal(loc=0.82, scale=0.07, size=100)
    impostor = rng.normal(loc=0.32, scale=0.10, size=100)
    y = np.concatenate([np.ones(100, dtype=int), np.zeros(100, dtype=int)])
    s = np.concatenate([genuine, impostor])
    print("Verification demo:", evaluate_verification_suite(y, s))
