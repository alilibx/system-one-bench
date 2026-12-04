"""System One Bench v2 Scoring & Paired Statistical Significance Engine.

Pure Python stdlib (zero external dependencies, zero version drift).
Fixes every v1 scoring bug and adds first-class probabilistic, escalation, ordinal,
robustness, and paired bootstrap significance metrics.

Outputs ONLY public aggregate files (`results_v2.json` and `significance.json`);
raw per-case predictions remain strictly inside the Private Vault.

Usage:
  python3 -m v2.scorer \\
    --vault /path/to/s1bench-private --split eval --lock v2/data.lock.json \\
    --runs /path/to/s1bench-private/runs/eval/* \\
    --out v2/results_v2.json --sig-out v2/significance.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import defaultdict
from typing import Any

from v2 import V2_SCHEMA_VERSION
from v2.schema import (
    AGENTIC_INDEX_SUITES,
    ARABIC_INDEX_SUITES,
    BOX_SUITES,
    CORE_INDEX_SUITES,
    MULTILINGUAL_INDEX_SUITES,
    OMNIMODAL_INDEX_SUITES,
    VALID_SPLITS,
    VISION_INDEX_SUITES,
    question_options,
)
from v2.vault import load_vault_cases, verify_against_lock


# ---------- probability parsing & validation ----------

def parse_pred_dist(q: dict[str, Any], ans: Any) -> tuple[list[float], bool]:
    """Parse and validate a model answer into (prob_vector, ok).

    Failed/malformed/NaN/out-of-range answers return (uniform, False).
    """
    opts = question_options(q)
    k = len(opts)
    uniform = [1.0 / k] * k
    if not isinstance(ans, dict):
        return uniform, False

    qtype = q["type"]
    if qtype == "noul":
        raw = ans.get("noul")
        if raw is None or isinstance(raw, bool):
            return uniform, False
        try:
            p = float(raw)
        except (TypeError, ValueError):
            return uniform, False
        if not math.isfinite(p) or p < -1e-6 or p > 1.0 + 1e-6:
            return uniform, False
        p = min(1.0, max(0.0, p))
        return [1.0 - p, p], True

    probs = ans.get("probabilities")
    if isinstance(probs, dict):
        vec: list[float] = []
        valid = True
        for o in opts:
            raw = probs.get(o, 0.0)
            if isinstance(raw, bool):
                valid = False
                break
            try:
                v = float(raw)
            except (TypeError, ValueError):
                valid = False
                break
            if not math.isfinite(v) or v < -1e-6:
                valid = False
                break
            vec.append(max(0.0, v))
        if valid and sum(vec) > 0.0:
            s = sum(vec)
            return [v / s for v in vec], True

    # Argmax fallback when API returns choice/score without probabilities
    top = ans.get("choice", ans.get("score"))
    if top is not None and str(top) in opts:
        idx = opts.index(str(top))
        return [1.0 if i == idx else 0.0 for i in range(k)], True

    return uniform, False


def gold_index(q: dict[str, Any], g: dict[str, Any]) -> int:
    if q["type"] == "choice":
        return question_options(q).index(g["label"])
    return int(g["label"])


# ---------- statistical helpers (exact pure Python) ----------

def percentile(xs: list[float], pct: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def ece_bins(confs: list[float], corrects: list[float], bins: int = 10) -> float:
    """Top-label ECE with left-closed first bin [0, 1/B] so conf == 0.0 is never dropped."""
    n = len(confs)
    if n == 0:
        return 0.0
    total = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        if b == 0:
            idx = [i for i, c in enumerate(confs) if lo <= c <= hi]
        else:
            idx = [i for i, c in enumerate(confs) if lo < c <= hi]
        if idx:
            avg_c = sum(confs[i] for i in idx) / len(idx)
            avg_y = sum(corrects[i] for i in idx) / len(idx)
            total += (len(idx) / n) * abs(avg_c - avg_y)
    return total


def binary_auroc(labels: list[float], scores: list[float]) -> float | None:
    """Exact Mann-Whitney U AUROC with average-rank tie handling."""
    n = len(labels)
    n_pos = sum(1 for y in labels if y > 0.5)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(labels) if y > 0.5)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def selective_metrics(corrects: list[float], confs: list[float]) -> dict[str, float]:
    """Tie-invariant selective accuracy at 80%/50% coverage and exact AURC (lower is better).

    Items with identical confidence are replaced by their group mean correctness so
    selective metrics never depend on arbitrary tie-break ordering.
    """
    n = len(corrects)
    if n == 0:
        return {"acc_at_80cov": 0.0, "acc_at_50cov": 0.0, "aurc": 1.0}

    groups: dict[float, list[float]] = defaultdict(list)
    for y, c in zip(corrects, confs):
        groups[c].append(y)

    # Expand in descending confidence order with tie-averaged correctness
    ordered_y: list[float] = []
    for c in sorted(groups.keys(), reverse=True):
        ys = groups[c]
        mean_y = sum(ys) / len(ys)
        ordered_y.extend([mean_y] * len(ys))

    cum = 0.0
    risks_sum = 0.0
    k80 = max(1, math.ceil(0.80 * n))
    k50 = max(1, math.ceil(0.50 * n))
    acc80 = 0.0
    acc50 = 0.0
    for m, y in enumerate(ordered_y, 1):
        cum += y
        acc_m = cum / m
        risks_sum += 1.0 - acc_m
        if m == k80:
            acc80 = acc_m
        if m == k50:
            acc50 = acc_m
    return {"acc_at_80cov": acc80, "acc_at_50cov": acc50, "aurc": risks_sum / n}


def suite_macro_f1(ys: list[int], yhats: list[int], oks: list[bool]) -> float:
    """Macro-F1 strictly within one suite's label space. Failed predictions count as false negatives (never TP)."""
    classes = sorted(set(ys))
    if not classes:
        return 0.0
    f1s: list[float] = []
    for c in classes:
        tp = sum(1 for y, yh, ok in zip(ys, yhats, oks) if ok and y == c and yh == c)
        fp = sum(1 for y, yh, ok in zip(ys, yhats, oks) if ok and y != c and yh == c)
        fn = sum(1 for y, yh, ok in zip(ys, yhats, oks) if y == c and (not ok or yh != c))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def ranked_probability_score(p: list[float], y: int) -> float:
    """Strictly proper ordinal Ranked Probability Score in [0, 1] (lower is better)."""
    k = len(p)
    if k <= 1:
        return 0.0
    cdf_p = 0.0
    total = 0.0
    for j in range(k - 1):
        cdf_p += p[j]
        cdf_y = 1.0 if y <= j else 0.0
        total += (cdf_p - cdf_y) ** 2
    return total / (k - 1)


def js_divergence_bits(p: list[float], q: list[float]) -> float:
    """Symmetric Jensen-Shannon divergence in bits, bounded in [0, 1]."""
    eps = 1e-12
    js = 0.0
    for pi, qi in zip(p, q):
        m = 0.5 * (pi + qi)
        if pi > eps:
            js += 0.5 * pi * math.log2(pi / max(m, eps))
        if qi > eps:
            js += 0.5 * qi * math.log2(qi / max(m, eps))
    return max(0.0, min(1.0, js))


def box_iou(a: dict[str, float], b: dict[str, float]) -> float:
    w = max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"]))
    h = max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
    area_a = max(0.0, a["right"] - a["left"]) * max(0.0, a["bottom"] - a["top"])
    area_b = max(0.0, b["right"] - b["left"]) * max(0.0, b["bottom"] - b["top"])
    union = area_a + area_b - w * h
    return (w * h / union) if union > 0 else 0.0


# ---------- suite & aggregate scoring ----------

def _rnd(x: float | None, digits: int = 4) -> float | None:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return None
    return round(float(x), digits)


def compute_decision_metrics(rows: list[dict[str, Any]], include_macro_f1: bool = True) -> dict[str, Any]:
    """Compute all v2 decision, probabilistic, escalation, ordinal, and soft-gold metrics for a list of rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    ys = [r["y"] for r in rows]
    yhats = [r["yhat"] for r in rows]
    oks = [r["ok"] for r in rows]
    corrects = [1.0 if (r["ok"] and r["y"] == r["yhat"]) else 0.0 for r in rows]
    confs = [r["conf"] for r in rows]

    n_failed = sum(1 for ok in oks if not ok)
    acc = sum(corrects) / n
    completion = (n - n_failed) / n

    nll = sum(-math.log(max(r["p"][r["y"]], 1e-6)) for r in rows) / n
    unif_nll = sum(math.log(len(r["p"])) for r in rows) / n
    nll_skill = 100.0 * (1.0 - nll / unif_nll) if unif_nll > 0 else 0.0

    brier = sum(
        sum((pk - (1.0 if idx == r["y"] else 0.0)) ** 2 for idx, pk in enumerate(r["p"]))
        for r in rows
    ) / n
    unif_brier = sum(1.0 - 1.0 / len(r["p"]) for r in rows) / n
    brier_skill = 100.0 * (1.0 - brier / unif_brier) if unif_brier > 0 else 0.0

    valid_confs = [c for c, ok in zip(confs, oks) if ok]
    valid_corr = [y for y, ok in zip(corrects, oks) if ok]
    ece_valid = ece_bins(valid_confs, valid_corr) if valid_confs else 1.0
    ece_all = ece_bins(confs, corrects)

    p_true_zero = sum(1 for r in rows if r["p"][r["y"]] < 1e-4) / n
    auroc = binary_auroc(corrects, confs)
    sel = selective_metrics(corrects, confs)

    out: dict[str, Any] = {
        "n": n,
        "failed": n_failed,
        "completion_rate": _rnd(completion),
        "acc": _rnd(acc),
        "nll": _rnd(nll),
        "nll_skill": _rnd(nll_skill, 2),
        "brier": _rnd(brier),
        "brier_skill": _rnd(brier_skill, 2),
        "ece": _rnd(ece_valid),
        "ece_all": _rnd(ece_all),
        "p_true_zero": _rnd(p_true_zero),
        "conf_auroc": _rnd(auroc),
        "acc_at_80cov": _rnd(sel["acc_at_80cov"]),
        "acc_at_50cov": _rnd(sel["acc_at_50cov"]),
        "aurc": _rnd(sel["aurc"]),
    }

    if include_macro_f1:
        out["macro_f1"] = _rnd(suite_macro_f1(ys, yhats, oks))

    score_rows = [r for r in rows if r["type"] == "score"]
    if score_rows:
        out["score_mae"] = _rnd(
            sum(abs(sum(i * pk for i, pk in enumerate(r["p"])) - r["y"]) for r in score_rows) / len(score_rows)
        )
        out["rps"] = _rnd(
            sum(ranked_probability_score(r["p"], r["y"]) for r in score_rows) / len(score_rows)
        )

    soft_rows = [r for r in rows if r.get("gd") is not None]
    if soft_rows:
        kl_vals = []
        for r in soft_rows:
            gd = r["gd"]
            p = r["p"]
            kl = sum(
                g * (math.log(max(g, 1e-9)) - math.log(max(pk, 1e-6)))
                for g, pk in zip(gd, p)
                if g > 0
            )
            kl_vals.append(max(0.0, kl))
        out["kl_gold"] = _rnd(sum(kl_vals) / len(kl_vals))
        out["soft_acc"] = _rnd(
            sum((r["gd"][r["yhat"]] if r["ok"] else 0.0) for r in soft_rows) / len(soft_rows)
        )

    return out


def compute_box_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    failed = sum(1 for r in rows if not r["ok"])
    hit50 = [1.0 if r["iou"] >= 0.50 else 0.0 for r in rows]
    hit75 = [1.0 if r["iou"] >= 0.75 else 0.0 for r in rows]
    confs = [r["conf"] for r in rows]
    return {
        "n": n,
        "failed": failed,
        "completion_rate": _rnd((n - failed) / n),
        "acc": _rnd(sum(hit50) / n),
        "iou_50": _rnd(sum(hit50) / n),
        "iou_75": _rnd(sum(hit75) / n),
        "mean_iou": _rnd(sum(r["iou"] for r in rows) / n),
        "ece": _rnd(ece_bins(confs, hit50)),
        "conf_auroc": _rnd(binary_auroc(hit50, confs)),
        "mean_conf": _rnd(sum(confs) / n),
    }


def compute_robustness_order_metrics(
    cases_by_id: dict[str, dict[str, Any]],
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Compute Flip Rate, JS divergence, and order-consistent accuracy on `robustness_order` twins."""
    pairs = []
    for cid, c in cases_by_id.items():
        if c.get("suite") != "robustness_order":
            continue
        base_id = c.get("perm_of")
        if base_id not in cases_by_id:
            continue
        for qid, q in c["questions"].items():
            r_perm = rows_by_key.get((cid, qid))
            r_orig = rows_by_key.get((base_id, qid))
            if r_perm is None or r_orig is None:
                continue
            opts_orig = question_options(cases_by_id[base_id]["questions"][qid])
            opts_perm = question_options(q)
            perm_map = dict(zip(opts_perm, r_perm["p"]))
            p_perm_aligned = [perm_map[o] for o in opts_orig]

            pred_orig = opts_orig[r_orig["yhat"]] if r_orig["ok"] else None
            pred_perm = opts_perm[r_perm["yhat"]] if r_perm["ok"] else None
            flipped = (not r_orig["ok"]) or (not r_perm["ok"]) or (pred_orig != pred_perm)
            both_right = (
                r_orig["ok"] and r_perm["ok"]
                and r_orig["y"] == r_orig["yhat"]
                and r_perm["y"] == r_perm["yhat"]
            )
            jsd = js_divergence_bits(r_orig["p"], p_perm_aligned)
            pairs.append({"flipped": flipped, "both_right": both_right, "jsd": jsd})

    if not pairs:
        return None
    n = len(pairs)
    return {
        "n_pairs": n,
        "flip_rate": _rnd(sum(1 for x in pairs if x["flipped"]) / n),
        "order_jsd": _rnd(sum(x["jsd"] for x in pairs) / n),
        "order_consistent_acc": _rnd(sum(1 for x in pairs if x["both_right"]) / n),
    }


def compute_robustness_contrast_metrics(
    cases_by_id: dict[str, dict[str, Any]],
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Compute Paired Contrast Accuracy (must get ALL questions in BOTH pair_a and pair_b right)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases_by_id.values():
        if c.get("suite") == "robustness_contrast" and c.get("pair_id"):
            groups[c["pair_id"]].append(c)

    pair_hits: list[float] = []
    case_hits: list[float] = []
    for pid, members in sorted(groups.items()):
        if len(members) != 2:
            continue
        member_ok = []
        complete = True
        for c in members:
            q_hits = []
            for qid in c["questions"]:
                r = rows_by_key.get((c["id"], qid))
                if r is None:
                    complete = False
                    break
                q_hits.append(r["ok"] and r["y"] == r["yhat"])
            if not complete:
                break
            all_q_right = all(q_hits)
            member_ok.append(all_q_right)
            case_hits.append(1.0 if all_q_right else 0.0)
        if complete and len(member_ok) == 2:
            pair_hits.append(1.0 if (member_ok[0] and member_ok[1]) else 0.0)

    if not pair_hits:
        return None
    return {
        "n_pairs": len(pair_hits),
        "contrast_acc": _rnd(sum(pair_hits) / len(pair_hits)),
        "individual_case_acc": _rnd(sum(case_hits) / len(case_hits)),
    }


def compute_metamorphic_coherence_metrics(
    cases_by_id: dict[str, dict[str, Any]],
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Compute Negation Symmetry Error |P(X)+P(not X)-1| and Conjunction Law Violations P(A&B) > min(P(A),P(B))."""
    neg_errs: list[float] = []
    neg_flips: list[float] = []
    conj_viols: list[float] = []
    conj_excess: list[float] = []

    for cid, c in sorted(cases_by_id.items()):
        if c.get("suite") != "metamorphic_coherence":
            continue
        ck = c.get("coherence_kind")
        if ck == "negation" and isinstance(c.get("negation_pair"), list) and len(c["negation_pair"]) == 2:
            qp, qn = c["negation_pair"]
            rp, rn = rows_by_key.get((cid, qp)), rows_by_key.get((cid, qn))
            if rp is None or rn is None:
                continue
            if not (rp["ok"] and rn["ok"]):
                neg_errs.append(1.0)
                neg_flips.append(1.0)
            else:
                p_pos, p_neg = rp["p"][1], rn["p"][1]
                neg_errs.append(abs(p_pos + p_neg - 1.0))
                neg_flips.append(0.0 if (rp["yhat"] + rn["yhat"] == 1) else 1.0)
        elif ck == "conjunction" and isinstance(c.get("conjunction_triple"), list) and len(c["conjunction_triple"]) == 3:
            qa, qb, qab = c["conjunction_triple"]
            ra, rb, rab = rows_by_key.get((cid, qa)), rows_by_key.get((cid, qb)), rows_by_key.get((cid, qab))
            if ra is None or rb is None or rab is None:
                continue
            if not (ra["ok"] and rb["ok"] and rab["ok"]):
                conj_viols.append(1.0)
                conj_excess.append(1.0)
            else:
                pa, pb, pab = ra["p"][1], rb["p"][1], rab["p"][1]
                exc = max(0.0, pab - min(pa, pb))
                conj_excess.append(exc)
                conj_viols.append(1.0 if exc > 0.02 else 0.0)

    if not neg_errs and not conj_viols:
        return None
    out: dict[str, Any] = {}
    if neg_errs:
        out["n_negation_pairs"] = len(neg_errs)
        out["negation_symmetry_err"] = _rnd(sum(neg_errs) / len(neg_errs))
        out["negation_contradiction_rate"] = _rnd(sum(neg_flips) / len(neg_flips))
    if conj_viols:
        out["n_conjunction_triples"] = len(conj_viols)
        out["conjunction_violation_rate"] = _rnd(sum(conj_viols) / len(conj_viols))
        out["conjunction_excess"] = _rnd(sum(conj_excess) / len(conj_excess))
    return out


def compute_batch_drift_metrics(
    cases_by_id: dict[str, dict[str, Any]],
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any] | None:
    """Measure argmax flip rate and JS divergence when a target question runs alone vs. packed in a batch."""
    flips: list[float] = []
    jsds: list[float] = []
    both_ok_right: list[float] = []

    for cid, c in sorted(cases_by_id.items()):
        if c.get("suite") != "batch_drift":
            continue
        base_id, tqid = c.get("batch_of"), c.get("target_qid")
        if not base_id or not tqid:
            continue
        r_single = rows_by_key.get((base_id, tqid))
        r_batch = rows_by_key.get((cid, tqid))
        if r_single is None or r_batch is None:
            continue
        flipped = (not r_single["ok"]) or (not r_batch["ok"]) or (r_single["yhat"] != r_batch["yhat"])
        flips.append(1.0 if flipped else 0.0)
        jsds.append(js_divergence_bits(r_single["p"], r_batch["p"]))
        both_ok_right.append(
            1.0 if (r_single["ok"] and r_batch["ok"] and r_single["yhat"] == r_single["y"] and r_batch["yhat"] == r_batch["y"]) else 0.0
        )

    if not flips:
        return None
    return {
        "n_pairs": len(flips),
        "batch_flip_rate": _rnd(sum(flips) / len(flips)),
        "batch_jsd": _rnd(sum(jsds) / len(jsds)),
        "batch_consistent_acc": _rnd(sum(both_ok_right) / len(both_ok_right)),
    }


# ---------- loading predictions & scoring one run ----------

def load_preds_map(preds_path: str) -> dict[str, dict[str, Any]]:
    preds: dict[str, dict[str, Any]] = {}
    with open(preds_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            r = json.loads(s)
            if r["id"] not in preds or "error" in preds[r["id"]]:
                preds[r["id"]] = r
    return preds


def summarize_latency(ms_list: list[float], n_failed: int = 0) -> dict[str, Any] | None:
    if not ms_list:
        return None
    return {
        "p50": _rnd(percentile(ms_list, 50), 1),
        "p95": _rnd(percentile(ms_list, 95), 1),
        "p99": _rnd(percentile(ms_list, 99), 1),
        "n": len(ms_list),
        "failed": n_failed,
    }


def score_run(
    cases: list[dict[str, Any]],
    preds_path: str,
    lat_c1_path: str | None = None,
    manifest: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, dict[str, float]]]]:
    """Score one model run.

    Returns:
      (public_summary, private_case_outcomes)
      where `private_case_outcomes[suite][case_id] = {"acc": float, "nll": float, "unif_nll": float}`
      is kept strictly in memory for paired bootstrap significance (never written to public JSON).
    """
    cases_by_id = {c["id"]: c for c in cases}
    preds = load_preds_map(preds_path)

    rows: list[dict[str, Any]] = []
    box_rows: list[dict[str, Any]] = []
    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}

    for cid, c in cases_by_id.items():
        if cid not in preds:
            continue
        pr = preds[cid]
        for qid, q in c["questions"].items():
            ans = (pr.get("answers") or {}).get(qid)
            g = c["gold"][qid]
            if q["type"] == "box":
                b = ans.get("box") if isinstance(ans, dict) else None
                ok = (
                    isinstance(b, dict)
                    and all(isinstance(b.get(k), (int, float)) and math.isfinite(b[k]) for k in ("top", "bottom", "left", "right"))
                )
                iou_val = box_iou(b, g["box"]) if ok else 0.0
                conf_raw = ans.get("confidence", 0.0) if (ok and isinstance(ans, dict)) else 0.0
                conf_val = float(conf_raw) if isinstance(conf_raw, (int, float)) and math.isfinite(conf_raw) else 0.0
                conf_val = min(1.0, max(0.0, conf_val))
                box_rows.append({"suite": c["suite"], "case_id": cid, "ok": ok, "iou": iou_val, "conf": conf_val})
                continue

            p, ok = parse_pred_dist(q, ans)
            y = gold_index(q, g)
            yhat = max(range(len(p)), key=p.__getitem__)
            gd = None
            if g.get("dist") is not None:
                s_gd = sum(g["dist"])
                if s_gd > 0:
                    gd = [v / s_gd for v in g["dist"]]
            row = {
                "case_id": cid,
                "suite": c["suite"],
                "length_bucket": c.get("length_bucket"),
                "dialect": c.get("dialect"),
                "lang": c.get("lang"),
                "type": q["type"],
                "qid": qid,
                "ok": ok,
                "p": p,
                "y": y,
                "yhat": yhat,
                "conf": max(p) if ok else 0.0,
                "gd": gd,
            }
            rows.append(row)
            rows_by_key[(cid, qid)] = row

    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_len_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dialect: dict[str, list[dict[str, Any]]] = defaultdict(list)
    case_outcomes: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    by_suite_case: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        by_suite[r["suite"]].append(r)
        by_type[r["type"]].append(r)
        by_suite_case[(r["suite"], r["case_id"])].append(r)
        if r["length_bucket"]:
            by_len_bucket[r["length_bucket"]].append(r)
        if r["dialect"]:
            by_dialect[r["dialect"]].append(r)

    for (suite, cid), crs in by_suite_case.items():
        n_q = len(crs)
        case_outcomes[suite][cid] = {
            "acc": sum(1.0 if (r["ok"] and r["y"] == r["yhat"]) else 0.0 for r in crs) / n_q,
            "nll": sum(-math.log(max(r["p"][r["y"]], 1e-6)) for r in crs) / n_q,
            "unif_nll": sum(math.log(len(r["p"])) for r in crs) / n_q,
        }

    res: dict[str, Any] = {}
    for s, rs in sorted(by_suite.items()):
        res[f"suite:{s}"] = compute_decision_metrics(rs, include_macro_f1=True)

    # Box suites
    box_by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for br in box_rows:
        box_by_suite[br["suite"]].append(br)
    for s, brs in sorted(box_by_suite.items()):
        res[f"suite:{s}"] = compute_box_metrics(brs)
    if box_rows:
        res["type:box"] = compute_box_metrics(box_rows)

    # Robustness, metamorphic & batch-drift probe metrics
    ord_m = compute_robustness_order_metrics(cases_by_id, rows_by_key)
    if ord_m:
        res.setdefault("suite:robustness_order", {}).update(ord_m)
    con_m = compute_robustness_contrast_metrics(cases_by_id, rows_by_key)
    if con_m:
        res.setdefault("suite:robustness_contrast", {}).update(con_m)
    meta_m = compute_metamorphic_coherence_metrics(cases_by_id, rows_by_key)
    if meta_m:
        res.setdefault("suite:metamorphic_coherence", {}).update(meta_m)
    batch_m = compute_batch_drift_metrics(cases_by_id, rows_by_key)
    if batch_m:
        res.setdefault("suite:batch_drift", {}).update(batch_m)

    # Question-type and diagnostic slices (no cross-suite macro_f1!)
    for t, rs in sorted(by_type.items()):
        res[f"type:{t}"] = compute_decision_metrics(rs, include_macro_f1=False)
    for b, rs in sorted(by_len_bucket.items()):
        res[f"length_bucket:{b}"] = compute_decision_metrics(rs, include_macro_f1=False)
    for d, rs in sorted(by_dialect.items()):
        res[f"dialect:{d}"] = compute_decision_metrics(rs, include_macro_f1=False)

    # Overall aggregate (`macro_f1` = mean of per-suite macro_f1s)
    if rows:
        all_m = compute_decision_metrics(rows, include_macro_f1=False)
        suite_f1s = [res[f"suite:{s}"]["macro_f1"] for s in sorted(by_suite) if res[f"suite:{s}"].get("macro_f1") is not None]
        all_m["macro_f1"] = _rnd(sum(suite_f1s) / len(suite_f1s)) if suite_f1s else None
        res["all"] = all_m
    else:
        res["all"] = None

    # Composite v2 Indexes
    def _mean_suite(suite_names: tuple[str, ...], key: str, scale: float = 100.0) -> float | None:
        vals = [res.get(f"suite:{s}", {}).get(key) for s in suite_names]
        if not vals or any(v is None for v in vals):
            return None
        return _rnd(scale * sum(vals) / len(vals), 2)

    rob_parts = [
        (ord_m["order_consistent_acc"] if ord_m else None),
        (con_m["contrast_acc"] if con_m else None),
    ]
    res["indexes"] = {
        "core_acc": _mean_suite(CORE_INDEX_SUITES, "acc", 100.0),
        "core_prob_skill": _mean_suite(CORE_INDEX_SUITES, "nll_skill", 1.0),
        "core_acc_at_80cov": _mean_suite(CORE_INDEX_SUITES, "acc_at_80cov", 100.0),
        "core_aurc": _mean_suite(CORE_INDEX_SUITES, "aurc", 1.0),
        "agentic_acc": _mean_suite(AGENTIC_INDEX_SUITES, "acc", 100.0),
        "agentic_prob_skill": _mean_suite(AGENTIC_INDEX_SUITES, "nll_skill", 1.0),
        "robustness": _rnd(100.0 * sum(rob_parts) / 2.0, 2) if all(v is not None for v in rob_parts) else None,
        "arabic_acc": _mean_suite(ARABIC_INDEX_SUITES, "acc", 100.0),
        "multilingual_acc": _mean_suite(MULTILINGUAL_INDEX_SUITES, "acc", 100.0),
        "vision_acc": _mean_suite(VISION_INDEX_SUITES, "acc", 100.0),
        "box_iou_50": _mean_suite(BOX_SUITES, "iou_50", 100.0),
        "omnimodal_acc": _mean_suite(OMNIMODAL_INDEX_SUITES, "acc", 100.0),
    }

    # Cost & tokens
    usages = [r["usage"] for r in preds.values() if isinstance(r.get("usage"), dict)]
    priced_vals = [float(u["cost"]) for u in usages if u.get("cost") is not None]
    if usages:
        n_calls = len(usages)
        total_usd = sum(priced_vals) if priced_vals else None
        res["cost"] = {
            "usd": _rnd(total_usd, 4),
            "usd_per_1k_calls": _rnd(1000.0 * total_usd / n_calls, 4) if total_usd is not None else None,
            "input_tokens": sum(int(u.get("input_tokens") or 0) for u in usages),
            "output_tokens": sum(int(u.get("output_tokens") or 0) for u in usages),
            "calls": n_calls,
        }
    else:
        res["cost"] = None

    # Separate c=1 sequential and c=8 concurrent latency
    lat_c8 = [float(r["ms"]) for r in preds.values() if r.get("ms") is not None and "error" not in r]
    res["latency_c8_ms"] = summarize_latency(lat_c8)
    res["latency_c1_ms"] = None
    if lat_c1_path and os.path.exists(lat_c1_path):
        c1_ok, c1_fail = [], 0
        for line in open(lat_c1_path, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                c1_fail += 1
            elif r.get("ms") is not None:
                c1_ok.append(float(r["ms"]))
        res["latency_c1_ms"] = summarize_latency(c1_ok, n_failed=c1_fail)

    if manifest:
        res["audit"] = {
            "vault_sha256": manifest.get("vault_sha256"),
            "split": manifest.get("split"),
            "run_date": manifest.get("run_date"),
            "model": manifest.get("model"),
            "revision": manifest.get("revision"),
            "provider": manifest.get("provider"),
            "adapter": manifest.get("adapter"),
            "zdr_mode": manifest.get("zdr_mode"),
            "zdr_detail": manifest.get("zdr_detail"),
            "latency_env": manifest.get("latency_env"),
        }

    return res, case_outcomes


# ---------- paired bootstrap & McNemar significance ----------

def mcnemar_p_value(n10: int, n01: int) -> float:
    """Two-sided exact binomial McNemar p-value (for n10+n01 <= 40) or continuity-corrected chi2."""
    n = n10 + n01
    if n == 0:
        return 1.0
    if n <= 40:
        k = min(n10, n01)
        # P(X <= k) for Binomial(n, 0.5), doubled for two-sided
        prob = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
        return min(1.0, 2.0 * prob)
    chi2 = ((abs(n10 - n01) - 1.0) ** 2) / n
    # Survival function of chi2(df=1) = erfc(sqrt(chi2 / 2))
    return math.erfc(math.sqrt(chi2 / 2.0))


def compute_paired_significance(
    model_outcomes: dict[str, dict[str, dict[str, dict[str, float]]]],
    suites: tuple[str, ...] = CORE_INDEX_SUITES,
    n_boot: int = 2000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Compute stratified cluster-paired bootstrap CIs, pairwise p-values, and Arena-style Rank Ranges.

    Operates strictly on in-memory case outcomes and emits ONLY aggregate statistics (zero raw case leakage).
    """
    eligible = [
        m for m, s_map in sorted(model_outcomes.items())
        if all(s in s_map and len(s_map[s]) > 0 for s in suites)
    ]
    if not eligible:
        return {"schema_version": V2_SCHEMA_VERSION, "suites": list(suites), "n_bootstrap": n_boot, "models": {}, "pairs": {}}

    # Shared case IDs per suite across eligible models
    shared_ids: dict[str, list[str]] = {}
    for s in suites:
        common = set.intersection(*(set(model_outcomes[m][s].keys()) for m in eligible))
        shared_ids[s] = sorted(common)

    # Pre-extract aligned arrays for speed
    acc_arr: dict[str, dict[str, list[float]]] = {
        m: {s: [model_outcomes[m][s][cid]["acc"] for cid in shared_ids[s]] for s in suites}
        for m in eligible
    }
    nll_arr: dict[str, dict[str, list[float]]] = {
        m: {s: [model_outcomes[m][s][cid]["nll"] for cid in shared_ids[s]] for s in suites}
        for m in eligible
    }
    unif_arr: dict[str, list[float]] = {
        s: [model_outcomes[eligible[0]][s][cid]["unif_nll"] for cid in shared_ids[s]]
        for s in suites
    }

    rng = random.Random(seed)
    boot_acc: dict[str, list[float]] = {m: [] for m in eligible}
    boot_skill: dict[str, list[float]] = {m: [] for m in eligible}

    for _ in range(n_boot):
        # One shared stratified case resample applied identically to every model (paired!)
        indices_by_s = {
            s: [rng.randrange(len(shared_ids[s])) for _ in range(len(shared_ids[s]))]
            for s in suites
        }
        unif_means = {
            s: sum(unif_arr[s][i] for i in idxs) / len(idxs)
            for s, idxs in indices_by_s.items()
        }
        for m in eligible:
            s_accs = []
            s_skills = []
            for s, idxs in indices_by_s.items():
                k_n = len(idxs)
                a_m = sum(acc_arr[m][s][i] for i in idxs) / k_n
                nll_m = sum(nll_arr[m][s][i] for i in idxs) / k_n
                s_accs.append(100.0 * a_m)
                s_skills.append(100.0 * (1.0 - nll_m / unif_means[s]) if unif_means[s] > 0 else 0.0)
            boot_acc[m].append(sum(s_accs) / len(s_accs))
            boot_skill[m].append(sum(s_skills) / len(s_skills))

    # Pairwise comparisons
    beats: dict[str, set[str]] = {m: set() for m in eligible}
    beaten_by: dict[str, set[str]] = {m: set() for m in eligible}
    pairs_out: dict[str, dict[str, Any]] = {}

    for i, a in enumerate(eligible):
        for b in eligible[i + 1:]:
            diffs = [xa - xb for xa, xb in zip(boot_acc[a], boot_acc[b])]
            lo = percentile(diffs, 2.5)
            hi = percentile(diffs, 97.5)
            mean_d = sum(diffs) / len(diffs)
            p_ge = sum(1 for d in diffs if d >= 0.0) / len(diffs)
            p_le = sum(1 for d in diffs if d <= 0.0) / len(diffs)
            p_two = min(1.0, 2.0 * min(p_ge, p_le))

            skill_diffs = [xa - xb for xa, xb in zip(boot_skill[a], boot_skill[b])]
            s_lo = percentile(skill_diffs, 2.5)
            s_hi = percentile(skill_diffs, 97.5)

            # Per-suite binary McNemar counts on exact-match cases
            suite_mcnemar = {}
            for s in suites:
                n10 = sum(1 for va, vb in zip(acc_arr[a][s], acc_arr[b][s]) if va > vb)
                n01 = sum(1 for va, vb in zip(acc_arr[a][s], acc_arr[b][s]) if vb > va)
                suite_mcnemar[s] = {"a_wins": n10, "b_wins": n01, "p_value": _rnd(mcnemar_p_value(n10, n01), 4)}

            if lo > 0.0:
                beats[a].add(b)
                beaten_by[b].add(a)
                winner = a
            elif hi < 0.0:
                beats[b].add(a)
                beaten_by[a].add(b)
                winner = b
            else:
                winner = "tie"

            pairs_out[f"{a}__vs__{b}"] = {
                "a": a,
                "b": b,
                "acc_diff": _rnd(mean_d, 2),
                "acc_diff_ci95": [_rnd(lo, 2), _rnd(hi, 2)],
                "p_value": _rnd(p_two, 4),
                "significant_winner": winner,
                "prob_skill_diff_ci95": [_rnd(s_lo, 2), _rnd(s_hi, 2)],
                "suite_mcnemar": suite_mcnemar,
            }

    models_out: dict[str, Any] = {}
    n_models = len(eligible)
    for m in eligible:
        pt_acc = sum(100.0 * sum(acc_arr[m][s]) / len(acc_arr[m][s]) for s in suites) / len(suites)
        pt_skill = sum(
            100.0 * (1.0 - (sum(nll_arr[m][s]) / len(nll_arr[m][s])) / (sum(unif_arr[s]) / len(unif_arr[s])))
            for s in suites
        ) / len(suites)
        models_out[m] = {
            "core_acc": _rnd(pt_acc, 2),
            "core_acc_ci95": [_rnd(percentile(boot_acc[m], 2.5), 2), _rnd(percentile(boot_acc[m], 97.5), 2)],
            "core_prob_skill": _rnd(pt_skill, 2),
            "core_prob_skill_ci95": [_rnd(percentile(boot_skill[m], 2.5), 2), _rnd(percentile(boot_skill[m], 97.5), 2)],
            "rank_min": 1 + len(beaten_by[m]),
            "rank_max": n_models - len(beats[m]),
        }

    return {
        "schema_version": V2_SCHEMA_VERSION,
        "suites": list(suites),
        "n_bootstrap": n_boot,
        "models": models_out,
        "pairs": pairs_out,
    }


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="System One Bench v2 Scorer & Paired Significance Engine")
    ap.add_argument("--vault", required=True, help="Vault root directory (or v2/dev_samples)")
    ap.add_argument("--split", required=True, choices=VALID_SPLITS)
    ap.add_argument("--lock", default="v2/data.lock.json")
    ap.add_argument("--runs", nargs="+", required=True, help="Run directories (each containing preds.jsonl) or preds_*.jsonl files")
    ap.add_argument("--out", default="v2/results_v2.json")
    ap.add_argument("--sig-out", default="v2/significance.json")
    ap.add_argument("--merge", action="store_true", help="Keep existing runs in --out and update/add passed runs")
    ap.add_argument("--bootstrap", type=int, default=2000, help="Paired bootstrap resamples (use 10000 for release)")
    ap.add_argument("--unverified", action="store_true", help="Skip lock check (dev split ONLY)")
    a = ap.parse_args()

    cases = load_vault_cases(a.vault, split=a.split)
    if not cases:
        sys.exit(f"error: no cases found for split='{a.split}' in {a.vault}")
    if not a.unverified:
        problems = verify_against_lock(cases, a.vault, a.lock, split=a.split)
        if problems:
            sys.exit("VAULT LOCK MISMATCH:\n  - " + "\n  - ".join(problems))
    elif a.split != "dev":
        sys.exit("error: --unverified is only permitted on split='dev'")

    results = json.load(open(a.out, encoding="utf-8")) if (a.merge and os.path.exists(a.out)) else {}
    all_outcomes: dict[str, dict[str, dict[str, dict[str, float]]]] = {}

    for run_path in a.runs:
        if os.path.isdir(run_path):
            name = os.path.basename(os.path.normpath(run_path))
            preds_path = os.path.join(run_path, "preds.jsonl")
            lat_c1_path = os.path.join(run_path, "latency_c1.jsonl")
            manifest_path = os.path.join(run_path, "manifest.json")
            manifest = json.load(open(manifest_path, encoding="utf-8")) if os.path.exists(manifest_path) else None
        else:
            name = os.path.basename(run_path).removeprefix("preds_").removesuffix(".jsonl")
            preds_path = run_path
            lat_c1_path = None
            manifest = None

        summary, outcomes = score_run(cases, preds_path, lat_c1_path=lat_c1_path, manifest=manifest)
        results[name] = summary
        all_outcomes[name] = outcomes

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")

    present_core = tuple(s for s in CORE_INDEX_SUITES if any(s in om for om in all_outcomes.values()))
    if len(all_outcomes) >= 2 and present_core:
        sig = compute_paired_significance(all_outcomes, suites=present_core, n_boot=a.bootstrap)
        os.makedirs(os.path.dirname(os.path.abspath(a.sig_out)), exist_ok=True)
        with open(a.sig_out, "w", encoding="utf-8") as f:
            json.dump(sig, f, indent=2)
            f.write("\n")
        print(f"wrote paired significance ({len(sig['models'])} models, {len(sig['pairs'])} pairs) -> {a.sig_out}")

    print(f"scored {len(a.runs)} run(s) -> {a.out}")


if __name__ == "__main__":
    main()
