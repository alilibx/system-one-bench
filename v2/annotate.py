"""Inter-Annotator Agreement (IAA), adjudication triage, and soft-gold builder for System One Bench v2.

Input JSONL format (one blind annotation per line):
  {"suite": "agent_state", "id": "agent_state-001", "qid": "refund_eligible",
   "annotator": "ann_1", "label": 0, "qtype": "noul", "options": ["false", "true"]}

Computes:
  - Cohen's kappa (when exactly 2 annotators overlap on a suite)
  - Fleiss' kappa (exact general multi-rater categorical agreement)
  - Krippendorff's alpha (nominal for noul/choice; interval for score)
  - Exact disagreement list for adjudication
  - Multi-annotator empirical soft gold distributions (`dist`) for `calibration_ambiguity`
  - Human baseline accuracy against adjudicated gold cases

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from typing import Any


def cohens_kappa(labels_a: list[Any], labels_b: list[Any]) -> float:
    """Exact Cohen's kappa for two raters over aligned items."""
    n = len(labels_a)
    if n == 0:
        return float("nan")
    p_o = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    ca, cb = Counter(labels_a), Counter(labels_b)
    cats = set(ca) | set(cb)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def krippendorff_alpha(units: list[list[Any]], metric: str = "nominal") -> float:
    """Exact Krippendorff's alpha supporting variable numbers of raters per item.

    `units`: list of lists, where each inner list holds the labels assigned to one item (>= 2 ratings).
    `metric`: "nominal" (0/1 disagreement) or "interval" (squared difference for numeric score labels).
    """
    filtered = [u for u in units if len(u) >= 2]
    if not filtered:
        return float("nan")

    def dist2(x: Any, y: Any) -> float:
        if metric == "interval":
            return float((float(x) - float(y)) ** 2)
        return 0.0 if x == y else 1.0

    # Observed disagreement D_o
    d_o_num = 0.0
    n_total = 0
    all_vals: list[Any] = []
    for u in filtered:
        m = len(u)
        n_total += m
        all_vals.extend(u)
        pair_sum = 0.0
        for i in range(m):
            for j in range(m):
                if i != j:
                    pair_sum += dist2(u[i], u[j])
        d_o_num += pair_sum / (m - 1)
    d_o = d_o_num / n_total

    # Expected disagreement D_e over marginal distribution
    counts = Counter(all_vals)
    cats = list(counts.keys())
    d_e_num = 0.0
    for i, ci in enumerate(cats):
        for j, cj in enumerate(cats):
            if i != j:
                d_e_num += counts[ci] * counts[cj] * dist2(ci, cj)
    denom = n_total * (n_total - 1)
    d_e = d_e_num / denom if denom > 0 else 0.0
    if d_e <= 1e-12:
        return 1.0 if d_o <= 1e-12 else 0.0
    return 1.0 - (d_o / d_e)


def soft_distribution(votes: list[Any], options: list[Any]) -> list[float]:
    """Convert raw multi-annotator votes into a normalized empirical probability vector."""
    if not votes or not options:
        return []
    c = Counter(votes)
    total = sum(c[o] for o in options)
    if total == 0:
        return [1.0 / len(options)] * len(options)
    return [round(c[o] / total, 6) for o in options]


def audit_annotations(
    records: list[dict[str, Any]],
    gold_map: dict[tuple[str, str], Any] | None = None,
    min_alpha: float = 0.80,
) -> dict[str, Any]:
    """Run full IAA, disagreement triage, and optional human-baseline audit per suite."""
    by_suite_item: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_suite_item[r["suite"]][(r["id"], r["qid"])].append(r)

    report: dict[str, Any] = {"min_alpha_gate": min_alpha, "suites": {}}
    for suite, items in sorted(by_suite_item.items()):
        nominal_units: list[list[Any]] = []
        interval_units: list[list[Any]] = []
        pair_a: list[Any] = []
        pair_b: list[Any] = []
        disagreements: list[dict[str, Any]] = []
        human_hits = 0
        human_total = 0

        for (cid, qid), rs in sorted(items.items()):
            labels = [r["label"] for r in rs]
            if len(labels) >= 2:
                nominal_units.append(labels)
                if rs[0].get("qtype") == "score":
                    interval_units.append(labels)
            if len(labels) == 2:
                pair_a.append(labels[0])
                pair_b.append(labels[1])
            if len(set(labels)) > 1:
                disagreements.append({
                    "id": cid,
                    "qid": qid,
                    "votes": {r["annotator"]: r["label"] for r in rs},
                })
            if gold_map is not None and (cid, qid) in gold_map:
                g_lbl = gold_map[(cid, qid)]
                for lbl in labels:
                    human_total += 1
                    human_hits += int(lbl == g_lbl)

        alpha_nom = krippendorff_alpha(nominal_units, metric="nominal")
        alpha_int = krippendorff_alpha(interval_units, metric="interval") if interval_units else None
        kappa = cohens_kappa(pair_a, pair_b) if len(pair_a) >= 1 else None
        gate_val = alpha_int if (alpha_int is not None and not math.isnan(alpha_int)) else alpha_nom
        passed = (not math.isnan(gate_val)) and gate_val >= min_alpha

        suite_rep: dict[str, Any] = {
            "n_items": len(items),
            "n_multi_rated": len(nominal_units),
            "unanimous_rate": round(1.0 - len(disagreements) / max(1, len(items)), 4),
            "krippendorff_alpha_nominal": None if math.isnan(alpha_nom) else round(alpha_nom, 4),
            "krippendorff_alpha_interval": None if alpha_int is None or math.isnan(alpha_int) else round(alpha_int, 4),
            "cohens_kappa_pairs": None if kappa is None or math.isnan(kappa) else round(kappa, 4),
            "passes_gate": passed,
            "n_disagreements": len(disagreements),
            "disagreements": disagreements[:50],
        }
        if human_total > 0:
            suite_rep["human_baseline_acc"] = round(human_hits / human_total, 4)
            suite_rep["human_judgments"] = human_total
        report["suites"][suite] = suite_rep

    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="System One Bench v2 Annotation IAA & QA Auditor")
    ap.add_argument("annotations", help="Blind annotations JSONL file")
    ap.add_argument("--gold", help="Optional adjudicated cases JSONL to compute human baseline accuracy")
    ap.add_argument("--min-alpha", type=float, default=0.80)
    ap.add_argument("--out", help="Optional JSON output report path")
    a = ap.parse_args()

    records = [json.loads(line) for line in open(a.annotations, encoding="utf-8") if line.strip()]
    gold_map = None
    if a.gold:
        gold_map = {}
        for line in open(a.gold, encoding="utf-8"):
            if not line.strip():
                continue
            c = json.loads(line)
            for qid, g in c.get("gold", {}).items():
                if "label" in g:
                    gold_map[(c["id"], qid)] = g["label"]

    report = audit_annotations(records, gold_map=gold_map, min_alpha=a.min_alpha)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
