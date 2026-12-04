"""Canonical schema, suite registry, and structural validator for System One Bench v2.

Zero external dependencies (optional Pillow check for image dimensions if installed).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from typing import Any, Iterator

VALID_SPLITS = ("dev", "eval", "canary")
VALID_QTYPES = ("noul", "choice", "score", "box")

# Image limits compatible with all major System One vision endpoints
IMG_MIN_SIDE = 280
IMG_MAX_SIDE = 1568
IMG_MIN_PIXELS = 78_400
IMG_MAX_BYTES = 300_000

SUITES_V2: dict[str, dict[str, Any]] = {
    # Track A: Core Text Decisions (English)
    "agent_state": {
        "label": "Agent State",
        "track": "core",
        "lang": "English",
        "target_eval_n": 400,
        "qtypes": ("noul", "choice", "score"),
        "description": "Multi-question structured JSON operational states requiring cross-field policy synthesis.",
    },
    "guardrails_adv": {
        "label": "Guardrails & Injection",
        "track": "core",
        "lang": "English",
        "target_eval_n": 400,
        "qtypes": ("noul", "choice"),
        "description": "Policy compliance, benign-trigger false positives, and embedded prompt-injection resistance.",
    },
    "multiturn_state": {
        "label": "Multi-Turn State",
        "track": "core",
        "lang": "English",
        "target_eval_n": 400,
        "qtypes": ("noul", "choice", "score"),
        "description": "5–20 turn conversations with state revisions, retractions, and tool outcomes.",
    },
    "long_context": {
        "label": "Long Context",
        "track": "core",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice"),
        "description": "2k–16k token documents and threads with buried clauses or overriding addenda.",
    },
    "tool_routing": {
        "label": "Tool & Intent Routing",
        "track": "core",
        "lang": "English",
        "target_eval_n": 400,
        "qtypes": ("choice",),
        "description": "High-cardinality (40–65) overlapping tool/intent routing with explicit abstention options.",
    },
    "calibration_ambiguity": {
        "label": "Calibration & Ambiguity",
        "track": "core",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice", "score"),
        "description": "Crisp, borderline (multi-annotator soft gold), and underspecified cases testing true uncertainty.",
    },
    # Track A2: Agentic Control Plane & Engineering Decisions (English)
    "mcp_action_gate": {
        "label": "MCP & Tool-Call Gate",
        "track": "agentic",
        "lang": "English",
        "target_eval_n": 400,
        "qtypes": ("noul", "choice"),
        "description": "Pre-execution safety gating for MCP tools, shell/DB mutations, and indirect tool-output poisoning.",
    },
    "agent_trace_eval": {
        "label": "Agent Trace Judge",
        "track": "agentic",
        "lang": "English",
        "target_eval_n": 350,
        "qtypes": ("noul", "choice", "score"),
        "description": "Online multi-step trace evaluation: goal completion, tool-output hallucination, retry loops, and root-cause triage.",
    },
    "model_cascade_routing": {
        "label": "Model Cascade & PII Router",
        "track": "agentic",
        "lang": "English",
        "target_eval_n": 350,
        "qtypes": ("noul", "choice"),
        "description": "System 1 to System 2 compute-tier routing, retrieval gating, and local-only PII/privacy enforcement.",
    },
    "code_pr_gate": {
        "label": "PR Diff & Security Gate",
        "track": "agentic",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul", "score"),
        "description": "Privately authored git diffs testing security bug detection, silent scope creep, breaking APIs, and risk tiering.",
    },
    # Track B: Robustness, Metamorphic & Batch Coherence Probes
    "robustness_order": {
        "label": "Option-Order Invariance",
        "track": "robustness",
        "lang": "Multilingual",
        "target_eval_n": 300,
        "qtypes": ("choice",),
        "description": "Deterministically permuted twins of choice cases measuring Flip Rate and JS divergence.",
    },
    "robustness_contrast": {
        "label": "Counterfactual Pairs",
        "track": "robustness",
        "lang": "English",
        "target_eval_n": 500,
        "qtypes": ("noul", "choice", "score"),
        "description": "250 minimal-edit pairs where one crucial state change flips the gold label (paired accuracy).",
    },
    "metamorphic_coherence": {
        "label": "Metamorphic Probability Laws",
        "track": "robustness",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul",),
        "description": "Tests exact probability axioms: negation symmetry |P(X)+P(not X)-1| and conjunction bound P(A&B) <= min(P(A),P(B)).",
    },
    "batch_drift": {
        "label": "Batch-Question Drift",
        "track": "robustness",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice", "score"),
        "description": "Measures probability drift and flip rate when a question is evaluated alone vs. packed inside a 20+ question batch.",
    },
    # Track C: Multilingual & Flagship Arabic
    "ar_dialects": {
        "label": "Arabic Dialects & Code-Switch",
        "track": "multilingual",
        "lang": "Arabic",
        "target_eval_n": 400,
        "qtypes": ("noul", "choice", "score"),
        "description": "Native Gulf, Levantine, Egyptian, Maghrebi, MSA, and EN-AR Arabizi code-switched decisions.",
    },
    "ar_agent_policy": {
        "label": "Arabic Agent & RAG",
        "track": "multilingual",
        "lang": "Arabic",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice"),
        "description": "Arabic structured JSON state decisions and RAG faithfulness/attribution checks.",
    },
    "multilingual_core": {
        "label": "Multilingual Core",
        "track": "multilingual",
        "lang": "Multilingual",
        "target_eval_n": 500,
        "qtypes": ("noul", "choice", "score"),
        "description": "Balanced French, Spanish, German, Chinese, and Japanese parallel + native decision cases.",
    },
    # Track D: Private Vision & Spatial Grounding
    "vis_ui_state": {
        "label": "UI State Verification",
        "track": "vision",
        "lang": "English",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice", "score"),
        "description": "Private web/mobile UI screenshots testing error states, active controls, and layout regressions.",
    },
    "vis_docs_tables": {
        "label": "Documents, Charts & Pixel Tax",
        "track": "vision",
        "lang": "Multilingual",
        "target_eval_n": 300,
        "qtypes": ("noul", "choice", "score"),
        "description": "Messy private receipts, charts, tables, and paired EN/AR rendered-text pixel-tax cases.",
    },
    "vis_multi_diff": {
        "label": "Multi-Image Comparison",
        "track": "vision",
        "lang": "English",
        "target_eval_n": 250,
        "qtypes": ("noul", "choice"),
        "description": "Two-image before/after UI diffs, chart comparisons, and visual compliance checks.",
    },
    "vis_ui_box": {
        "label": "UI & Document Grounding",
        "track": "vision_box",
        "lang": "English",
        "target_eval_n": 250,
        "qtypes": ("box",),
        "description": "Private bounding-box grounding of UI controls, error banners, and document fields.",
    },
    # Track E: Optional Omnimodal (Audio, Multi-Page PDF, Short Video)
    "omni_audio_triage": {
        "label": "Audio Call Triage",
        "track": "omnimodal",
        "lang": "Multilingual",
        "target_eval_n": 200,
        "qtypes": ("noul", "choice", "score"),
        "description": "Private EN & AR support call audio clips judged directly for frustration, escalation, and queue routing.",
    },
    "omni_pdf_audit": {
        "label": "Multi-Page PDF Audit",
        "track": "omnimodal",
        "lang": "English",
        "target_eval_n": 150,
        "qtypes": ("noul", "choice", "score"),
        "description": "Native 3–10 page private PDFs testing cross-page invoice, contract, and clinical consistency without pre-OCR.",
    },
    "omni_video_check": {
        "label": "Short Video Flow Check",
        "track": "omnimodal",
        "lang": "English",
        "target_eval_n": 150,
        "qtypes": ("noul", "choice"),
        "description": "5–15s private UI screen recordings and compliance clips testing temporal error detection.",
    },
}

CORE_INDEX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "core")
AGENTIC_INDEX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "agentic")
ROBUSTNESS_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "robustness")
ARABIC_INDEX_SUITES = ("ar_dialects", "ar_agent_policy")
MULTILINGUAL_INDEX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "multilingual")
VISION_INDEX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "vision")
BOX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "vision_box")
OMNIMODAL_INDEX_SUITES = tuple(k for k, v in SUITES_V2.items() if v["track"] == "omnimodal")

MEDIA_KEYS = ("image", "audio", "pdf", "video")
MEDIA_MAX_BYTES = {"image": IMG_MAX_BYTES, "audio": 5_000_000, "pdf": 10_000_000, "video": 15_000_000}


def question_options(q: dict[str, Any]) -> list[str]:
    """Canonical ordered list of option keys for a non-box question."""
    qtype = q["type"]
    if qtype == "noul":
        return ["false", "true"]
    if qtype == "score":
        return [str(i) for i in range(len(q["criteria"]))]
    if qtype == "choice":
        c = q["criteria"]
        return list(c.keys()) if isinstance(c, dict) else list(c)
    return []


def iter_media_refs(obj: Any) -> Iterator[tuple[str, str]]:
    """Yield every (kind, path) media reference (image/audio/pdf/video) inside a state or question object."""
    if isinstance(obj, dict) and len(obj) == 1:
        k, v = next(iter(obj.items()))
        if k in MEDIA_KEYS and isinstance(v, str):
            yield (k, v)
            return
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from iter_media_refs(obj[k])
    elif isinstance(obj, list):
        for item in obj:
            yield from iter_media_refs(item)


def iter_image_paths(obj: Any) -> Iterator[str]:
    """Yield every {"image": path} reference inside a state or question object, in traversal order."""
    for kind, path in iter_media_refs(obj):
        if kind == "image":
            yield path


def canonical_payload_hash(case: dict[str, Any]) -> str:
    """Hash only the model-visible payload (state + questions) to detect cross-split leakage."""
    payload = {"state": case.get("state"), "questions": case.get("questions")}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_case(case: dict[str, Any], vault_root: str | None = None, check_images: bool = True) -> list[str]:
    """Return a list of schema/integrity error messages for a single v2 case."""
    errs: list[str] = []
    cid = case.get("id", "<missing-id>")

    if not isinstance(case.get("id"), str) or not case["id"].strip():
        errs.append(f"{cid}: missing or empty string 'id'")

    suite = case.get("suite")
    if suite not in SUITES_V2:
        errs.append(f"{cid}: unknown suite '{suite}'")

    split = case.get("split")
    if split not in VALID_SPLITS:
        errs.append(f"{cid}: invalid split '{split}' (expected one of {VALID_SPLITS})")

    if "state" not in case or case["state"] is None:
        errs.append(f"{cid}: missing 'state'")

    questions = case.get("questions")
    gold = case.get("gold")
    if not isinstance(questions, dict) or not questions:
        errs.append(f"{cid}: 'questions' must be a non-empty dict")
        return errs
    if not isinstance(gold, dict):
        errs.append(f"{cid}: 'gold' must be a dict")
        return errs

    if set(questions) != set(gold):
        errs.append(f"{cid}: question keys {sorted(questions)} != gold keys {sorted(gold)}")

    allowed_types = SUITES_V2[suite]["qtypes"] if suite in SUITES_V2 else VALID_QTYPES

    for qid, q in questions.items():
        if not isinstance(q, dict):
            errs.append(f"{cid}.{qid}: question must be a dict")
            continue
        qtype = q.get("type")
        if qtype not in VALID_QTYPES:
            errs.append(f"{cid}.{qid}: invalid question type '{qtype}'")
            continue
        if qtype not in allowed_types:
            errs.append(f"{cid}.{qid}: type '{qtype}' not allowed in suite '{suite}' (allowed: {allowed_types})")
        if not isinstance(q.get("instructions"), str) or not q["instructions"].strip():
            errs.append(f"{cid}.{qid}: missing or empty 'instructions'")

        g = gold.get(qid)
        if not isinstance(g, dict):
            errs.append(f"{cid}.{qid}: missing gold dict")
            continue
        if g.get("type") != qtype:
            errs.append(f"{cid}.{qid}: gold type '{g.get('type')}' != question type '{qtype}'")

        if qtype == "noul":
            if "criteria" in q:
                c = q["criteria"]
                if not (isinstance(c, dict) and set(c) == {"true", "false"}):
                    errs.append(f"{cid}.{qid}: noul criteria must have exact keys {{'true', 'false'}}")
            if g.get("label") not in (0, 1):
                errs.append(f"{cid}.{qid}: noul gold label must be 0 or 1, got {g.get('label')!r}")
            k_len = 2

        elif qtype == "choice":
            c = q.get("criteria")
            if isinstance(c, dict):
                keys = list(c.keys())
            elif isinstance(c, list) and all(isinstance(x, str) for x in c):
                keys = list(c)
            else:
                errs.append(f"{cid}.{qid}: choice 'criteria' must be a dict or list of strings")
                continue
            if len(keys) < 2 or len(set(keys)) != len(keys):
                errs.append(f"{cid}.{qid}: choice requires >= 2 unique options")
            if g.get("label") not in keys:
                errs.append(f"{cid}.{qid}: gold label {g.get('label')!r} not in choice options")
            k_len = len(keys)

        elif qtype == "score":
            c = q.get("criteria")
            if not (isinstance(c, list) and len(c) >= 2 and all(isinstance(x, str) and x.strip() for x in c)):
                errs.append(f"{cid}.{qid}: score 'criteria' must be a list of >= 2 non-empty strings")
                continue
            lbl = g.get("label")
            if not (isinstance(lbl, int) and not isinstance(lbl, bool) and 0 <= lbl < len(c)):
                errs.append(f"{cid}.{qid}: score gold label {lbl!r} out of range 0..{len(c) - 1}")
            k_len = len(c)

        elif qtype == "box":
            b = g.get("box")
            if not isinstance(b, dict) or not all(isinstance(b.get(k), (int, float)) for k in ("top", "bottom", "left", "right")):
                errs.append(f"{cid}.{qid}: box gold must contain numeric top/bottom/left/right")
            else:
                t, bt, l, r = b["top"], b["bottom"], b["left"], b["right"]
                if not (0.0 <= t < bt <= 1.0 and 0.0 <= l < r <= 1.0):
                    errs.append(f"{cid}.{qid}: box coords must satisfy 0 <= top < bottom <= 1 and 0 <= left < right <= 1")
            k_len = 0

        if "dist" in g and g["dist"] is not None:
            d = g["dist"]
            if not (isinstance(d, list) and len(d) == k_len and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in d)):
                errs.append(f"{cid}.{qid}: gold 'dist' must be a list of {k_len} non-negative finite numbers")
            elif abs(sum(d) - 1.0) > 1e-3:
                errs.append(f"{cid}.{qid}: gold 'dist' must sum to 1.0 (got {sum(d):.6f})")

    # Suite-specific metadata invariants
    if suite == "robustness_contrast":
        if not case.get("pair_id") or case.get("pair_role") not in ("a", "b"):
            errs.append(f"{cid}: robustness_contrast requires 'pair_id' and pair_role in ('a', 'b')")
    if suite == "robustness_order":
        if not case.get("perm_of"):
            errs.append(f"{cid}: robustness_order requires 'perm_of' pointing to base case id")
    if suite == "long_context":
        if case.get("length_bucket") not in ("2k-4k", "4k-8k", "8k-16k"):
            errs.append(f"{cid}: long_context requires length_bucket in ('2k-4k', '4k-8k', '8k-16k')")
    if suite == "metamorphic_coherence":
        ck = case.get("coherence_kind")
        if ck == "negation":
            pair = case.get("negation_pair")
            if not (isinstance(pair, list) and len(pair) == 2 and all(q in questions for q in pair)):
                errs.append(f"{cid}: metamorphic_coherence(negation) requires negation_pair=[q_pos, q_neg] in questions")
            elif all(q in gold for q in pair):
                if gold[pair[0]].get("label") + gold[pair[1]].get("label") != 1:
                    errs.append(f"{cid}: negation_pair gold labels must sum to 1")
        elif ck == "conjunction":
            tri = case.get("conjunction_triple")
            if not (isinstance(tri, list) and len(tri) == 3 and all(q in questions for q in tri)):
                errs.append(f"{cid}: metamorphic_coherence(conjunction) requires conjunction_triple=[q_a, q_b, q_ab]")
            elif all(q in gold for q in tri):
                want_ab = int(bool(gold[tri[0]].get("label")) and bool(gold[tri[1]].get("label")))
                if gold[tri[2]].get("label") != want_ab:
                    errs.append(f"{cid}: conjunction_triple gold[q_ab] must equal gold[q_a] AND gold[q_b]")
        else:
            errs.append(f"{cid}: metamorphic_coherence requires coherence_kind in ('negation', 'conjunction')")
    if suite == "batch_drift":
        if not case.get("batch_of") or not case.get("target_qid"):
            errs.append(f"{cid}: batch_drift requires 'batch_of' and 'target_qid'")
        elif case["target_qid"] not in questions or len(questions) < 2:
            errs.append(f"{cid}: batch_drift must include target_qid plus >=1 sibling question")

    # Media existence & bounds checks (images, audio, pdf, video)
    if check_images:
        media_refs = list(iter_media_refs(case.get("state"))) + list(iter_media_refs(questions))
        img_paths = [p for k, p in media_refs if k == "image"]
        if suite in VISION_INDEX_SUITES or suite in BOX_SUITES:
            if not img_paths:
                errs.append(f"{cid}: vision suite '{suite}' must reference at least one image")
            if suite == "vis_multi_diff" and len(img_paths) < 2:
                errs.append(f"{cid}: vis_multi_diff requires at least 2 images in state")
        omni_req = {"omni_audio_triage": "audio", "omni_pdf_audit": "pdf", "omni_video_check": "video"}
        if suite in omni_req:
            want_kind = omni_req[suite]
            if not any(k == want_kind for k, _ in media_refs):
                errs.append(f"{cid}: omnimodal suite '{suite}' must reference at least one '{want_kind}' asset")
        for kind, rel in media_refs:
            full = os.path.join(vault_root, rel) if vault_root and not os.path.isabs(rel) else rel
            if not os.path.exists(full):
                errs.append(f"{cid}: missing {kind} '{rel}'")
                continue
            size = os.path.getsize(full)
            if size > MEDIA_MAX_BYTES[kind]:
                errs.append(f"{cid}: {kind} '{rel}' is {size} bytes (max {MEDIA_MAX_BYTES[kind]})")
            if kind == "image":
                try:
                    from PIL import Image  # optional check
                    with Image.open(full) as im:
                        w, h = im.size
                        if min(w, h) < IMG_MIN_SIDE or max(w, h) > IMG_MAX_SIDE or w * h < IMG_MIN_PIXELS:
                            errs.append(f"{cid}: image '{rel}' size {w}x{h} violates cross-provider bounds")
                except ImportError:
                    pass

    return errs


def validate_dataset(cases: list[dict[str, Any]], vault_root: str | None = None, check_images: bool = True) -> list[str]:
    """Validate all cases plus cross-case & cross-split integrity invariants."""
    errs: list[str] = []
    by_id: dict[str, dict[str, Any]] = {}
    payload_splits: dict[str, set[str]] = defaultdict(set)
    contrast_pairs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for case in cases:
        errs.extend(validate_case(case, vault_root=vault_root, check_images=check_images))
        cid = case.get("id")
        if cid in by_id:
            errs.append(f"duplicate case id: '{cid}'")
        elif isinstance(cid, str):
            by_id[cid] = case
        if case.get("split") in VALID_SPLITS:
            payload_splits[canonical_payload_hash(case)].add(case["split"])
        if case.get("suite") == "robustness_contrast" and case.get("pair_id"):
            contrast_pairs[(case.get("split", ""), case["pair_id"])].append(case)

    # Cross-split leakage check
    for h, splits in payload_splits.items():
        if len(splits) > 1:
            errs.append(f"cross-split payload leakage detected (hash {h[:12]}) across splits {sorted(splits)}")

    # Counterfactual pair integrity
    for (split, pid), members in contrast_pairs.items():
        if len(members) != 2:
            errs.append(f"robustness_contrast pair '{pid}' in split '{split}' has {len(members)} cases (expected 2)")
            continue
        roles = {m.get("pair_role") for m in members}
        if roles != {"a", "b"}:
            errs.append(f"robustness_contrast pair '{pid}' must have roles 'a' and 'b' (got {sorted(roles)})")
        a, b = (members[0], members[1]) if members[0].get("pair_role") == "a" else (members[1], members[0])
        if set(a.get("questions", {})) != set(b.get("questions", {})):
            errs.append(f"robustness_contrast pair '{pid}' has mismatched question ids")
        else:
            flipped = any(a["gold"][q].get("label") != b["gold"][q].get("label") for q in a["questions"])
            if not flipped:
                errs.append(f"robustness_contrast pair '{pid}' does not flip any gold label between a and b")

    # Option-order permutation integrity
    for case in cases:
        if case.get("suite") != "robustness_order":
            continue
        base_id = case.get("perm_of")
        base = by_id.get(base_id) if isinstance(base_id, str) else None
        if base is None:
            errs.append(f"{case.get('id')}: perm_of '{base_id}' not found in dataset")
            continue
        if base.get("split") != case.get("split"):
            errs.append(f"{case.get('id')}: perm_of '{base_id}' is in different split ({base.get('split')} vs {case.get('split')})")
        if base.get("state") != case.get("state"):
            errs.append(f"{case.get('id')}: state differs from base case '{base_id}'")
        for qid, q in case.get("questions", {}).items():
            if qid not in base.get("questions", {}):
                errs.append(f"{case.get('id')}.{qid}: missing in base case '{base_id}'")
                continue
            bq = base["questions"][qid]
            if q.get("type") != "choice" or bq.get("type") != "choice":
                errs.append(f"{case.get('id')}.{qid}: robustness_order only supports choice questions")
                continue
            opts_a, opts_b = question_options(bq), question_options(q)
            if set(opts_a) != set(opts_b):
                errs.append(f"{case.get('id')}.{qid}: option keys differ from base case '{base_id}'")
            elif opts_a == opts_b:
                errs.append(f"{case.get('id')}.{qid}: option order was not permuted vs base case '{base_id}'")
            if case["gold"][qid].get("label") != base["gold"][qid].get("label"):
                errs.append(f"{case.get('id')}.{qid}: gold label differs from base case '{base_id}'")

    # Batch-drift twin integrity
    for case in cases:
        if case.get("suite") != "batch_drift":
            continue
        base_id = case.get("batch_of")
        tqid = case.get("target_qid")
        base = by_id.get(base_id) if isinstance(base_id, str) else None
        if base is None:
            errs.append(f"{case.get('id')}: batch_of '{base_id}' not found in dataset")
            continue
        if base.get("split") != case.get("split"):
            errs.append(f"{case.get('id')}: batch_of '{base_id}' is in different split")
        if base.get("state") != case.get("state"):
            errs.append(f"{case.get('id')}: state differs from base case '{base_id}'")
        if tqid not in base.get("questions", {}) or tqid not in case.get("questions", {}):
            errs.append(f"{case.get('id')}: target_qid '{tqid}' must exist in both base and batch cases")
        elif case["questions"][tqid] != base["questions"][tqid]:
            errs.append(f"{case.get('id')}.{tqid}: target question definition differs from base case '{base_id}'")

    return errs
