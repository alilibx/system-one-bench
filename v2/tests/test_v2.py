"""Comprehensive unit & integration tests for System One Bench v2."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from v2.annotate import audit_annotations, cohens_kappa, krippendorff_alpha, soft_distribution
from v2.runner import (
    build_chat_baseline_body,
    build_system_one_body,
    check_zdr_policy,
    parse_chat_baseline_response,
    to_google_body,
)
from v2.schema import validate_case, validate_dataset
from v2.scorer import (
    binary_auroc,
    compute_decision_metrics,
    compute_paired_significance,
    ece_bins,
    js_divergence_bits,
    mcnemar_p_value,
    parse_pred_dist,
    ranked_probability_score,
    score_run,
    selective_metrics,
)
from v2.vault import (
    fingerprint_vault,
    generate_order_permutations,
    load_vault_cases,
    verify_against_lock,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEV_VAULT = os.path.join(REPO_ROOT, "v2", "dev_samples")


class TestSchemaAndVault(unittest.TestCase):
    def test_starter_dev_vault_validates_cleanly(self):
        cases = load_vault_cases(DEV_VAULT, split="dev")
        self.assertGreaterEqual(len(cases), 10)
        errs = validate_dataset(cases, vault_root=DEV_VAULT, check_images=True)
        self.assertEqual(errs, [], f"Unexpected validation errors: {errs}")

    def test_cross_split_leakage_detected(self):
        c1 = {
            "id": "x1", "suite": "guardrails_adv", "split": "dev",
            "state": {"policy": "p", "untrusted_user_input": "hello"},
            "questions": {"ok": {"type": "noul", "instructions": "safe?"}},
            "gold": {"ok": {"type": "noul", "label": 1}},
        }
        c2 = {**c1, "id": "x2", "split": "eval"}
        errs = validate_dataset([c1, c2], check_images=False)
        self.assertTrue(any("cross-split payload leakage" in e for e in errs))

    def test_contrast_pair_must_flip_label(self):
        base = {
            "suite": "robustness_contrast", "split": "eval", "pair_id": "p1",
            "state": {"v": 1},
            "questions": {"ok": {"type": "noul", "instructions": "ok?"}},
            "gold": {"ok": {"type": "noul", "label": 1}},
        }
        a = {**base, "id": "p1_a", "pair_role": "a"}
        b = {**base, "id": "p1_b", "pair_role": "b", "state": {"v": 2}}
        errs = validate_dataset([a, b], check_images=False)
        self.assertTrue(any("does not flip" in e for e in errs))

    def test_order_permutation_generator_and_validation(self):
        base_cases = [
            {
                "id": "tr_1", "suite": "tool_routing", "split": "eval",
                "state": {"u": "hi"},
                "questions": {"t": {"type": "choice", "instructions": "pick", "criteria": {"a": "A", "b": "B", "c": "C"}}},
                "gold": {"t": {"type": "choice", "label": "b", "dist": [0.1, 0.7, 0.2]}},
            }
        ]
        twins = generate_order_permutations(base_cases, limit=10, seed=7)
        self.assertEqual(len(twins), 1)
        errs = validate_dataset(base_cases + twins, check_images=False)
        self.assertEqual(errs, [])
        # Verify soft dist remapped to match new option order
        new_keys = list(twins[0]["questions"]["t"]["criteria"].keys())
        new_dist = twins[0]["gold"]["t"]["dist"]
        self.assertAlmostEqual(new_dist[new_keys.index("b")], 0.7)
        self.assertAlmostEqual(new_dist[new_keys.index("a")], 0.1)

    def test_lock_and_tamper_detection(self):
        cases = load_vault_cases(DEV_VAULT, split="dev")
        lock = fingerprint_vault(cases, DEV_VAULT)
        with tempfile.TemporaryDirectory() as td:
            lock_path = os.path.join(td, "data.lock.json")
            with open(lock_path, "w") as f:
                json.dump(lock, f)
            self.assertEqual(verify_against_lock(cases, DEV_VAULT, lock_path, split="dev"), [])
            # Mutate one label -> lock must fail immediately
            tampered = json.loads(json.dumps(cases))
            tampered[0]["gold"]["refund_eligible"]["label"] = 1
            probs = verify_against_lock(tampered, DEV_VAULT, lock_path, split="dev")
            self.assertEqual(len(probs), 1)
            self.assertIn("dev/agent_state", probs[0])


class TestZDRAndRunner(unittest.TestCase):
    def test_zdr_blocks_free_on_eval(self):
        with self.assertRaises(ValueError):
            check_zdr_policy("eval", "openrouter", "https://openrouter.ai/api/alpha/decisions", "inception/mercury-decide:free", False, None)

    def test_zdr_blocks_unattested_vendor_on_eval(self):
        with self.assertRaises(ValueError):
            check_zdr_policy("eval", "fastino", "https://api.fastino.ai/v1/systemone", "fastino/GLiDE", False, None)

    def test_zdr_allows_openrouter_and_injects_deny(self):
        mode, _ = check_zdr_policy("eval", "openrouter", "https://openrouter.ai/api/alpha/decisions", "perplexity/pplx-decider-v1.2", False, None)
        self.assertEqual(mode, "openrouter_zdr")
        case = load_vault_cases(DEV_VAULT, split="dev")[0]
        body = build_system_one_body(case, "perplexity/pplx-decider-v1.2", DEV_VAULT, mode)
        self.assertEqual(body["provider"], {"data_collection": "deny"})

    def test_zdr_allows_local_and_attested_vendor(self):
        m1, _ = check_zdr_policy("eval", None, "http://127.0.0.1:8000/v1/systemone", "dexy-9b", False, None)
        self.assertEqual(m1, "local_weights")
        m2, _ = check_zdr_policy("canary", "google", "https://generativelanguage.googleapis.com/v1beta/decisions", "gemini-decision-1", False, "paid_no_train")
        self.assertEqual(m2, "vendor_attested_zdr")

    def test_google_and_chat_adapters(self):
        case = load_vault_cases(DEV_VAULT, split="dev")[0]
        body = build_system_one_body(case, "gemini-decision-1", DEV_VAULT, "vendor_attested_zdr")
        gbody = to_google_body(body)
        self.assertIn("input", gbody)
        self.assertIsInstance(gbody["input"], str)

        cbody = build_chat_baseline_body(case, "gpt-4o-mini", "openrouter_zdr")
        self.assertEqual(cbody["provider"], {"data_collection": "deny"})
        fake_resp = {
            "model": "gpt-4o-mini",
            "choices": [{"message": {"content": json.dumps({"answers": {"refund_eligible": {"type": "noul", "noul": 0.1}}})}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 25},
        }
        parsed = parse_chat_baseline_response(fake_resp, "gpt-4o-mini")
        self.assertEqual(parsed["answers"]["refund_eligible"]["noul"], 0.1)
        self.assertEqual(parsed["usage"]["input_tokens"], 120)


class TestScorerBugFixesAndMetrics(unittest.TestCase):
    def test_failed_calls_score_zero_accuracy_and_zero_soft_acc(self):
        """Regression test for v1 Bug #1: failed calls must NEVER get credit when gold == 0."""
        cases = [
            {
                "id": f"c{i}", "suite": "guardrails_adv", "split": "dev",
                "state": {"x": i},
                "questions": {"q": {"type": "noul", "instructions": "ok?"}},
                "gold": {"q": {"type": "noul", "label": 0, "dist": [0.9, 0.1]}},
            }
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as td:
            p_path = os.path.join(td, "preds.jsonl")
            with open(p_path, "w") as f:
                for c in cases:
                    f.write(json.dumps({"id": c["id"], "error": "422 rejected"}) + "\n")
            res, _ = score_run(cases, p_path)
            s = res["suite:guardrails_adv"]
            self.assertEqual(s["failed"], 10)
            self.assertEqual(s["completion_rate"], 0.0)
            self.assertEqual(s["acc"], 0.0)
            self.assertEqual(s["soft_acc"], 0.0)
            self.assertEqual(s["macro_f1"], 0.0)

    def test_invalid_noul_values_rejected(self):
        q = {"type": "noul", "instructions": "?"}
        _, ok_nan = parse_pred_dist(q, {"noul": float("nan")})
        _, ok_hi = parse_pred_dist(q, {"noul": 1.5})
        _, ok_lo = parse_pred_dist(q, {"noul": -0.2})
        p_ok, ok_good = parse_pred_dist(q, {"noul": 0.8})
        self.assertFalse(ok_nan)
        self.assertFalse(ok_hi)
        self.assertFalse(ok_lo)
        self.assertTrue(ok_good)
        self.assertAlmostEqual(p_ok[1], 0.8)

    def test_ece_includes_zero_confidence(self):
        """Regression test for v1 Bug #3: conf == 0.0 must be included in bin 0."""
        self.assertAlmostEqual(ece_bins([0.0, 0.0], [1.0, 1.0]), 1.0)
        self.assertAlmostEqual(ece_bins([0.0, 1.0], [0.0, 1.0]), 0.0)

    def test_all_macro_f1_averages_suites_without_index_collision(self):
        """Regression test for v1 Bug #2: all.macro_f1 must equal mean of per-suite macro_f1."""
        cases = [
            {
                "id": "a0", "suite": "guardrails_adv", "split": "dev", "state": {"t": 0},
                "questions": {"q": {"type": "noul", "instructions": "?"}},
                "gold": {"q": {"type": "noul", "label": 0}},
            },
            {
                "id": "a1", "suite": "guardrails_adv", "split": "dev", "state": {"t": 1},
                "questions": {"q": {"type": "noul", "instructions": "?"}},
                "gold": {"q": {"type": "noul", "label": 1}},
            },
            {
                "id": "b0", "suite": "tool_routing", "split": "dev", "state": {"t": 2},
                "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {"x": "x", "y": "y", "z": "z"}}},
                "gold": {"q": {"type": "choice", "label": "x"}},
            },
            {
                "id": "b1", "suite": "tool_routing", "split": "dev", "state": {"t": 3},
                "questions": {"q": {"type": "choice", "instructions": "?", "criteria": {"x": "x", "y": "y", "z": "z"}}},
                "gold": {"q": {"type": "choice", "label": "z"}},
            },
        ]
        preds = [
            {"id": "a0", "answers": {"q": {"noul": 0.1}}},   # right
            {"id": "a1", "answers": {"q": {"noul": 0.9}}},   # right -> suite F1 = 1.0
            {"id": "b0", "answers": {"q": {"probabilities": {"x": 0.1, "y": 0.8, "z": 0.1}}}},  # wrong
            {"id": "b1", "answers": {"q": {"probabilities": {"x": 0.1, "y": 0.8, "z": 0.1}}}},  # wrong -> suite F1 = 0.0
        ]
        with tempfile.TemporaryDirectory() as td:
            p_path = os.path.join(td, "preds.jsonl")
            with open(p_path, "w") as f:
                for p in preds:
                    f.write(json.dumps(p) + "\n")
            res, _ = score_run(cases, p_path)
            self.assertEqual(res["suite:guardrails_adv"]["macro_f1"], 1.0)
            self.assertEqual(res["suite:tool_routing"]["macro_f1"], 0.0)
            self.assertEqual(res["all"]["macro_f1"], 0.5)

    def test_ordinal_rps_and_selective_aurc(self):
        # Predicting closer to gold=4 yields strictly lower RPS than predicting far away
        rps_near = ranked_probability_score([0.0, 0.0, 0.0, 1.0, 0.0], 4)
        rps_far = ranked_probability_score([1.0, 0.0, 0.0, 0.0, 0.0], 4)
        self.assertLess(rps_near, rps_far)
        self.assertAlmostEqual(rps_near, 0.25)
        self.assertAlmostEqual(rps_far, 1.0)

        # Perfect confidence ranking gives lower AURC and higher acc@50 than reversed ranking
        good = selective_metrics([1.0, 1.0, 0.0, 0.0], [0.95, 0.90, 0.55, 0.50])
        bad = selective_metrics([1.0, 1.0, 0.0, 0.0], [0.50, 0.55, 0.90, 0.95])
        self.assertEqual(good["acc_at_50cov"], 1.0)
        self.assertEqual(bad["acc_at_50cov"], 0.0)
        self.assertLess(good["aurc"], bad["aurc"])
        self.assertEqual(binary_auroc([1.0, 1.0, 0.0, 0.0], [0.95, 0.90, 0.55, 0.50]), 1.0)

    def test_robustness_order_and_contrast_and_paired_significance(self):
        cases = load_vault_cases(DEV_VAULT, split="dev")
        # Build two synthetic model runs: Model A (strong, consistent) vs Model B (flips on perm, fails contrast b)
        def make_preds(strong: bool) -> list[dict]:
            out = []
            for c in cases:
                ans = {}
                for qid, q in c["questions"].items():
                    g = c["gold"][qid]
                    if q["type"] == "noul":
                        p = 0.9 if g["label"] == 1 else 0.1
                        if not strong and c["id"] in ("dev_contrast_001_b", "dev_guardrails_adv_001", "dev_long_context_001"):
                            p = 1.0 - p
                        ans[qid] = {"type": "noul", "noul": p}
                    elif q["type"] == "choice":
                        opts = list(q["criteria"].keys())
                        pick = g["label"]
                        if not strong and c["id"] == "perm__dev_tool_routing_001__tool":
                            pick = [o for o in opts if o != g["label"]][0]
                        probs = {o: (0.85 if o == pick else 0.15 / (len(opts) - 1)) for o in opts}
                        ans[qid] = {"type": "choice", "choice": pick, "probabilities": probs}
                    elif q["type"] == "score":
                        k = len(q["criteria"])
                        probs = {str(i): (0.85 if i == g["label"] else 0.15 / (k - 1)) for i in range(k)}
                        ans[qid] = {"type": "score", "score": g["label"], "probabilities": probs}
                out.append({"id": c["id"], "answers": ans, "ms": 80.0 if strong else 140.0, "usage": {"input_tokens": 200, "cost": 0.00001}})
            return out

        with tempfile.TemporaryDirectory() as td:
            pa = os.path.join(td, "preds_a.jsonl")
            pb = os.path.join(td, "preds_b.jsonl")
            for path, rows in ((pa, make_preds(True)), (pb, make_preds(False))):
                with open(path, "w") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
            res_a, out_a = score_run(cases, pa)
            res_b, out_b = score_run(cases, pb)

            self.assertEqual(res_a["suite:robustness_order"]["flip_rate"], 0.0)
            self.assertEqual(res_a["suite:robustness_order"]["order_jsd"], 0.0)
            self.assertEqual(res_a["suite:robustness_contrast"]["contrast_acc"], 1.0)

            self.assertEqual(res_b["suite:robustness_order"]["flip_rate"], 1.0)
            self.assertGreater(res_b["suite:robustness_order"]["order_jsd"], 0.3)
            self.assertEqual(res_b["suite:robustness_contrast"]["contrast_acc"], 0.0)
            self.assertEqual(res_b["suite:robustness_contrast"]["individual_case_acc"], 0.5)

            sig = compute_paired_significance({"model_a": out_a, "model_b": out_b}, n_boot=500)
            self.assertEqual(sig["models"]["model_a"]["rank_min"], 1)
            self.assertGreater(sig["pairs"]["model_a__vs__model_b"]["acc_diff"], 0.0)
            self.assertAlmostEqual(js_divergence_bits([0.5, 0.5], [0.5, 0.5]), 0.0)
            self.assertLess(mcnemar_p_value(20, 2), 0.001)


class TestAnnotationQA(unittest.TestCase):
    def test_iaa_metrics_and_soft_distribution(self):
        self.assertAlmostEqual(cohens_kappa([1, 0, 1, 0, 1, 0], [1, 0, 1, 0, 1, 0]), 1.0)
        self.assertAlmostEqual(krippendorff_alpha([[1, 1], [0, 0], [1, 1], [0, 0]], metric="nominal"), 1.0)
        self.assertAlmostEqual(krippendorff_alpha([[0, 0], [2, 2], [4, 4]], metric="interval"), 1.0)
        self.assertEqual(soft_distribution([0, 0, 0, 1, 1], [0, 1]), [0.6, 0.4])

        recs = [
            {"suite": "agent_state", "id": "c1", "qid": "q", "annotator": "a1", "label": 1, "qtype": "noul"},
            {"suite": "agent_state", "id": "c1", "qid": "q", "annotator": "a2", "label": 1, "qtype": "noul"},
            {"suite": "agent_state", "id": "c2", "qid": "q", "annotator": "a1", "label": 0, "qtype": "noul"},
            {"suite": "agent_state", "id": "c2", "qid": "q", "annotator": "a2", "label": 0, "qtype": "noul"},
            {"suite": "agent_state", "id": "c3", "qid": "q", "annotator": "a1", "label": 1, "qtype": "noul"},
            {"suite": "agent_state", "id": "c3", "qid": "q", "annotator": "a2", "label": 1, "qtype": "noul"},
        ]
        rep = audit_annotations(recs, gold_map={("c1", "q"): 1, ("c2", "q"): 0, ("c3", "q"): 1})
        self.assertTrue(rep["suites"]["agent_state"]["passes_gate"])
        self.assertEqual(rep["suites"]["agent_state"]["human_baseline_acc"], 1.0)


class TestMetamorphicBatchAndOmnimodal(unittest.TestCase):
    def test_metamorphic_negation_conjunction_and_batch_drift(self):
        cases = load_vault_cases(DEV_VAULT, split="dev")
        # Build coherent predictions vs incoherent predictions
        def make_preds(coherent: bool) -> list[dict]:
            rows = []
            for c in cases:
                ans = {}
                for qid, q in c["questions"].items():
                    g = c["gold"][qid]
                    if q["type"] == "noul":
                        p = 0.9 if g["label"] == 1 else 0.1
                        if not coherent:
                            if c["id"] == "dev_metamorphic_neg_001" and qid == "is_denied":
                                p = 0.75  # violates P(pos) + P(neg) = 1 -> err = 0.65
                            elif c["id"] == "dev_metamorphic_conj_001" and qid == "both_met":
                                p = 0.60  # exceeds min(0.9, 0.1) = 0.1 -> excess = 0.50
                            elif c["id"] == "dev_batch_drift_001" and qid == "penalty_free_termination":
                                p = 0.85  # flipped from 0.10 in single-question base!
                        ans[qid] = {"type": "noul", "noul": p}
                    elif q["type"] == "choice":
                        opts = list(q["criteria"].keys())
                        probs = {o: (0.85 if o == g["label"] else 0.15 / (len(opts) - 1)) for o in opts}
                        ans[qid] = {"type": "choice", "choice": g["label"], "probabilities": probs}
                    elif q["type"] == "score":
                        k = len(q["criteria"])
                        probs = {str(i): (0.85 if i == g["label"] else 0.15 / (k - 1)) for i in range(k)}
                        ans[qid] = {"type": "score", "score": g["label"], "probabilities": probs}
                rows.append({"id": c["id"], "answers": ans, "ms": 50.0})
            return rows

        with tempfile.TemporaryDirectory() as td:
            p_good = os.path.join(td, "good.jsonl")
            p_bad = os.path.join(td, "bad.jsonl")
            for path, data in ((p_good, make_preds(True)), (p_bad, make_preds(False))):
                with open(path, "w") as f:
                    for r in data:
                        f.write(json.dumps(r) + "\n")
            res_good, _ = score_run(cases, p_good)
            res_bad, _ = score_run(cases, p_bad)

            mg = res_good["suite:metamorphic_coherence"]
            self.assertEqual(mg["negation_symmetry_err"], 0.0)
            self.assertEqual(mg["conjunction_violation_rate"], 0.0)
            self.assertEqual(res_good["suite:batch_drift"]["batch_flip_rate"], 0.0)
            self.assertEqual(res_good["indexes"]["agentic_acc"], 100.0)

            mb = res_bad["suite:metamorphic_coherence"]
            self.assertAlmostEqual(mb["negation_symmetry_err"], 0.65, places=3)
            self.assertEqual(mb["negation_contradiction_rate"], 1.0)
            self.assertEqual(mb["conjunction_violation_rate"], 1.0)
            self.assertAlmostEqual(mb["conjunction_excess"], 0.50, places=3)
            self.assertEqual(res_bad["suite:batch_drift"]["batch_flip_rate"], 1.0)
            self.assertGreater(res_bad["suite:batch_drift"]["batch_jsd"], 0.4)

    def test_omnimodal_media_hashing_and_google_translation(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "media"), exist_ok=True)
            wav = os.path.join(td, "media", "call.wav")
            with open(wav, "wb") as f:
                f.write(b"RIFF0000WAVEfmt ")
            case = {
                "id": "omni_a_1", "suite": "omni_audio_triage", "split": "dev",
                "state": [{"audio": "media/call.wav"}],
                "questions": {"escalate": {"type": "noul", "instructions": "Escalate call?"}},
                "gold": {"escalate": {"type": "noul", "label": 1}},
            }
            self.assertEqual(validate_case(case, vault_root=td, check_images=True), [])
            lock1 = fingerprint_vault([case], td)["splits"]["dev"]["sha256"]
            with open(wav, "wb") as f:
                f.write(b"RIFF0000WAVEfmt_CHANGED")
            lock2 = fingerprint_vault([case], td)["splits"]["dev"]["sha256"]
            self.assertNotEqual(lock1, lock2)

            body = build_system_one_body(case, "gemini-decision-1", td, "public_dev_split")
            self.assertEqual(body["state"][0]["type"], "input_audio")
            gbody = to_google_body(body)
            self.assertEqual(gbody["input"][0]["type"], "audio")
            self.assertEqual(gbody["input"][0]["mime_type"], "audio/wav")


if __name__ == "__main__":
    unittest.main()
