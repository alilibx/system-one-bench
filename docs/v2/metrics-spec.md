# System One Bench v2 — Metrics, Bug Fixes & Statistical Engine

System One Bench v2 fixes every scoring bug discovered in v1 and elevates **probabilistic quality**, **selective escalation**, **robustness**, and **paired statistical significance** to first-class leaderboard dimensions.

---

## 1. v1 Scoring Bugs Fixed in v2

| # | v1 Bug | Real Impact in v1 | v2 Fix (`v2/scorer.py`) |
|---|---|---|---|
| 1 | `correct = (y == yhat)` ignored `ok` ([score.py:107](/Users/ali/Development/me/apps/system-one-bench/score.py:107)); failed calls got uniform `p` whose `argmax` is `0` | `classify1` failed 200/200 on `ar_offensive` and got **80.0% acc**; 50% acc & 0% ECE on failed `sst2` | Failed/malformed calls always set `correct = 0.0`, `soft_acc = 0.0`, and are tracked via explicit `completion_rate` |
| 2 | `all.macro_f1` pooled integer indices `0..76` across unrelated suites ([score.py:110](/Users/ali/Development/me/apps/system-one-bench/score.py:110)) | `dexy_decision_9b` showed `82.76% acc` vs `91.72% macro_f1` (dominated by Banking77 classes 20–76) | Macro-F1 computed **strictly per suite**, then macro-averaged across suites |
| 3 | `ece()` used `(conf > lo) & (conf <= hi)` ([score.py:97](/Users/ali/Development/me/apps/system-one-bench/score.py:97)) | Silently dropped any `conf == 0.0` (including failed box calls) | First bin is left-closed `[0.0, 0.1]`; all subsequent bins `(lo, hi]` |
| 4 | `noul` value `float(ans["noul"])` unvalidated ([score.py:48](/Users/ali/Development/me/apps/system-one-bench/score.py:48)) | NaN or out-of-`[0, 1]` values corrupt NLL/Brier/ECE | Non-finite or out-of-range (`< -1e-6` or `> 1 + 1e-6`) responses mark `ok = False`; minor numeric drift clamped to `[0, 1]` |
| 5 | `latency_ms` read from concurrent run, ignoring sequential `latency_*.jsonl` ([score.py:150](/Users/ali/Development/me/apps/system-one-bench/score.py:150)) | Mixed concurrency latency with interactive latency; 8 new models had `null` | Separate `latency_c1` (sequential probe) and `latency_c8` (concurrent), each with `p50`, `p95`, `p99` |
| 6 | Independent-sample z-test for ties ([build_pages.py:426](/Users/ali/Development/me/apps/system-one-bench/.github/scripts/build_pages.py:426)) | Overstated variance on paired cases → 19/22 datasets called ties | **Paired Bootstrap (10,000 resamples)** + **McNemar's test** on per-case outcomes → compact public `significance.json` |

---

## 2. Core Metrics Defined

Every non-box decision produces:
- Validated probability vector $p \in \Delta^{K-1}$ (`ok = True`), or failure (`ok = False`)
- Gold label $y \in \{0, \dots, K-1\}$ and optional human soft gold distribution $q \in \Delta^{K-1}$
- Predicted class $\hat{y} = \arg\max_k p_k$ and top confidence $c = \max_k p_k$ (for `ok = False`: `correct = 0`, `c = 0.0`, uniform fallback $u_k = 1/K$ for proper loss penalty)

### A. Decision Quality
1. **Accuracy (`acc`):** $\frac{1}{N} \sum_i \mathbb{1}[\text{ok}_i \land \hat{y}_i = y_i]$.
2. **Suite Macro-F1 (`macro_f1`):** Unweighted mean of per-class F1 over classes present in that suite's gold labels. Overall `macro_f1` is the unweighted mean of suite `macro_f1` scores.
3. **Completion Rate (`completion_rate`):** $\frac{1}{N} \sum_i \mathbb{1}[\text{ok}_i]$. Separates capability from API/schema rejections cleanly while still penalizing rejections in `acc` and proper losses.

### B. Probabilistic Quality (First-Class on v2!)
4. **Negative Log-Likelihood (`nll`):** $\frac{1}{N} \sum_i -\log(\max(p_{i, y_i}, 10^{-6}))$ (lower is better).
5. **Log-Loss Skill Score (`nll_skill`, 0–100 scale):**
   $$\text{NLL\_Skill} = 100 \times \left(1 - \frac{\text{NLL}_{\text{model}}}{\text{NLL}_{\text{uniform}}}\right), \quad \text{where } \text{NLL}_{\text{uniform}} = \frac{1}{N}\sum_i \log K_i$$
   Normalized across suites with different cardinalities $K$! A uniform guesser scores **0.0**, a perfect calibrated model approaches **100.0**, and an overconfident wrong model can score **negative**. This makes probabilistic quality directly comparable across 2-way, 6-way, and 60-way suites.
6. **Multi-class Brier Score (`brier`):** $\frac{1}{N}\sum_i \sum_{k=0}^{K_i-1} (p_{i,k} - \mathbb{1}[k = y_i])^2$ (lower is better), plus **Brier Skill Score (`brier_skill`)** normalized against uniform baseline $1 - 1/K$.
7. **Top-Label ECE (`ece`, 10 uniform bins `[0, 0.1], (0.1, 0.2], ..., (0.9, 1.0]`):** Weighted calibration error over valid predictions (plus `ece_all` including failures at `c = 0`).
8. **Catastrophic Overconfidence (`p_true_zero`):** Fraction of decisions where $p_{i, y_i} < 10^{-4}$ (assigning near-zero probability to the truth).

### C. Selective Escalation (The #1 System One Business Metric)
In production, System One models auto-handle high-confidence traffic and escalate low-confidence cases to a slower System Two LLM or human reviewer.
9. **Confidence AUROC (`conf_auroc`):** Exact Mann-Whitney U AUROC testing whether $c_i$ ranks correct predictions above wrong predictions.
10. **Selective Accuracy at Coverage $\tau$ (`acc_at_80cov`, `acc_at_50cov`):** Sort all $N$ cases by descending confidence $c_i$ (failures placed last at $c = 0$) and compute accuracy on the top $\lceil \tau N \rceil$ cases.
11. **Area Under Risk-Coverage Curve (`aurc`, lower is better):**
    $$\text{AURC} = \frac{1}{N} \sum_{m=1}^{N} \text{Risk}(m), \quad \text{Risk}(m) = 1 - \frac{1}{m}\sum_{j=1}^{m} \text{correct}_{\pi(j)}$$
    where $\pi$ sorts items by descending confidence. Combines accuracy and confidence ranking into one single, threshold-free metric!

### D. Ordinal, Soft-Gold & Box Metrics
12. **Ranked Probability Score (`rps`, lower is better, for `score` suites):**
    $$\text{RPS}(p, y) = \frac{1}{K - 1} \sum_{k=0}^{K-2} \left( \sum_{j=0}^{k} p_j - \mathbb{1}[y \le k] \right)^2$$
    Strictly proper scoring rule for ordered categories—penalizes predicting level 0 when gold is 4 far more than predicting level 3. Reported alongside **`score_mae`** ($|\mathbb{E}[p] - y|$).
13. **Soft-Gold KL (`kl_gold`) & Soft Accuracy (`soft_acc`):** Computed on `calibration_ambiguity` where multi-annotator distribution $q$ exists (`soft_acc` masked by `ok`).
14. **Box Spatial Grounding (`iou_50`, `iou_75`, `mean_iou`, `box_ece`, `box_auroc`):** Adds strict `IoU ≥ 0.75` alongside `IoU ≥ 0.50` to prevent saturation on UI click targets.

### E. Robustness, Metamorphic & Batch Coherence Metrics (Track B)
15. **Option-Order Flip Rate (`flip_rate`, lower is better):** Fraction of `robustness_order` pairs where $\hat{y}_{\text{orig}} \neq \hat{y}_{\text{perm}}$ (counting failed calls as flipped).
16. **Order Sensitivity JS Divergence (`order_jsd`, lower is better):** Mean Jensen-Shannon divergence (base 2, bounded in $[0, 1]$) between aligned original and permuted probability distributions.
17. **Order-Consistent Accuracy (`order_consistent_acc`):** Fraction of pairs where the model is right on **both** orderings.
18. **Paired Contrast Accuracy (`contrast_acc`):** On `robustness_contrast` pairs $(A, B)$, fraction of pairs where the model is right on **both** $A$ and $B$.
19. **Negation Symmetry Error (`negation_symmetry_err`, lower is better):** On `metamorphic_coherence` negation pairs `(q_pos, q_neg)`, mean $|p(q_{\text{pos}}) + p(q_{\text{neg}}) - 1|$. Ideal = `0.0`.
20. **Conjunction Violation Rate (`conjunction_violation_rate`, lower is better):** On `metamorphic_coherence` triples `(q_a, q_b, q_ab)`, fraction where $p(q_{ab}) > \min(p(q_a), p(q_b)) + 0.02$, paired with mean violation magnitude `conjunction_excess`.
21. **Batch-Question Drift (`batch_flip_rate`, `batch_jsd`, lower is better):** On `batch_drift` pairs comparing a target question evaluated alone vs. packed inside a 20–25 question batch on the identical `state`, fraction of argmax flips and mean JS divergence between single-call and batched probability vectors.

---

## 3. Headline Composite Indexes

The site exposes **four crisp, switchable leaderboard lenses** (never hiding probabilities behind argmax):

1. **System One Core Index (Accuracy):** Equal-weighted mean accuracy across the 6 Track A suites (`0–100`).
2. **Probabilistic Skill Index (`Prob Skill`):** Equal-weighted mean `nll_skill` across the 6 Track A suites (directly separates calibrated models from overconfident ones).
3. **Escalation Efficiency (`Acc @ 80%` / `AURC`):** Mean selective accuracy when auto-handling 80% of traffic (and escalating the bottom 20%).
4. **Track Indexes:**
   - **Robustness Score:** Mean of `contrast_acc` and `order_consistent_acc` (with `flip_rate` shown right beside it).
   - **Arabic Index:** Equal-weighted mean across `ar_dialects` and `ar_agent_policy`.
   - **Multilingual Index:** Equal-weighted mean across `ar_dialects`, `ar_agent_policy`, and `multilingual_core`.
   - **Vision Index:** Equal-weighted mean across `vis_ui_state`, `vis_docs_tables`, and `vis_multi_diff` (`vis_ui_box` reported in its own Spatial Grounding table).

---

## 4. Paired Statistical Significance (`significance.json`)

Because every model answers the **exact same private cases**, we retain binary/loss vectors inside the Private Vault and export only aggregate pairwise statistics:

1. **Per-Model 95% Bootstrap CI:** Stratified bootstrap (`B = 10,000` resamples, resampling *cases*—keeping multi-question cases grouped as clusters so correlated questions in `agent_state` don't artificially narrow CIs!).
2. **Pairwise Paired Bootstrap (`p_value`, `diff_ci95`):** For every pair of ranked models $(A, B)$, compute the distribution of $\Delta_b = \text{Index}_b(A) - \text{Index}_b(B)$ on identical case resamples.
   - Model $A$ **statistically beats** Model $B$ iff the 95% paired bootstrap CI of $\Delta$ lies strictly above `0` (two-sided $p < 0.05$).
3. **Per-Suite Exact/Chi-Square McNemar Test:** Uses discordant pairs $(n_{10}, n_{01})$ on each suite.
4. **Arena-Style Rank Ranges:** For each model $A$:
   - $\text{rank\_min}(A) = 1 + \#\{B : B \text{ statistically beats } A\}$
   - $\text{rank\_max}(A) = M - \#\{B : A \text{ statistically beats } B\}$
   Displayed on the leaderboard as `#1–2`, `#3–5`, etc.—completely eliminating noisy false-precision rankings without leaking a single private test case.

---

## 5. Standardized Latency & Cost Protocol

1. **Fixed Single-Region Cloud Harness (`us-east-1`):**
   - Runs a 100-case stratified probe (`60 single-question`, `25 multi-question`, `15 long-context`) **twice** per model:
     - `latency_c1`: 1 request in flight (interactive / agentic single-call latency), after 5 warmup calls.
     - `latency_c8`: 8 requests in flight (throughput / batch latency).
   - Reports `p50`, `p95`, `p99`, and `timeout_rate`.
   - Scheduled monthly refresh for all live API models so no model ever has stale or `null` latency.
2. **Local Hardware Track:**
   - Standardized profiles: `gpu_a100_80gb` (vLLM / SGLang), `apple_m_series` (llama.cpp Q8_0), `cpu_4vcpu` (small encoders & ≤3B GGUFs). Charted in their own dedicated local-latency section.
3. **Cost Transparency:**
   - Always reports `usd_per_1k_calls`, `avg_input_tokens`, and `cost_basis` (`billed` vs `list_price` vs `local`).
