# System One Bench v2 (Private) — Architecture & Governance

System One Bench v2 transitions from public Hugging Face test splits (`v1`, archived as `v1-public`) to a **private, contamination-resistant, production-grade benchmark** for System One decision models.

**Design principle: _Open Spec, Private Vault_.**
Every rule, metric, scorer line, cryptographic lock hash, statistical significance matrix, and a representative Public Dev Set are completely open. Only the private evaluation cases, canary holdout cases, private images, and raw per-case prediction logs stay inside the Private Vault.

---

## 1. Repository & Vault Split

```text
PUBLIC REPO (alilibx/system-one-bench)           PRIVATE VAULT (alilibx/s1bench-private, private repo + age backup)
├── docs/v2/                                     ├── manifest.json            # Vault version, creation dates, IAA stats
│   ├── architecture.md                          ├── splits/
│   ├── suites-spec.md                           │   ├── eval/                # Frozen private evaluation cases (*.jsonl)
│   └── metrics-spec.md                          │   └── canary/              # Quarterly leak-detection holdout (*.jsonl)
├── v2/                                          ├── images/                  # Private UI screenshots, docs, receipts, diffs
│   ├── schema.py          (open spec/validator) ├── annotations/             # Raw blind annotator logs & adjudication records
│   ├── vault.py           (lock/verify/permute) ├── runs/                    # Raw per-case preds_<model>.jsonl + latency logs
│   ├── runner.py          (ZDR-enforced runner) │   ├── eval/<run_id>/
│   ├── scorer.py          (metrics + bootstrap) │   └── canary/<run_id>/
│   ├── annotate.py        (IAA / QA pipeline)   └── audit/                   # Signed run manifests (ZDR proof, timestamps)
│   ├── data.lock.json     (PUBLIC SHA-256 lock)
│   ├── dev_samples/       (PUBLIC dev split)
│   ├── results_v2.json    (PUBLIC aggregates)
│   └── significance.json  (PUBLIC paired stats)
└── site/                  (v1 archive + v2 live)
```

### Why this split works
1. **Tamper-evident commitments without leakage:** Before any v2 model is evaluated, `python3 -m v2.vault lock --vault <vault_dir> --out v2/data.lock.json` commits the exact SHA-256 hash of every private suite, split, case, gold label, and image byte into the **public** repository. Nobody—not even the maintainer—can silently swap cases or cherry-pick examples after seeing a model's score without visibly breaking the published hash.
2. **Public Dev Set (~10% size, separate from `eval`):** Built with the exact same rubrics, schemas, and human QA as `eval`, committed openly in `v2/dev_samples/`. Model makers use it to verify API formatting and edge cases; researchers inspect it to verify task quality and difficulty. Dev scores **never** appear on the leaderboard.
3. **Zero raw-case leakage in public outputs:** Only suite-level aggregates (`v2/results_v2.json`) and pairwise statistical summaries (`v2/significance.json`) leave the vault. Per-case correctness vectors stay private.

---

## 2. Three-Tier Split Strategy (`dev` / `eval` / `canary`)

| Split | Visibility | Purpose | Run Cadence | Rotation Policy |
|---|---|---|---|---|
| **`dev`** | Public (`v2/dev_samples/`) | Integration check, public quality inspection, schema examples | Anytime, anyone | Frozen per major version |
| **`eval`** | Private Vault | Official leaderboard scores, paired significance, Pareto charts | Every model release | Frozen for `v2.x`; 20–30% refreshed on major versions (`v3.0`) |
| **`canary`** | Private Vault (restricted) | Detects silent API-side training on `eval` traffic | Quarterly / suspicious jumps | Never sent on routine runs; separate canary strings |

### Leak Detection Protocol
Every `eval` and `canary` case carries a unique, deterministic but non-obvious internal tracking ID and subtle natural-language canary phrases (never visible as boilerplate markers that models could filter out).
- If a model's `eval` score jumps significantly above its `canary` score on the same task distribution (paired gap > 2.5 SE and > 5 points) without an architectural explanation, it triggers a **Contamination Review** and is documented transparently in the model's audit note.

---

## 3. Zero-Data-Retention (ZDR) & Provider Policy

Sending private benchmark cases through free tiers or training-enabled APIs contaminates the vault immediately. `v2/runner.py` enforces ZDR **in code**:

1. **Hard block on `eval` and `canary` without ZDR verification:**
   - The runner refuses to send `eval` or `canary` cases unless `--zdr-policy` is explicitly satisfied for the target provider.
   - **OpenRouter:** Automatically injects `"provider": {"data_collection": "deny"}` into the request body and rejects `:free` model slugs on private splits.
   - **Direct vendor APIs (Google, Fastino, Celeris, meraGPT, OpenAI, etc.):** Requires a verified paid/enterprise non-training tier (`--zdr-verified <attestation>` logged in the run manifest). If a vendor refuses zero-retention or non-training terms, their model is **not run on the private vault** and is listed under `Excluded (no ZDR guarantee)` rather than risking the benchmark.
   - **Local / Self-hosted open weights:** Inherently ZDR (`zdr_mode = "local_weights"`), run on dedicated isolated GPUs/CPUs with pinned Hugging Face commit SHAs.
2. **No raw-case feedback to makers:**
   - Pre-publication review with model makers (to catch runner bugs or schema mismatches) shares **only** aggregate metrics, failure-code counts (e.g., `HTTP 422: max options exceeded`), and public `dev` examples reproducing the issue—never private `eval` prompts or answers.
3. **Vault Encryption at Rest:**
   - The private vault supports `age` encryption (`v2/vault.py encrypt` / `decrypt`) for off-machine backups and CI-free local execution. Private cases are **never** stored in GitHub Actions artifacts or third-party cloud logs.

---

## 4. Human-in-the-Loop Data Construction Pipeline

To avoid **single-model synthetic bias** (where generating gold labels with Model X silently inflates Model X's family on the leaderboard), every private case passes a 5-stage pipeline:

```text
Stage 1: Scenario Sourcing & Multi-Family Drafting
   - Real-world inspired specs (support, finance, ops, UI, Arabic dialects, agent logs)
   - Drafted by humans and/or multiple distinct model families (never one family alone)
   - Zero verbatim scraping of public HF benchmark datasets
         │
         ▼
Stage 2: Structural & Programmatic Verification (`v2/vault.py validate`)
   - Schema checks, JSON validity, image size/EXIF/bytes bounds, deduplication
   - Exact pair integrity for counterfactuals & deterministic option permutations
         │
         ▼
Stage 3: Blind Dual Human Annotation (`v2/annotate.py`)
   - Every crisp case labeled independently by >= 2 trained human annotators
   - Ambiguity/calibration suite labeled by 5–7 annotators to form true soft gold distributions
   - Gate: Cohen's κ >= 0.80 (or Krippendorff's α >= 0.80) per suite; disagreements go to adjudication
   - Unresolvable disagreements are either discarded or routed to `calibration_ambiguity`
         │
         ▼
Stage 4: Difficulty Calibration & Pilot
   - Pilot on 3–4 diverse models + 1 small baseline (e.g., 1B–4B) + 1 plain chat LLM
   - Target top-model accuracy: 65%–78% (eliminates ceiling saturation!)
   - Cases solved at >98% confidence by every weak baseline are pruned (except a small calibration anchor share)
         │
         ▼
Stage 5: Cryptographic Freeze & Human Baseline Lock
   - Compute human accuracy on a blind 200-case audit sample per suite
   - Freeze `v2/data.lock.json` publicly before any official leaderboard run
```

---

## 5. Archiving v1 and Operating v2

### Clean v1 → v2 Transition
- **Archive `v1` cleanly:** Keep `v1` accessible at `/v1/` (or a `v1 (Public Archive)` toggle in the IDE Explorer) as a permanent, frozen historical reference (`v1.17.x`). Never mix v1 and v2 scores in the same index.
- **v2 Versioning Rules:**
  - **MAJOR (`v2.0.0`, `v3.0.0`):** Any change to `eval` cases, labels, prompts, images, or scoring formulas. Requires a new `v2/data.lock.json` and rerunning active models.
  - **MINOR (`v2.1.0`):** Adding new models, a new independent track, or site improvements without touching existing suite hashes.
  - **PATCH (`v2.1.1`):** Typo, UI, or tooling fixes that change zero scores.

### Mandatory Audit Trail Per Run
Every model scored into `v2/results_v2.json` carries a structured `audit` block:
- `vault_sha256`: Must match `v2/data.lock.json` (`eval` split).
- `run_date`: ISO-8601 UTC timestamp.
- `model_id` & `revision`: Exact API snapshot ID or Hugging Face git commit SHA.
- `endpoint` & `zdr_mode`: e.g. `openrouter_zdr`, `vendor_paid_no_train`, `local_vllm`.
- `runner_version` & `scorer_version`: Exact git commit of `system-one-bench`.
- `latency_env`: Fixed region + machine profile (`us-east-1_c1`, `us-east-1_c8`, or `local_a100_80gb`).

### Neutrality & Conflict-of-Interest Policy
Publish a permanent `TRUST.md` / `#governance` section on the site stating:
1. Any financial, employment, advisory, or compute-sponsorship ties between maintainers and any model maker (explicitly stating *"None"* when none exist).
2. Funding source for API credits and annotation.
3. Exact rules for model inclusion, retirement, and correction notices.
