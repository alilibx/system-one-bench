# LinkedIn Launch Post — System One Bench v2.0 (Private)

**Recommended media attachment:** `site/media/system-one-v2.mp4` (16s 1280×720 editorial launch reel) or `site/og.png`

---

Public benchmarks for decision models are breaking.

In System One Bench v1, 19 of 22 datasets were statistical ties for 1st place, our top 10 models sat within 2.4 points, and our outlier detector flagged 13 scores that looked suspiciously in-domain on public Hugging Face splits.

So today we are launching **System One Bench v2.0 — Private** at https://systemonebench.dev/

Here is what changed, and what we found across **18 models** (16 dedicated System One decision models + 2 plain chat LLM baselines) on **1,315 sealed private cases (3,360 decisions)** across **17 new suites**:

**1. Open Spec, Private Vault**
Every line of scoring code, every schema rule, 19 public dev samples, and the pre-run SHA-256 hashes (`eval` locked at `sha256:80bb0791faeb`) live in the public repo. The actual evaluation cases, quarterly `canary` holdout (204 cases), and raw per-case predictions stay sealed in a private vault—and every API call enforces Zero Data Retention (`data_collection: "deny"`, zero `:free` tiers).

**2. System One models crush "just prompt a chat LLM for JSON"**
We ran `GPT-4o mini` and `GPT-4.1 mini` in JSON mode on the exact same frozen cases:
- **Accuracy:** Top decision models (`d1-ultra` 94.0, `Fastino GLiDE` 93.6, `d1.2-ultra` 93.5, `d1.3-ultra` 93.5, `Drex Max` 93.1, `Microsoft-Decision-1` 93.0) beat `GPT-4o mini` (77.4) by +16 points.
- **Calibration / Prob Skill:** Top decision models hit **81–85 Probabilistic Skill** (`Jev 1.14` achieves **0.9% ECE**; `d1.2-ultra` **1.4% ECE**). `GPT-4o mini` scored **-8.1**—worse than uniform guessing because of overconfident probabilities.
- **Speed & Cost:** **6×–8× faster** (301–498 ms median sequential latency vs. 2.15–2.34 s) and **15×–70× cheaper** ($0.006–$0.037 per 1,000 calls vs. $0.184–$0.439).

**3. New production & probability-law probes exposed real quirks nobody was measuring**
- **Batch-Question Drift:** Packing the exact same question into a 16-question batch flips **8.3%** of `Decider V1.2` answers and **6.7%** of `Gemini Decision 1` answers—while `d1-ultra`, `Microsoft-Decision-1`, and `Span-02` had **0.0% flip rate**.
- **Conjunction Law Violations ($P(A \land B) \le \min(P(A), P(B))$):** `Gemini Decision 1` and `Decider V1.2` had **0.0%** violations; `GPT-6 Luna Decisions` violated the bound **17.2%** of the time.
- **Option-Order Flip Rate:** `Microsoft-Decision-1` and `Jev 1.14` had **0.0%** flips when choice options were shuffled, vs. **19.0%** on JSON-mode chat baselines.
- **Minimal-Edit Counterfactuals:** `Drex Max` hit **98.3%** paired contrast accuracy (`d1.2-ultra` and `Decider V1.2` **96.7%**).
- **Arabic Dialects & Agentic Control:** `d1.2-ultra` (96.5) and `Span-02` (96.0) led Gulf/Levantine/Egyptian/Maghrebi/Arabizi Arabic, while `d1-ultra` (94.3), `d1.3-ultra` (94.1), and `GLiDE` (94.1) led MCP tool-call gating, agent trace judging, model cascading, and PR security diffs.

**4. Honest statistics & a clean new site**
No false precision: every model gets a **5,000-resample cluster-paired bootstrap Rank Range** (e.g., `#1–8` on Core) alongside **Acc @ 80% coverage** for selective System 1 → System 2 escalation. We also completely rebuilt the site into a fast, zero-clutter editorial layout.

Next up for v2.1: Private Vision (UI states, messy docs/receipts, multi-image diffs, Box grounding) and our optional Omnimodal track (audio, multi-page PDFs, short video).

Full live v2.0 Private board, methodology, and public dev samples:
https://systemonebench.dev/#v2-private

#AI #Benchmarks #SystemOne #AIAgents #MachineLearning #Evaluation #LLM
