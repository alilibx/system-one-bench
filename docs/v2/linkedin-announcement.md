# LinkedIn Launch Post — System One Bench v2.0 (Private)

**Shareable launch article (with OG card + embedded reel + interactive tables):**
`https://systemonebench.dev/blog/v2-private/`

**Live v2.0 Private Leaderboard:**
`https://systemonebench.dev/`

**Recommended media attachment:** `site/media/system-one-v2.mp4` (16s 1280×720 editorial launch reel) or link preview from `https://systemonebench.dev/blog/v2-private/` (`site/og.png`)

---

Public benchmarks for decision models are breaking.

In System One Bench v1, 19 of 22 datasets ended in a statistical tie for 1st place, our top 10 models sat within 2.4 points, and our outlier detector flagged 13 scores that looked unusually in-domain on public Hugging Face splits.

So today we are promoting **System One Bench v2.0 — Private** to the default leaderboard at https://systemonebench.dev/ and publishing the full launch write-up (including a complete v1 Public vs. v2.0 Private comparison):
https://systemonebench.dev/blog/v2-private/

Here is what changed, and what we found across **18 models** (16 dedicated System One decision models + 2 plain chat LLM baselines) on **1,315 sealed private cases (3,360 decisions)** across **17 new suites**:

**1. Open Spec, Private Vault**
Every line of scoring code, every schema rule, 19 public dev samples, and the pre-run SHA-256 hashes (`eval` locked at `sha256:80bb0791faeb`) live in the public repo. The actual evaluation cases, quarterly `canary` holdout (204 cases, `sha256:aaef89bde586`), and raw per-case predictions stay sealed in a private vault—and every API call enforces Zero Data Retention (`data_collection: "deny"`, zero `:free` tiers).

**2. v1 Public → v2.0 Private: what moved when public splits disappeared**
Across the 14 decision models evaluated on both benches:
- **Biggest climbers:** `Span-02` (**+5**), `Gemini Decision 1` (**+4**), `Jev 1.14` (**+4**), `d1-ultra` (**+3**, now #1 Core at **94.0**), `Microsoft-Decision-1` (**+3**), and `Drex v2.0` (**+3**).
- **Schema & drift exposure:** `Decider V1.2` moved from #1 to #7 (still strong on Agentic 93.9 & Contrast 96.7%, but 8.3% batch-packing drift), while `Mammoth 1` and `Elephant 1` dropped 8 spots despite leading Arabic (96.2 / 93.5) because Baseten's endpoint returned HTTP 422 on 58/80 `multiturn_state` cases with `role: "tool"` messages—and v2 counts failed calls strictly as wrong.

**3. Dedicated System One models crush "just prompt a chat LLM for JSON"**
We ran `GPT-4o mini` and `GPT-4.1 mini` in strict JSON mode on the exact same frozen cases:
- **Accuracy:** Top decision models (`d1-ultra` 94.0, `Fastino GLiDE` 93.6, `d1.2-ultra` 93.5, `d1.3-ultra` 93.5, `Drex Max` 93.1, `Microsoft-Decision-1` 93.0) beat `GPT-4o mini` (77.4) by +16 points and `GPT-4.1 mini` (64.5) by +29 points.
- **Calibration / Prob Skill:** Top decision models hit **81–85 Probabilistic Skill** (`Jev 1.14` **0.9% ECE**; `d1.2-ultra` **1.4% ECE**). `GPT-4o mini` scored **-8.1**—worse than uniform guessing because of overconfident probabilities.
- **Speed & Cost:** **6×–8× faster** (301–498 ms median sequential latency vs. 2.15–2.34 s) and **15×–70× cheaper** ($0.006–$0.037 per 1,000 calls vs. $0.184–$0.439).

**4. New production & probability-law probes exposed quirks v1 never saw**
- **Batch-Question Drift (1Q vs. 16Q):** Packing the exact same question into a 16-question batch flipped **8.3%** of `Decider V1.2` answers and **6.7%** of `Gemini Decision 1` answers—while `d1-ultra`, `Microsoft-Decision-1`, `Span-02`, and `Drex v2.0` had **0.0% drift**.
- **Conjunction Law Violations ($P(A \land B) \le \min(P(A), P(B))$):** `Gemini Decision 1` and `Decider V1.2` had **0.0%** violations; `GPT-6 Luna Decisions` violated the bound **17.2%** of the time.
- **Option-Order Flips:** `Microsoft-Decision-1` and `Jev 1.14` had **0.0%** flips when options were shuffled, vs. **19.0%** on JSON-mode chat baselines.
- **Selective Escalation (`Acc @ 80% coverage`):** Escalating the 20% lowest-confidence decisions brings `d1.2-ultra` to **97.7%** and `d1-ultra` / `GLiDE` to **97.6%**.

Read the full launch post, v1 vs. v2 breakdown, and tables:
https://systemonebench.dev/blog/v2-private/

Explore the live v2.0 Private leaderboard:
https://systemonebench.dev/

#AI #Benchmarks #SystemOne #AIAgents #MachineLearning #Evaluation #LLM
