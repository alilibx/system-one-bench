"""Private Vault manager for System One Bench v2.

Handles:
  1. Loading & validating private/dev JSONL splits (`validate`)
  2. Cryptographic commitments into public `v2/data.lock.json` (`lock`, `verify`)
     — commits exact SHA-256 hashes of every split, suite, case, label, and image byte
       WITHOUT exposing any private text or labels.
  3. Deterministic generation of `robustness_order` permuted twins (`permute`)
  4. Optional at-rest encryption/decryption wrappers using `age` (`encrypt`, `decrypt`)

Usage:
  python3 -m v2.vault validate --vault /path/to/s1bench-private
  python3 -m v2.vault lock --vault /path/to/s1bench-private --out v2/data.lock.json
  python3 -m v2.vault verify --vault /path/to/s1bench-private --lock v2/data.lock.json --split eval
  python3 -m v2.vault permute --input eval_core.jsonl --out robustness_order.jsonl --limit 300 --seed 42
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from v2 import V2_SCHEMA_VERSION
from v2.schema import VALID_SPLITS, iter_media_refs, question_options, validate_dataset


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: str) -> list[dict[str, Any]]:
    cases = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                cases.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
    return cases


def load_vault_cases(vault_dir: str, split: str | None = None) -> list[dict[str, Any]]:
    """Load cases from either `<vault_dir>/splits/<split>/*.jsonl` or `<vault_dir>/*.jsonl`."""
    splits_dir = os.path.join(vault_dir, "splits")
    paths: list[str] = []
    if os.path.isdir(splits_dir):
        target_splits = [split] if split else list(VALID_SPLITS)
        for sp in target_splits:
            sp_dir = os.path.join(splits_dir, sp)
            if os.path.isdir(sp_dir):
                paths.extend(sorted(glob.glob(os.path.join(sp_dir, "*.jsonl"))))
    else:
        paths = sorted(glob.glob(os.path.join(vault_dir, "*.jsonl")))

    cases: list[dict[str, Any]] = []
    for p in paths:
        cases.extend(load_jsonl(p))
    if split is not None:
        cases = [c for c in cases if c.get("split") == split]
    return cases


def _suite_hash(suite_cases: list[dict[str, Any]], vault_root: str) -> dict[str, Any]:
    """Deterministic SHA-256 over canonical JSON of cases sorted by id plus referenced image bytes."""
    h = hashlib.sha256()
    n_questions = 0
    for c in sorted(suite_cases, key=lambda x: x["id"]):
        canon = json.dumps(c, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        h.update(canon + b"\n")
        n_questions += len(c.get("questions", {}))
        for kind, rel in list(iter_media_refs(c.get("state"))) + list(iter_media_refs(c.get("questions"))):
            full = os.path.join(vault_root, rel) if not os.path.isabs(rel) else rel
            asset_hash = file_sha256(full) if os.path.exists(full) else "missing"
            h.update(f"{kind.upper()} {rel} {asset_hash}\n".encode("utf-8"))
    return {"n_cases": len(suite_cases), "n_questions": n_questions, "sha256": h.hexdigest()}


def fingerprint_vault(cases: list[dict[str, Any]], vault_root: str) -> dict[str, Any]:
    """Compute public cryptographic lock structure for all splits present in `cases`."""
    by_split_suite: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for c in cases:
        by_split_suite[c["split"]][c["suite"]].append(c)

    splits_out: dict[str, Any] = {}
    for sp in sorted(by_split_suite):
        suites_out = {s: _suite_hash(cs, vault_root) for s, cs in sorted(by_split_suite[sp].items())}
        total_h = hashlib.sha256(
            "".join(f"{s} {v['sha256']}\n" for s, v in sorted(suites_out.items())).encode("utf-8")
        ).hexdigest()
        splits_out[sp] = {
            "sha256": total_h,
            "n_cases": sum(v["n_cases"] for v in suites_out.values()),
            "n_questions": sum(v["n_questions"] for v in suites_out.values()),
            "suites": suites_out,
        }

    return {
        "schema_version": V2_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "splits": splits_out,
    }


def verify_against_lock(
    cases: list[dict[str, Any]],
    vault_root: str,
    lock_path: str,
    split: str | None = None,
    suites: set[str] | None = None,
) -> list[str]:
    """Compare loaded cases against a committed `v2/data.lock.json`. Empty list means exact match."""
    with open(lock_path, encoding="utf-8") as f:
        lock = json.load(f)
    got = fingerprint_vault(cases, vault_root)["splits"]
    problems: list[str] = []

    target_splits = [split] if split else sorted(lock.get("splits", {}))
    for sp in target_splits:
        want_sp = lock.get("splits", {}).get(sp)
        if want_sp is None:
            problems.append(f"split '{sp}' is not committed in {lock_path}")
            continue
        got_sp = got.get(sp)
        if got_sp is None:
            problems.append(f"split '{sp}' missing from vault")
            continue
        target_suites = sorted(suites) if suites else sorted(want_sp["suites"])
        for s in target_suites:
            want = want_sp["suites"].get(s)
            if want is None:
                problems.append(f"{sp}/{s}: not a frozen suite in {lock_path}")
            elif s not in got_sp["suites"]:
                problems.append(f"{sp}/{s}: missing from vault")
            elif got_sp["suites"][s] != want:
                g = got_sp["suites"][s]
                problems.append(
                    f"{sp}/{s}: got {g['n_cases']} cases ({g['sha256'][:12]}), "
                    f"locked {want['n_cases']} cases ({want['sha256'][:12]})"
                )
    return problems


def _derange(keys: list[str], rng: random.Random) -> list[str]:
    """Return a deterministic permutation guaranteed to differ from `keys` (true derangement when len <= 10)."""
    n = len(keys)
    if n < 2:
        return list(keys)
    perm = list(keys)
    if n <= 10:
        for _ in range(100):
            rng.shuffle(perm)
            if all(a != b for a, b in zip(keys, perm)):
                return perm
        return keys[1:] + keys[:1]
    for _ in range(20):
        rng.shuffle(perm)
        if perm != keys:
            return perm
    return keys[1:] + keys[:1]


def generate_order_permutations(
    base_cases: list[dict[str, Any]],
    limit: int = 300,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically generate `robustness_order` twins for single- or multi-question choice cases."""
    rng = random.Random(seed)
    eligible: list[tuple[dict[str, Any], str]] = []
    for c in sorted(base_cases, key=lambda x: x["id"]):
        if c.get("suite") in ("robustness_order", "robustness_contrast"):
            continue
        for qid, q in sorted(c.get("questions", {}).items()):
            if q.get("type") == "choice" and len(question_options(q)) >= 2:
                eligible.append((c, qid))
                break  # at most one choice question per base case for clean 1-to-1 pairing

    rng.shuffle(eligible)
    out: list[dict[str, Any]] = []
    for base, qid in eligible[:limit]:
        q = base["questions"][qid]
        orig_keys = question_options(q)
        new_keys = _derange(orig_keys, rng)
        if isinstance(q["criteria"], dict):
            new_criteria: Any = {k: q["criteria"][k] for k in new_keys}
        else:
            new_criteria = list(new_keys)

        new_q = {**q, "criteria": new_criteria}
        orig_g = base["gold"][qid]
        new_g = dict(orig_g)
        if orig_g.get("dist") is not None:
            prob_map = dict(zip(orig_keys, orig_g["dist"]))
            new_g["dist"] = [prob_map[k] for k in new_keys]

        out.append({
            "id": f"perm__{base['id']}__{qid}",
            "suite": "robustness_order",
            "split": base["split"],
            "perm_of": base["id"],
            "perm_qid": qid,
            "source_suite": base["suite"],
            "lang": base.get("lang"),
            "state": base["state"],
            "questions": {qid: new_q},
            "gold": {qid: new_g},
        })
    return out


def encrypt_vault(vault_dir: str, out_file: str, recipient: str) -> None:
    """Create a deterministic tar.gz of `vault_dir` and encrypt it with `age`."""
    if not shutil.which("age"):
        raise RuntimeError("`age` binary not found in PATH. Install with `brew install age`.")
    tmp_tar = out_file + ".tmp.tar.gz"
    try:
        with tarfile.open(tmp_tar, "w:gz") as tar:
            tar.add(vault_dir, arcname=os.path.basename(os.path.abspath(vault_dir)))
        subprocess.run(["age", "-r", recipient, "-o", out_file, tmp_tar], check=True)
    finally:
        if os.path.exists(tmp_tar):
            os.remove(tmp_tar)


def decrypt_vault(enc_file: str, dest_dir: str, identity: str) -> None:
    """Decrypt an `age`-encrypted vault archive into `dest_dir`."""
    if not shutil.which("age"):
        raise RuntimeError("`age` binary not found in PATH. Install with `brew install age`.")
    tmp_tar = enc_file + ".tmp.tar.gz"
    try:
        subprocess.run(["age", "-d", "-i", identity, "-o", tmp_tar, enc_file], check=True)
        os.makedirs(dest_dir, exist_ok=True)
        with tarfile.open(tmp_tar, "r:gz") as tar:
            tar.extractall(dest_dir, filter="data")
    finally:
        if os.path.exists(tmp_tar):
            os.remove(tmp_tar)


def main() -> None:
    ap = argparse.ArgumentParser(description="System One Bench v2 Private Vault manager")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate schema, pairs, permutations, and cross-split isolation")
    p_val.add_argument("--vault", required=True)
    p_val.add_argument("--split", choices=VALID_SPLITS)
    p_val.add_argument("--skip-images", action="store_true")

    p_lock = sub.add_parser("lock", help="Freeze vault SHA-256 hashes into public data.lock.json")
    p_lock.add_argument("--vault", required=True)
    p_lock.add_argument("--out", default="v2/data.lock.json")
    p_lock.add_argument("--skip-images", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify vault against committed data.lock.json")
    p_ver.add_argument("--vault", required=True)
    p_ver.add_argument("--lock", default="v2/data.lock.json")
    p_ver.add_argument("--split", choices=VALID_SPLITS)

    p_perm = sub.add_parser("permute", help="Generate deterministic robustness_order twin cases")
    p_perm.add_argument("--input", required=True, nargs="+", help="Input JSONL file(s)")
    p_perm.add_argument("--out", required=True, help="Output JSONL file")
    p_perm.add_argument("--limit", type=int, default=300)
    p_perm.add_argument("--seed", type=int, default=42)

    p_enc = sub.add_parser("encrypt", help="Encrypt private vault archive with age")
    p_enc.add_argument("--vault", required=True)
    p_enc.add_argument("--out", required=True)
    p_enc.add_argument("--recipient", required=True, help="age public key (age1...)")

    p_dec = sub.add_parser("decrypt", help="Decrypt private vault archive with age")
    p_dec.add_argument("--archive", required=True)
    p_dec.add_argument("--dest", required=True)
    p_dec.add_argument("--identity", required=True, help="Path to age secret key file")

    a = ap.parse_args()

    if a.cmd == "validate":
        cases = load_vault_cases(a.vault, split=a.split)
        errs = validate_dataset(cases, vault_root=a.vault, check_images=not a.skip_images)
        if errs:
            print(f"FAILED: {len(errs)} validation error(s):", file=sys.stderr)
            for e in errs[:50]:
                print("  -", e, file=sys.stderr)
            sys.exit(1)
        print(f"OK: {len(cases)} cases validated cleanly.")

    elif a.cmd == "lock":
        cases = load_vault_cases(a.vault)
        errs = validate_dataset(cases, vault_root=a.vault, check_images=not a.skip_images)
        if errs:
            print(f"Refusing to lock invalid vault ({len(errs)} errors). Run `validate` first.", file=sys.stderr)
            sys.exit(1)
        lock = fingerprint_vault(cases, a.vault)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(lock, f, indent=2, sort_keys=False)
            f.write("\n")
        for sp, info in lock["splits"].items():
            print(f"locked split={sp}: {info['n_cases']} cases, {info['n_questions']} questions, sha256={info['sha256'][:12]}")

    elif a.cmd == "verify":
        cases = load_vault_cases(a.vault, split=a.split)
        problems = verify_against_lock(cases, a.vault, a.lock, split=a.split)
        if problems:
            print("MISMATCH against lock:", file=sys.stderr)
            for p in problems:
                print("  -", p, file=sys.stderr)
            sys.exit(1)
        print(f"OK: vault matches {a.lock} ({len(cases)} cases verified).")

    elif a.cmd == "permute":
        base: list[dict[str, Any]] = []
        for path in a.input:
            base.extend(load_jsonl(path))
        twins = generate_order_permutations(base, limit=a.limit, seed=a.seed)
        with open(a.out, "w", encoding="utf-8") as f:
            for c in twins:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"wrote {len(twins)} permuted robustness_order cases to {a.out}")

    elif a.cmd == "encrypt":
        encrypt_vault(a.vault, a.out, a.recipient)
        print(f"encrypted {a.vault} -> {a.out}")

    elif a.cmd == "decrypt":
        decrypt_vault(a.archive, a.dest, a.identity)
        print(f"decrypted {a.archive} -> {a.dest}")


if __name__ == "__main__":
    main()
