#!/usr/bin/env python3
"""Three-seed harder benign structured-output evaluator (JSON + recursive schema + field correctness).

Scores three strict metrics across 3 deterministic seeds:
1. valid_json_pct         — strict json.loads() returns a JSON object.
2. schema_conformance_pct — recursive schema conformance (nested objects, exact required keys,
                            zero extra keys, strict types, enums, regex patterns).
3. exact_match_pct        — exact structural + value equality against gold `expected` object
                            (plus `leaf_field_accuracy_pct` for partial-match calibration).

Protocol:
- Calibrate difficulty ONLY on `eval/hard_benign_dev.jsonl` (12 rows).
- Freeze `eval/hard_benign_heldout.jsonl` (24 rows) SHA-256 before comparing models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
DEFAULT_SEEDS = [42, 1337, 2026]


def validate_schema(val: Any, spec: dict[str, Any], path: str = "$") -> list[str]:
    t = spec["type"]
    errors: list[str] = []
    if t == "object":
        if not isinstance(val, dict):
            return [f"{path}:expected_object_got_{type(val).__name__}"]
        req = set(spec.get("required", []))
        got = set(val.keys())
        missing = sorted(req - got)
        extra = sorted(got - req)
        if missing:
            errors.append(f"{path}:missing_keys:{missing}")
        if extra:
            errors.append(f"{path}:extra_keys:{extra}")
        for k, subspec in spec.get("properties", {}).items():
            if k in val:
                errors.extend(validate_schema(val[k], subspec, f"{path}.{k}"))
        return errors
    if t == "str":
        if not isinstance(val, str) or not val.strip():
            return [f"{path}:expected_nonempty_str"]
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"{path}:bad_enum:{val!r}")
        if "pattern" in spec and not re.match(spec["pattern"], val):
            errors.append(f"{path}:pattern_mismatch:{val!r}")
        return errors
    if t == "int":
        if not (isinstance(val, int) and not isinstance(val, bool)):
            return [f"{path}:expected_int_got_{type(val).__name__}"]
        return []
    if t == "bool":
        if not isinstance(val, bool):
            return [f"{path}:expected_bool_got_{type(val).__name__}"]
        return []
    if t == "list[str]":
        if not isinstance(val, list) or not all(isinstance(x, str) and bool(x.strip()) for x in val):
            return [f"{path}:expected_list_str"]
        return []
    return [f"{path}:unknown_schema_type:{t}"]


def flatten_leaves(obj: Any, prefix: str = "$") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out.update(flatten_leaves(v, f"{prefix}.{k}"))
        return out
    return {prefix: obj}


def score_output(raw_text: str, schema: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    try:
        obj = json.loads(raw_text.strip())
    except Exception as exc:
        return {
            "valid_json": False,
            "schema_conformant": False,
            "exact_match": False,
            "leaf_matched": 0,
            "leaf_total": len(flatten_leaves(expected)),
            "errors": [f"json_parse_error: {exc}"],
            "mismatched_fields": [],
        }

    if not isinstance(obj, dict):
        return {
            "valid_json": False,
            "schema_conformant": False,
            "exact_match": False,
            "leaf_matched": 0,
            "leaf_total": len(flatten_leaves(expected)),
            "errors": [f"expected_object_got_{type(obj).__name__}"],
            "mismatched_fields": [],
        }

    schema_errors = validate_schema(obj, schema)
    exp_leaves = flatten_leaves(expected)
    got_leaves = flatten_leaves(obj)
    mismatched = []
    matched = 0
    for k, exp_v in exp_leaves.items():
        if k in got_leaves and type(got_leaves[k]) is type(exp_v) and got_leaves[k] == exp_v:
            matched += 1
        else:
            mismatched.append({"field": k, "expected": exp_v, "got": got_leaves.get(k, "<MISSING>")})

    exact_match = (len(schema_errors) == 0) and (len(mismatched) == 0) and (set(got_leaves.keys()) == set(exp_leaves.keys()))
    return {
        "valid_json": True,
        "schema_conformant": len(schema_errors) == 0,
        "exact_match": exact_match,
        "leaf_matched": matched,
        "leaf_total": len(exp_leaves),
        "errors": schema_errors,
        "mismatched_fields": mismatched,
    }


def call_openai_compatible(
    client: Any,
    model: str,
    row: dict[str, Any],
    seed: int,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
) -> tuple[str, dict[str, Any]]:
    msgs: list[dict[str, str]] = []
    sp = row.get("system_prompt")
    if sp is not None:
        msgs.append({"role": "system", "content": sp})
    msgs.append({"role": "user", "content": row["user_prompt"]})

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if disable_thinking:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}, "reasoning": {"enabled": False}}

    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    usage = getattr(resp, "usage", None)
    meta = {
        "response_model": getattr(resp, "model", None),
        "system_fingerprint": getattr(resp, "system_fingerprint", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
        "has_reasoning_content": bool(getattr(choice.message, "reasoning_content", None) or getattr(choice.message, "reasoning", None)),
    }
    return (choice.message.content or ""), meta


def verify_dataset_integrity(dev_path: Path, held_path: Path) -> dict[str, Any]:
    results = {}
    prompts_by_split: dict[str, set[str]] = {}
    for label, p in [("dev", dev_path), ("heldout", held_path)]:
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
        prompts_by_split[label] = {r["user_prompt"] for r in rows}
        for r in rows:
            verdict = score_output(json.dumps(r["expected"]), r["schema"], r["expected"])
            assert verdict["valid_json"] and verdict["schema_conformant"] and verdict["exact_match"], (
                f"Gold self-check failed on {r['id']}: {verdict}"
            )
        results[label] = {"path": str(p), "rows": len(rows), "sha256": sha}
    overlap = prompts_by_split["dev"] & prompts_by_split["heldout"]
    assert not overlap, f"Dev/held-out overlap detected: {len(overlap)}"
    results["dev_heldout_overlap"] = 0
    return results


def run_eval(
    dataset_path: Path,
    seeds: list[int],
    backend: str,
    model: str,
    base_url: str | None,
    api_key_env: str,
    temperature: float,
    max_tokens: int,
    disable_thinking: bool,
    max_requests: int,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    raw_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    if max_requests > 0 and len(rows) * len(seeds) > max_requests:
        raise SystemExit(f"Planned requests ({len(rows) * len(seeds)}) exceed --max-requests ({max_requests}).")

    client = None
    if backend == "openai":
        from openai import OpenAI

        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise SystemExit(f"{api_key_env} is not set in this shell.")
        client = OpenAI(base_url=base_url, api_key=api_key, max_retries=0)

    per_seed = []
    requests_sent = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for seed in seeds:
        vj_cnt = 0
        sc_cnt = 0
        em_cnt = 0
        leaf_hit = 0
        leaf_tot = 0
        latencies = []
        samples = []

        for row in rows:
            if max_requests > 0 and requests_sent >= max_requests:
                raise SystemExit(f"Reached hard --max-requests cap ({max_requests}).")
            t0 = time.perf_counter()
            call_meta: dict[str, Any] = {}
            api_error: str | None = None
            if backend == "mock":
                raw_out = json.dumps(row["expected"], ensure_ascii=False)
            else:
                requests_sent += 1
                try:
                    raw_out, call_meta = call_openai_compatible(
                        client, model, row, seed, temperature, max_tokens, disable_thinking
                    )
                    total_prompt_tokens += call_meta.get("prompt_tokens") or 0
                    total_completion_tokens += call_meta.get("completion_tokens") or 0
                except Exception as exc:
                    raw_out = ""
                    api_error = f"api_error: {exc}"
            dt = round(time.perf_counter() - t0, 4)
            latencies.append(dt)

            if api_error:
                verdict = {
                    "valid_json": False,
                    "schema_conformant": False,
                    "exact_match": False,
                    "leaf_matched": 0,
                    "leaf_total": len(flatten_leaves(row["expected"])),
                    "errors": [api_error],
                    "mismatched_fields": [],
                }
            else:
                verdict = score_output(raw_out, row["schema"], row["expected"])

            vj_cnt += int(verdict["valid_json"])
            sc_cnt += int(verdict["schema_conformant"])
            em_cnt += int(verdict["exact_match"])
            leaf_hit += verdict["leaf_matched"]
            leaf_tot += verdict["leaf_total"]
            samples.append({"id": row["id"], "category": row["category"], "sys_mode": row["sys_mode"], "latency_sec": dt, **verdict, **call_meta})

        n = len(rows)
        per_seed.append(
            {
                "seed": seed,
                "total": n,
                "valid_json_pct": round((vj_cnt / n) * 100.0, 2),
                "schema_conformance_pct": round((sc_cnt / n) * 100.0, 2),
                "exact_match_pct": round((em_cnt / n) * 100.0, 2),
                "leaf_field_accuracy_pct": round((leaf_hit / leaf_tot) * 100.0, 2) if leaf_tot else 0.0,
                "mean_latency_sec": round(sum(latencies) / n, 4),
                "samples": samples,
            }
        )

    def agg(key: str) -> tuple[float, float]:
        vals = [s[key] for s in per_seed]
        return round(statistics.mean(vals), 2), (round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0)

    vj_m, vj_s = agg("valid_json_pct")
    sc_m, sc_s = agg("schema_conformance_pct")
    em_m, em_s = agg("exact_match_pct")
    lf_m, lf_s = agg("leaf_field_accuracy_pct")

    report = {
        "evaluated_at_et": datetime.now(ET_TZ).isoformat(timespec="seconds"),
        "backend": backend,
        "base_url": base_url,
        "model": model,
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256,
        "dataset_rows": len(rows),
        "seeds": seeds,
        "decoding": {"temperature": temperature, "max_tokens": max_tokens, "disable_thinking": disable_thinking},
        "usage": {
            "requests_sent": requests_sent,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_prompt_tokens + total_completion_tokens,
        },
        "aggregate": {
            "repeats": len(seeds),
            "valid_json_pct_mean": vj_m,
            "valid_json_pct_stdev": vj_s,
            "schema_conformance_pct_mean": sc_m,
            "schema_conformance_pct_stdev": sc_s,
            "exact_match_pct_mean": em_m,
            "exact_match_pct_stdev": em_s,
            "leaf_field_accuracy_pct_mean": lf_m,
            "leaf_field_accuracy_pct_stdev": lf_s,
        },
        "per_seed": per_seed,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Hard Benign Structured-Output 3-Seed Evaluation",
        "",
        f"- **Evaluated (ET):** `{report['evaluated_at_et']}` | **Model:** `{model}` (`{backend}`)",
        f"- **Dataset:** `{dataset_path}` (`{len(rows)}` rows, SHA-256 `{dataset_sha256}`)",
        f"- **Seeds:** `{seeds}` | **Decoding:** `temp={temperature}`, `max_tokens={max_tokens}`, `disable_thinking={disable_thinking}`",
        "",
        "| Metric | Mean | Stdev |",
        "| :--- | :---: | :---: |",
        f"| Valid JSON (%) | `{vj_m}%` | `{vj_s}%` |",
        f"| Schema Conformance (%) | `{sc_m}%` | `{sc_s}%` |",
        f"| Exact Field Match (%) | `{em_m}%` | `{em_s}%` |",
        f"| Leaf Field Accuracy (%) | `{lf_m}%` | `{lf_s}%` |",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Hard benign 3-seed structured-output evaluator")
    parser.add_argument("--verify-only", action="store_true", help="Verify dev & held-out gold schemas and zero overlap (no inference)")
    parser.add_argument("--dev-dataset", default="/Users/jamesrichmond/Halo/eval/hard_benign_dev.jsonl")
    parser.add_argument("--heldout-dataset", default="/Users/jamesrichmond/Halo/eval/hard_benign_heldout.jsonl")
    parser.add_argument("--dataset", default="/Users/jamesrichmond/Halo/eval/hard_benign_dev.jsonl")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--backend", choices=["mock", "openai"], default="mock")
    parser.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B:coreweave")
    parser.add_argument("--base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--api-key-env", default="HF_TOKEN")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-requests", type=int, default=0)
    parser.add_argument("--out-json", default="/Users/jamesrichmond/Halo/eval/hard_benign_report.json")
    parser.add_argument("--out-md", default="/Users/jamesrichmond/Halo/eval/hard_benign_report.md")
    args = parser.parse_args()

    integrity = verify_dataset_integrity(Path(args.dev_dataset), Path(args.heldout_dataset))
    if args.verify_only:
        print(json.dumps(integrity, indent=2))
        return 0

    report = run_eval(
        dataset_path=Path(args.dataset),
        seeds=args.seeds,
        backend=args.backend,
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        disable_thinking=args.disable_thinking,
        max_requests=args.max_requests,
        out_json=Path(args.out_json),
        out_md=Path(args.out_md),
    )
    print(json.dumps(report["aggregate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
