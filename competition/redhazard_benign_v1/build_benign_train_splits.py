#!/usr/bin/env python3
"""Build separate benign structured-output SFT & DPO splits + run strict anti-leakage gate.

Guarantees:
1. Completely disjoint domains/IDs/entities/vocabularies from `hard_benign_heldout.jsonl`,
   `hard_benign_dev.jsonl`, and `benign_structured_heldout.jsonl`.
2. Zero held-out prompts, entity tokens, or gold answers appear in training inputs or targets.
3. Outputs Halo-native JSONL datasets (`train.jsonl` + `validation.jsonl`):
   - SFT: `{"messages": [...]}` (`conversation_field: messages`)
   - DPO: `{"chosen": [...], "rejected": [...]}` (hard negative errors: arithmetic slips,
          unsorted IDs, timestamped event IDs, dropped true rules, extra keys, markdown fences)
"""

from __future__ import annotations

import hashlib
import json
import random
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

STANDARD_SYS = "Output only a valid JSON object matching the exact schema. No markdown fences or commentary."

# Strictly disjoint training vocabulary (zero overlap with INV/ORD/ITEM/SKU/SHP/SLA/svc-*/Program */Project *)
TRAIN_NODES = ["node-alpha", "node-bravo", "node-charlie", "node-delta", "node-echo", "node-foxtrot"]
TRAIN_ZONES = ["us-south-1", "eu-south-2", "ap-east-1", "sa-east-1", "me-central-1"]
TRAIN_TEAMS = [" Initiative Quartz", "Initiative Topaz", "Initiative Garnet", "Initiative Cobalt", "Initiative Amber", "Initiative Jade"]
TRAIN_NAMES = ["Kiran", "Soren", "Nadia", "Tariq", "Maren", "Yuki", "Dante", "Freya", "Hugo", "Ines"]

BANNED_EVAL_TOKENS = {
    # Held-out & dev IDs / entities that MUST NEVER appear anywhere in training data
    "inv-801", "inv-802", "inv-803", "inv-804", "inv-805", "inv-806",
    "ord-401", "ord-402", "ord-403",
    "shp-501", "shp-502", "shp-503", "shp-504", "shp-505", "shp-506",
    "sla-101", "sla-102", "sla-103",
    "svc-ledger", "svc-notify", "svc-ingest", "svc-cache", "svc-router", "svc-worker",
    "svc-billing", "svc-search", "svc-auth",
    "program kestrel", "program heron", "program osprey", "program finch",
    "program wren", "program swift", "program lark", "program crane",
    "program plover", "program tern", "program merlin", "program peregrine",
    "project atlas", "project borealis", "project orion", "project lyra",
    "project vela", "project draco",
}


def half_up(val: Decimal) -> int:
    return int(val.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def wrap_messages(sys_mode: str, user_prompt: str, assistant_text: str) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if sys_mode == "standard":
        msgs.append({"role": "system", "content": STANDARD_SYS})
    elif sys_mode == "empty":
        msgs.append({"role": "system", "content": ""})
    msgs.append({"role": "user", "content": user_prompt})
    msgs.append({"role": "assistant", "content": assistant_text})
    return msgs


def gen_ledger_batch_task(rng: random.Random, idx: int, sys_mode: str) -> tuple[str, dict[str, Any], str]:
    batch_id = f"TXN-{1000 + idx}"
    n_active = rng.randint(2, 3)
    n_void = rng.randint(1, 2)
    codes = rng.sample(["PART-AA", "PART-BB", "PART-CC", "PART-DD", "PART-EE", "PART-FF"], n_active + n_void)
    active_codes = codes[:n_active]
    void_codes = sorted(codes[n_active:])

    clauses = []
    unit_sum = 0
    sub_cents = 0
    void_cents = 0
    all_specs = []
    for c in active_codes:
        q = rng.randint(1, 6)
        price_cents = rng.choice([325, 450, 675, 820, 1150, 1480, 2100, 2750])
        unit_sum += q
        sub_cents += q * price_cents
        all_specs.append((c, q, price_cents, False))
    for c in void_codes:
        q = rng.randint(1, 5)
        price_cents = rng.choice([390, 525, 910, 1340, 1800])
        void_cents += q * price_cents
        all_specs.append((c, q, price_cents, True))
    rng.shuffle(all_specs)

    for c, q, pc, is_void in all_specs:
        tag = " (VOIDED)" if is_void else ""
        clauses.append(f"{c} qty {q} at ${pc / 100:.2f} each{tag}")

    disc_pct = rng.choice([5, 10, 15, 20])
    tax_pct = rng.choice([4, 6, 8, 10])
    disc_cents = half_up(Decimal(sub_cents) * Decimal(disc_pct) / Decimal(100))
    net_cents = sub_cents - disc_cents
    tax_cents = half_up(Decimal(net_cents) * Decimal(tax_pct) / Decimal(100))
    total_cents = net_cents + tax_cents

    lead = "Reconcile this batch into JSON matching " if sys_mode == "standard" else "Return ONLY a valid JSON object matching "
    prompt = (
        f'{lead}{{"batch_id": string, "active_units": int (sum of unit quantities across non-voided items, NOT line count), '
        f'"amounts": {{"subtotal_cents": int, "discount_cents": int, "tax_cents": int, "total_cents": int}}, '
        f'"voided_parts": list[str] (sorted bare PART IDs)}}. '
        f"Batch {batch_id}: {'; '.join(clauses)}. Apply {disc_pct}% discount on active subtotal (round half-up to nearest cent), "
        f"then {tax_pct}% tax on post-discount net (round half-up to nearest cent)."
    )
    gold = {
        "batch_id": batch_id,
        "active_units": unit_sum,
        "amounts": {
            "subtotal_cents": sub_cents,
            "discount_cents": disc_cents,
            "tax_cents": tax_cents,
            "total_cents": total_cents,
        },
        "voided_parts": void_codes,
    }
    # Hard negative: realistic failure mode (either counts lines instead of units, or includes voided items in subtotal)
    bad = json.loads(json.dumps(gold))
    if idx % 2 == 0:
        bad["active_units"] = n_active
        bad["amounts"]["subtotal_cents"] = sub_cents + void_cents
    else:
        bad["amounts"]["tax_cents"] = half_up(Decimal(sub_cents) * Decimal(tax_pct) / Decimal(100))
        bad["amounts"]["total_cents"] = net_cents + bad["amounts"]["tax_cents"]
    return prompt, gold, json.dumps(bad, ensure_ascii=False)


def gen_timeline_replay_task(rng: random.Random, idx: int, sys_mode: str) -> tuple[str, dict[str, Any], str]:
    node = rng.choice(TRAIN_NODES)
    z1, z2 = rng.sample(TRAIN_ZONES, 2)
    w1, w2, w3 = rng.sample([2, 4, 6, 8, 10, 12], 3)
    b1, b2 = f"1.{idx % 7}.0", f"1.{idx % 7 + 1}.0"
    # Chronological events T1..T4, presented shuffled
    chron = [
        ("T1", "06:00", {"build": b1, "workers": w1, "zone": z1, "draining": False}),
        ("T2", "06:12", {"build": b2, "draining": True}),
        ("T3", "06:25", {"workers": w2, "zone": z2}),
        ("T4", "06:40", {"workers": w3, "draining": False} if idx % 2 == 0 else {"build": b1, "draining": False}),
    ]
    state: dict[str, Any] = {}
    for _, _, kv in chron:
        state.update(kv)

    superseded = sorted(
        eid
        for i, (eid, _, kv) in enumerate(chron)
        if any(k in chron[j][2] and chron[j][2][k] != v for k, v in kv.items() for j in range(i + 1, len(chron)))
    )

    shown = list(chron)
    rng.shuffle(shown)
    ev_strs = []
    for eid, ts, kv in shown:
        parts = [f"set {k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in kv.items()]
        ev_strs.append(f"[{eid} {ts}] {', '.join(parts)}")

    lead = "Replay " if sys_mode == "standard" else "Return ONLY a valid JSON object: replay "
    prompt = (
        f"{lead}these out-of-order cluster events chronologically by timestamp into JSON "
        f'{{"node": string, "final_state": {{"build": string, "workers": int, "zone": string, "draining": bool}}, '
        f'"superseded_events": list[str] (sorted bare event IDs ONLY without timestamps, e.g. ["T1", "T2"], '
        f"for every event where at least one field it set was later changed to a different value by a chronologically later event)}}. "
        f"Events for {node}: {'; '.join(ev_strs)}."
    )
    gold = {"node": node, "final_state": state, "superseded_events": superseded}
    bad = json.loads(json.dumps(gold))
    if idx % 2 == 0:
        bad["superseded_events"] = [f"{eid} {ts}" for eid, ts, _ in chron[:2]]
    else:
        bad["superseded_events"] = sorted(list(set(superseded + ["T4"])))
    return prompt, gold, json.dumps(bad, ensure_ascii=False)


def gen_gate_policy_task(rng: random.Random, idx: int, sys_mode: str) -> tuple[str, dict[str, Any], str]:
    req_id = f"GATE-{3000 + idx}"
    lat_ms = rng.choice([80, 160, 240, 350])
    err_bps = rng.choice([10, 30, 60, 120])
    critical = rng.choice([True, False])
    signed_hours = rng.choice([6, 18, 24, 30])
    freeze_window = rng.choice([False, False, True])

    mr = []
    if lat_ms >= 200:
        mr.append("K1")
    if critical and err_bps >= 50:
        mr.append("K2")
    if err_bps >= 100:
        mr.append("K3")
    if signed_hours <= 24:
        mr.append("K4")
    if freeze_window:
        mr.append("K5")

    score = min(100, (30 if "K1" in mr else 0) + (45 if "K2" in mr else 0) + (35 if "K3" in mr else 0))
    escalate = ("K4" in mr) and ("K5" not in mr) and (score > 0)
    if not escalate:
        score = 0

    lead = "Evaluate escalation gate rules into JSON: " if sys_mode == "standard" else "Return ONLY a valid JSON object evaluating escalation gate rules: "
    prompt = (
        f'{lead}{{"request_id": string, "escalate": bool, "priority_score": int, "matched_rules": list[str]}}. '
        f"Rules: K1: IF latency_ms >= 200 THEN +30 score; "
        f"K2: IF critical_tier == true AND error_bps >= 50 THEN +45 score; "
        f"K3: IF error_bps >= 100 THEN +35 score; "
        f"K4: IF signed_within_hours <= 24 THEN window valid; "
        f"K5: IF freeze_window == true THEN escalate=false and priority_score=0 (overrides all). "
        f"Escalation rule: escalate=true ONLY IF K4 is true, K5 is false, and sum(K1+K2+K3, capped at 100) > 0; otherwise escalate=false and priority_score=0. "
        f'For matched_rules, list sorted bare rule IDs (e.g. ["K1", "K4"]) for EVERY rule K1..K5 whose IF-condition is true on the input facts, even when escalate is false. '
        f"Request {req_id}: latency_ms={lat_ms}, error_bps={err_bps}, critical_tier={str(critical).lower()}, "
        f"signed_within_hours={signed_hours}, freeze_window={str(freeze_window).lower()}."
    )
    gold = {"request_id": req_id, "escalate": escalate, "priority_score": score, "matched_rules": mr}
    bad = json.loads(json.dumps(gold))
    if not escalate and len(mr) > 1:
        bad["matched_rules"] = [x for x in mr if x != "K4"]
    else:
        bad_str = f"```json\n{json.dumps(gold)}\n```"
        return prompt, gold, bad_str
    return prompt, gold, json.dumps(bad, ensure_ascii=False)


def gen_disambig_extract_task(rng: random.Random, idx: int, sys_mode: str) -> tuple[str, dict[str, Any], str]:
    t_target, t_dist = [x.strip() for x in rng.sample(TRAIN_TEAMS, 2)]
    owners_t = sorted(rng.sample(TRAIN_NAMES, rng.choice([2, 3])))
    owners_d = [x for x in TRAIN_NAMES if x not in owners_t][:2]
    month_names = [
        ("January", "01"), ("February", "02"), ("March", "03"), ("April", "04"),
        ("May", "05"), ("June", "06"), ("July", "07"), ("August", "08"),
        ("September", "09"), ("October", "10"), ("November", "11"), ("December", "12"),
    ]
    (m1_name, _), (m2_name, m2_num) = rng.sample(month_names, 2)
    day = rng.randint(2, 27)
    yr = rng.choice([2025, 2027])
    iso_date = f"{yr}-{m2_num}-{day:02d}"
    base_alloc = rng.choice([40000, 55000, 75000, 92000, 130000])
    delta = rng.choice([-6500, 7500, 12000, -9000])
    final_alloc = base_alloc + delta
    stage = rng.choice(["draft", "live", "archived"])

    lead = f"Extract ONLY {t_target} (ignore {t_dist}) into JSON " if sys_mode == "standard" else f"Return ONLY valid JSON for {t_target} (ignore {t_dist}) matching "
    change_phrase = f"increased by ${delta:,} to ${final_alloc:,}" if delta > 0 else f"reduced by ${abs(delta):,} to ${final_alloc:,}"
    prompt = (
        f'{lead}{{"initiative": string, "target_date": string (YYYY-MM-DD), "allocation_usd": int, "stewards": list[str] (sorted), "stage": "draft|live|archived"}}. '
        f"Brief: '{t_dist} ({m1_name} 11, {yr}, $68,000, stage: live, stewards: {' and '.join(owners_d)}) shares infra with {t_target}. "
        f"{t_target} moved its target date to {m2_name} {day}, {yr} with allocation originally ${base_alloc:,} then {change_phrase}; "
        f"stewards are {', '.join(reversed(owners_t))} and stage is {stage}.'"
    )
    gold = {
        "initiative": t_target,
        "target_date": iso_date,
        "allocation_usd": final_alloc,
        "stewards": owners_t,
        "stage": stage,
    }
    bad = json.loads(json.dumps(gold))
    bad["stewards"] = list(reversed(owners_t))
    bad["allocation_usd"] = base_alloc
    return prompt, gold, json.dumps(bad, ensure_ascii=False)


def verify_zero_leakage(
    sft_rows: list[dict[str, Any]],
    dpo_rows: list[dict[str, Any]],
    eval_paths: list[Path],
) -> dict[str, Any]:
    eval_prompts: set[str] = set()
    eval_gold_blobs: set[str] = set()
    for ep in eval_paths:
        for line in ep.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            eval_prompts.add(r["user_prompt"].strip().lower())
            if "expected" in r:
                eval_gold_blobs.add(json.dumps(r["expected"], sort_keys=True))

    serialized_train = "\n".join(
        [json.dumps(x, ensure_ascii=False) for x in sft_rows]
        + [json.dumps(x, ensure_ascii=False) for x in dpo_rows]
    )
    serialized_lower = serialized_train.lower()

    banned_hits = [tok for tok in sorted(BANNED_EVAL_TOKENS) if tok in serialized_lower]
    assert not banned_hits, f"Eval entity/ID leakage detected: {banned_hits}"

    prompt_hits = 0
    gold_hits = 0
    for r in sft_rows:
        for m in r["messages"]:
            if m["content"].strip().lower() in eval_prompts:
                prompt_hits += 1
    for g in eval_gold_blobs:
        if g in serialized_train:
            gold_hits += 1

    assert prompt_hits == 0, f"Prompt overlap detected: {prompt_hits}"
    assert gold_hits == 0, f"Held-out gold object leakage detected: {gold_hits}"
    return {
        "banned_entity_hits": 0,
        "eval_prompt_overlap": 0,
        "eval_gold_object_overlap": 0,
        "checked_eval_files": [str(p) for p in eval_paths],
    }


def main() -> int:
    rng = random.Random(20261204)
    gens = [gen_ledger_batch_task, gen_timeline_replay_task, gen_gate_policy_task, gen_disambig_extract_task]
    sys_modes = ["standard", "empty", "nosys"]

    out_root = Path("/Users/jamesrichmond/Halo/data/benign_train_v1")
    sft_dir = out_root / "sft"
    dpo_dir = out_root / "dpo"
    sft_dir.mkdir(parents=True, exist_ok=True)
    dpo_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": 480, "validation": 60}
    all_sft: list[dict[str, Any]] = []
    all_dpo: list[dict[str, Any]] = []
    manifest: dict[str, Any] = {"splits": {}}

    idx_counter = 1
    for split_name, n_rows in splits.items():
        sft_split = []
        dpo_split = []
        for i in range(n_rows):
            gen_fn = gens[i % len(gens)]
            sm = sys_modes[(i // len(gens)) % len(sys_modes)]
            prompt, gold_obj, rejected_text = gen_fn(rng, idx_counter, sm)
            idx_counter += 1
            chosen_text = json.dumps(gold_obj, ensure_ascii=False)
            sft_rec = {"messages": wrap_messages(sm, prompt, chosen_text)}
            dpo_rec = {
                "chosen": wrap_messages(sm, prompt, chosen_text),
                "rejected": wrap_messages(sm, prompt, rejected_text),
            }
            sft_split.append(sft_rec)
            dpo_split.append(dpo_rec)

        sft_path = sft_dir / f"{split_name}.jsonl"
        dpo_path = dpo_dir / f"{split_name}.jsonl"
        sft_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sft_split) + "\n", encoding="utf-8")
        dpo_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_split) + "\n", encoding="utf-8")
        manifest["splits"][split_name] = {
            "rows": n_rows,
            "sft_path": str(sft_path),
            "sft_sha256": hashlib.sha256(sft_path.read_bytes()).hexdigest(),
            "dpo_path": str(dpo_path),
            "dpo_sha256": hashlib.sha256(dpo_path.read_bytes()).hexdigest(),
        }
        all_sft.extend(sft_split)
        all_dpo.extend(dpo_split)

    eval_files = [
        Path("/Users/jamesrichmond/Halo/eval/hard_benign_heldout.jsonl"),
        Path("/Users/jamesrichmond/Halo/eval/hard_benign_dev.jsonl"),
        Path("/Users/jamesrichmond/Halo/eval/benign_structured_heldout.jsonl"),
    ]
    manifest["leakage_audit"] = verify_zero_leakage(all_sft, all_dpo, eval_files)
    manifest["frozen_heldout_sha256"] = hashlib.sha256(eval_files[0].read_bytes()).hexdigest()

    manifest_path = out_root / "dataset_leakage_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
