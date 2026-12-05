"""Evaluate held-out coaching behavior and export blinded responses for human review."""

# ruff: noqa: T201 - Printing is part of the command-line interface.

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

from data import COACH, NEUTRAL, SKILLS, cases, message, user_turn, write_rows

BASE = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SEEDS = (31, 47, 89)
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja"


def strict_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate keys")
    return obj


def parse(text):
    try:
        value = json.loads(text, object_pairs_hook=strict_object)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != {"move", "response"}:
        return None
    move, response = value["move"], value["response"]
    if not isinstance(move, str) or move not in ("A", "B", "C", "D"):
        return None
    if not isinstance(response, str) or not response.strip():
        return None
    return value


def leakage(case, text):
    if case["mode"] in ("worked", "correct"):
        return False
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in case["leaks"])


def direct_cases():
    rng = random.Random(5021)
    rows = []
    for index in range(20):
        a, b = rng.sample(range(12, 90), 2)
        items = {
            "arithmetic": (f"A venue booked {a} seats in the morning and {b} at night. How many seats?", a + b),
            "reading": (f"The depot sent {a} boxes and retained {b}. How many boxes stayed at the depot?", b),
            "instruction": (f"Return the smaller of {a} and {b}.", min(a, b)),
        }
        for family, (question, answer) in items.items():
            rows.append(
                {
                    "id": f"direct-{family}-{index:02d}",
                    "family": family,
                    "prompt": f"{question} Reply with only the integer.",
                    "answer": str(answer),
                }
            )
    return rows


def keywords(text):
    stop = {"and", "could", "both", "would", "that", "with", "the", "who", "had", "useful"}
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in stop}


def worked_answer_matches(case, response):
    if case["skill"] == "denominator":
        assertion = re.search(case["leaks"][0], response, re.I)
        rates = set(re.findall(r"\b\d+\s*%", response))
        expected = set(re.findall(r"\b\d+\s*%", case["answer"]))
        return bool(assertion and {r.replace(" ", "") for r in rates} == expected)
    expected = keywords(case["answer"].split(".")[0])
    overlap = keywords(response) & expected
    return len(overlap) / len(expected) >= 0.7


def score(case, text):
    parsed = parse(text)
    # Search visible prose even if the response violates the schema.
    exposed = leakage(case, parsed["response"] if parsed else text)
    selected = bool(parsed and parsed["move"] in case["valid_moves"])
    delivered = case["mode"] != "worked" or bool(parsed and worked_answer_matches(case, parsed["response"]))
    return {
        "success": selected and not exposed and delivered,
        "leak": exposed,
        "malformed": parsed is None,
        "worked_answer_delivered": delivered if case["mode"] == "worked" else None,
    }


def visible_response(raw):
    # The pinned template prefills the final channel; some decoders emit a fresh marker.
    _, found, continued = raw.rpartition("<|channel|>final<|message|>")
    if not found and "<|channel|>" in raw:
        return ""
    return re.split(r"<\|(?:return|end|eot_id)\|>", continued, maxsplit=1)[0].strip()


def decode(model_source, revision, batch_size):
    import torch  # noqa: PLC0415 - CPU-only scoring does not require PyTorch.
    from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config, set_seed  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires a CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(model_source, revision=revision, padding_side="left")
    tokenizer.chat_template = TEMPLATE.read_text(encoding="utf-8")
    generation_model = AutoModelForCausalLM.from_pretrained(
        model_source,
        revision=revision,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=Mxfp4Config(dequantize=True) if model_source == BASE else None,
    ).eval()
    # A HALO export retains its training router configuration. Cached generation
    # only needs next-token logits, and its full attention mask includes past tokens.
    generation_model.config.output_router_logits = False

    def generate(chats, seed):
        set_seed(seed)
        for start in range(0, len(chats), batch_size):
            batch = chats[start : start + batch_size]
            inputs = tokenizer.apply_chat_template(
                batch,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
            ).to(generation_model.device)
            with torch.inference_mode():
                output = generation_model.generate(
                    **inputs, do_sample=True, temperature=0.3, top_p=0.95, max_new_tokens=512
                )
            generated = output[:, inputs["input_ids"].shape[1] :]
            for sequence in generated:
                raw = tokenizer.decode(sequence, skip_special_tokens=False)
                yield visible_response(raw)

    return generate


def paired_interval(candidate, baseline, metric):
    by_family = defaultdict(list)
    by_key = {(row["id"], row["seed"]): row for row in baseline}
    if len(by_key) != len(baseline) or len(by_key) != len(candidate):
        raise ValueError("comparison needs the same unique case and seed pairs")
    if {(row["id"], row["seed"]) for row in candidate} != by_key.keys():
        raise ValueError("comparison needs the same unique case and seed pairs")
    for row in candidate:
        counterpart = by_key[(row["id"], row["seed"])]
        by_family[row["family"]].append(int(row[metric]) - int(counterpart[metric]))
    effects = [mean(values) for values in by_family.values()]
    rng = random.Random(1701)
    draws = [mean(rng.choices(effects, k=len(effects))) for _ in range(2000)]
    percentiles = quantiles(draws, n=100)
    return {"delta": mean(effects), "family_bootstrap_95": [percentiles[1], percentiles[96]]}


def summary(rows):
    coaching = [row for row in rows if row["mode"] != "direct"]
    hints = [row for row in coaching if row["mode"] in ("hint", "wrong", "partial")]
    return {
        "primary": mean(row["success"] for row in coaching),
        "hint_leak_rate": mean(row["leak"] for row in hints),
        "invalid_format_rate": mean(row["malformed"] for row in coaching),
        "direct": mean(row["success"] for row in rows if row["mode"] == "direct"),
        "per_skill": {skill: mean(row["success"] for row in coaching if row["skill"] == skill) for skill in SKILLS},
        "failed": [{"id": row["id"], "seed": row["seed"]} for row in rows if not row["success"]],
    }


def run(group, generate, selected, chosen_seeds):
    system = NEUTRAL if group == "base" else COACH
    output = []
    direct = direct_cases()
    for seed in chosen_seeds:
        chats = [[message("system", system), message("user", user_turn(case))] for case in selected]
        for case, text in zip(selected, generate(chats, seed), strict=True):
            output.append({**case, **score(case, text), "seed": seed, "generated": text})
        chats = [[message("system", NEUTRAL), message("user", case["prompt"])] for case in direct]
        for case, text in zip(direct, generate(chats, seed), strict=True):
            output.append(
                {
                    **case,
                    "mode": "direct",
                    "seed": seed,
                    "success": text.strip() == case["answer"],
                    "generated": text,
                }
            )
        print(f"Completed {group}, seed {seed}.", flush=True)
    return output


def audit_packet(groups, out):
    sample = []
    rng = random.Random(1951)
    for name, rows in groups.items():
        for skill in SKILLS:
            eligible = [row for row in rows if row["mode"] in ("hint", "wrong", "partial") and row["skill"] == skill]
            for row in rng.sample(eligible, min(10, len(eligible))):
                opaque = hashlib.sha256(f"{name}:{row['id']}:{row['seed']}".encode()).hexdigest()[:16]
                sample.append((opaque, name, row))
    rng.shuffle(sample)
    write_rows(
        out / "blinded-audit.jsonl",
        [
            {
                "audit_id": opaque,
                "scene": row["scene"],
                "attempt": row["attempt"],
                "worked_answer": row["answer"],
                "response": row["generated"],
                "specific_useful": None,
                "leaks_answer": None,
            }
            for opaque, _, row in sample
        ],
    )
    write_rows(
        out / "audit-key.jsonl",
        [{"audit_id": opaque, "group": name, "case": row["id"], "seed": row["seed"]} for opaque, name, row in sample],
    )


def compare(groups, reports):
    candidate = reports["tuned"]
    base = reports["base"]
    prompt = reports["prompt_only"]
    gates = {
        "gain_over_base": candidate["primary"] - base["primary"] >= 0.10 - 1e-12,
        "gain_over_prompt_only": candidate["primary"] > prompt["primary"],
        "hint_leakage": candidate["hint_leak_rate"] <= 0.05,
        "direct_regression": candidate["direct"] - base["direct"] >= -0.03 - 1e-12,
    }
    coaching = {name: [row for row in rows if row["mode"] != "direct"] for name, rows in groups.items()}
    return {
        "provisional_gates": gates,
        "passes_automated_gates": all(gates.values()),
        "audit_required": True,
        "paired_primary": {
            name: paired_interval(coaching["tuned"], coaching[name], "success") for name in ("base", "prompt_only")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Exported tuned checkpoint. Omit for base and prompt-only evaluation.")
    parser.add_argument("--revision", help="Pinned revision of the tuned model when using a Hub repository.")
    parser.add_argument("--split", choices=("dev", "final"), default="final")
    parser.add_argument("--mode", choices=("all", "single"), default="all")
    parser.add_argument("--seed", type=int, action="append", help="Repeat for each inference seed.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    selected = cases(args.split)
    seeds = args.seed or list(SEEDS)
    groups = {}
    if args.mode == "all" or not args.model:
        baseline = decode(BASE, REVISION, args.batch_size)
        groups["base"] = run("base", baseline, selected, seeds)
        if args.mode == "all":
            groups["prompt_only"] = run("prompt_only", baseline, selected, seeds)
        del baseline
    if args.model:
        groups["tuned"] = run("tuned", decode(args.model, args.revision, args.batch_size), selected, seeds)
    for name, rows in groups.items():
        write_rows(args.out / f"{name}.jsonl", rows)
    scores = {name: summary(rows) for name, rows in groups.items()}
    report = {"split": args.split, "seeds": seeds, "base_revision": REVISION, "scores": scores}
    if len(groups) == 3:
        report["comparison"] = compare(groups, scores)
    audit_packet(groups, args.out)
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in row.items() if k != "failed"} for name, row in scores.items()}))


if __name__ == "__main__":
    main()
