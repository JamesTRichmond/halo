"""Generate, score, and summarize a three-arm BoomEZ evaluation."""
import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import shutil
from statistics import mean
import sys
import tempfile

from case_manifest import FIELDS, GROUPS, SCORER, group_key, json_object, load_dataset, nonempty
from gemma_backend import DECODING, MODEL, REVISION, GemmaBackend

SCHEMA = 2
ARMS = ("base_neutral", "base_task", "tuned_task")
CONTRASTS = (("base_task", "base_neutral"), ("tuned_task", "base_task"),
             ("tuned_task", "base_neutral"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def write_atomic(path, chunks):
    """Publish a complete file once, including when two writers race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"output already exists: {path}")
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.writelines(chunks)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write_rows(path, rows):
    write_atomic(path, (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def select_cases(args, cases):
    selected = set(args.case_id)
    if args.case_ids_file is not None:
        listed = args.case_ids_file.read_text(encoding="utf-8").splitlines()
        listed = {line.strip() for line in listed if line.strip()}
        if not listed:
            raise ValueError("--case-ids-file contains no case IDs")
        selected.update(listed)
    unknown = selected.difference(cases)
    if unknown:
        raise ValueError(f"unknown case IDs: {sorted(unknown)!r}")
    cases = {key: cases[key] for key in sorted(selected or cases)}
    if not cases:
        raise ValueError("no cases selected")
    return cases


def validated_seeds(seeds):
    if (not isinstance(seeds, (list, tuple)) or len(seeds) != 3
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != 3):
        raise ValueError("expected three distinct seeds in [0, 2^32)")
    return sorted(seeds)


def case_digest(case):
    return digest({field: case[field] for field in FIELDS})


def encoded_digest(inputs):
    if isinstance(inputs, Mapping):
        return digest({name: value.tolist() if hasattr(value, "tolist") else value
                       for name, value in inputs.items()})
    return digest(inputs)


def generate(args, cases, lock, backend_factory=None):
    if backend_factory is None:
        backend_factory = GemmaBackend
    seeds = validated_seeds(args.seeds)
    neutral = args.neutral_prompt.read_text(encoding="utf-8")
    task = args.task_prompt.read_text(encoding="utf-8")
    if not neutral.strip() or not task.strip() or neutral.strip() == task.strip():
        raise ValueError("neutral and task prompts must be nonempty and distinct")
    if args.out.exists():
        raise FileExistsError(f"output already exists: {args.out}")

    backend = backend_factory(args.adapter, args.device, args.local_files_only)
    run = {
        "model": MODEL, "revision": REVISION, "seeds": seeds, "decoding": DECODING,
        "enable_thinking": False, "rubric_lock": lock, "neutral_prompt_sha256": digest(neutral),
        "task_prompt_sha256": digest(task), "backend": backend.provenance,
    }

    reference_set = getattr(args, "reference_set", None)
    if reference_set is not None:
        run["reference_set_sha256"] = args.reference_set_sha256
    if hasattr(args, "adapter_hub"):
        run["adapter_hub"] = args.adapter_hub

    def records():
        # Finish both base arms before attaching the adapter to the same model.
        for arm in ARMS:
            tuned = arm == "tuned_task"
            if tuned:
                backend.attach_adapter()
            system_prompt = neutral if arm == "base_neutral" else task
            for case_id, case in cases.items():
                evidence = reference_set[case_id] if reference_set is not None else []
                user_prompt = case["user_prompt"]
                if evidence:
                    context = "\n\n".join(
                        f"[{card['ios_version']} | {card['source_url']}]\n{card['text']}"
                        for card in evidence
                    )
                    user_prompt = f"Reference material:\n{context}\n\nUser question:\n{user_prompt}"
                messages = [{"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}]
                inputs = backend.encode(messages)
                input_hash = encoded_digest(inputs)
                message_hash = digest(messages)
                evidence_hash = digest(evidence)
                for seed in seeds:
                    answer, raw, finish = backend.complete(inputs, seed)
                    yield {
                        "schema": SCHEMA, "run": run, "case_id": case_id,
                        "case_sha256": case_digest(case), "group": group_key(case),
                        "seed": seed, "arm": arm, "answer": answer, "raw_completion": raw,
                        "finish_reason": finish, "encoded_inputs_sha256": input_hash,
                        "messages_sha256": message_hash, "evidence_sha256": evidence_hash,
                        "user_input_sha256": digest(user_prompt),
                    }
    write_rows(args.out, records())


def row_key(row):
    case_id, seed, arm = (row.get(field) for field in ("case_id", "seed", "arm"))
    if not nonempty(case_id) or type(seed) is not int or arm not in ARMS:
        raise ValueError("invalid case_id, seed or arm in record")
    return case_id, seed, arm


def expected_keys(cases, seeds):
    return itertools.product(cases, seeds, ARMS)


def read_records(paths, cases, lock, *, missing_is_failure=False, seed_override=None):
    rows = {}
    run = None
    seeds = validated_seeds(seed_override) if seed_override is not None else None
    for path in paths:
        for row in jsonl(path):
            key = row_key(row)
            case_id, seed, _ = key
            if row.get("schema") != SCHEMA:
                raise ValueError(f"{key!r}: incompatible record schema")
            row_run = row.get("run")
            if row_run is None and not missing_is_failure and row.get("score_reason") == "missing_response":
                if row.get("rubric_lock") != lock:
                    raise ValueError(f"{key!r}: record has a different frozen rubric")
                row_seeds = validated_seeds(row.get("seeds"))
                if row.get("score") != 0 or row.get("answer") is not None:
                    raise ValueError(f"{key!r}: record without provenance must be a missing response")
            else:
                if (not isinstance(row_run, dict) or row_run.get("model") != MODEL
                        or row_run.get("revision") != REVISION or row_run.get("decoding") != DECODING
                        or row_run.get("enable_thinking") is not False):
                    raise ValueError(f"{key!r}: incompatible run configuration")
                if row_run.get("rubric_lock") != lock:
                    raise ValueError(f"{key!r}: record has a different frozen rubric or corpus")
                row_seeds = validated_seeds(row_run.get("seeds"))
                if run is not None and row_run != run:
                    raise ValueError(f"{key!r}: mixed run configurations")
                run = row_run
            if (seeds is not None and row_seeds != seeds) or seed not in row_seeds:
                raise ValueError(f"{key!r}: inconsistent or unexpected seed")
            seeds = row_seeds
            if case_id not in cases:
                continue
            if key in rows:
                raise ValueError(f"duplicate record: {key!r}")
            case = cases[case_id]
            if row.get("group") != group_key(case) or row.get("case_sha256") != case_digest(case):
                raise ValueError(f"{key!r}: case differs from the manifest")
            rows[key] = row
    if seeds is None:
        raise ValueError("no records available to determine seeds, provide --seeds when scoring")
    if not missing_is_failure:
        missing = set(expected_keys(cases, seeds)).difference(rows)
        if missing:
            raise ValueError(f"missing {len(missing)} records, first: {min(missing)!r}")
    return rows, run, seeds


def score(args, cases, rubrics, lock):
    rows, run, seeds = read_records(args.records, cases, lock, missing_is_failure=True,
                                    seed_override=args.seeds)

    def scored():
        for case_id, seed, arm in expected_keys(cases, seeds):
            row = rows.get((case_id, seed, arm))
            points, reason = rubrics[case_id].judge(row)
            case = cases[case_id]
            yield {
                **(row or {"schema": SCHEMA, "case_id": case_id, "seed": seed,
                           "arm": arm, "run": run, "seeds": seeds, "group": group_key(case),
                           "case_sha256": case_digest(case), "answer": None, "raw_completion": None}),
                "score": points, "score_reason": reason, "scorer": SCORER,
                "rubric_lock": lock,
            }
    write_rows(args.out, scored())


def percentile(sorted_values, fraction):
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def summarize(case_ids, rows, seeds, replicates, rng):
    size = len(case_ids)
    summary = {"n_cases": size, "n_records": size * len(seeds) * len(ARMS),
               "arm_means": {}, "outcomes": {}, "paired_differences": {}}
    if not size:
        return summary
    case_means = {
        arm: [mean(rows[case_id, seed, arm]["score"] for seed in seeds)
              for case_id in case_ids]
        for arm in ARMS
    }
    summary["arm_means"] = {arm: mean(values) for arm, values in case_means.items()}
    summary["outcomes"] = {
        arm: dict(sorted(Counter(rows[case_id, seed, arm]["score_reason"]
                                 for case_id in case_ids for seed in seeds).items()))
        for arm in ARMS
    }
    differences = [
        [left - right for left, right in zip(case_means[treatment], case_means[control])]
        for treatment, control in CONTRASTS
    ]
    samples = [[] for _ in CONTRASTS]
    if size >= 2:
        for _ in range(replicates):
            indices = rng.choices(range(size), k=size)
            for values, draws in zip(differences, samples):
                draws.append(sum(values[index] for index in indices) / size)
    for (treatment, control), values, draws in zip(CONTRASTS, differences, samples):
        draws.sort()
        summary["paired_differences"][f"{treatment}_minus_{control}"] = {
            "mean": mean(values),
            "ci95": [percentile(draws, 0.025), percentile(draws, 0.975)] if draws else None,
        }
    return summary


def report(args, cases, lock):
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    rows, run, seeds = read_records(args.scored, cases, lock)
    for (case_id, _, _), row in rows.items():
        if (row.get("scorer") != SCORER or row.get("rubric_lock") != lock
                or type(row.get("score")) is not int or row["score"] not in (0, 1)
                or not nonempty(row.get("score_reason"))
                or (row["score"] == 1) != (row["score_reason"] == "correct")):
            raise ValueError(f"{case_id!r}: invalid score, incompatible scorer, or changed rubric")
    result = {
        "schema": SCHEMA, "run": run, "seeds": seeds, "scorer": SCORER, "rubric_lock": lock,
        "uncertainty": {
            "method": "paired percentile bootstrap over cases, conditional on the three seeds",
            "replicates": args.bootstrap_replicates, "seed": args.bootstrap_seed,
            "confidence": 0.95, "minimum_cases": 2,
        },
    }
    for group in GROUPS:
        ids = [case_id for case_id, case in cases.items() if group_key(case) == group]
        result[group] = summarize(ids, rows, seeds, args.bootstrap_replicates,
                                  random.Random(args.bootstrap_seed))
    write_atomic(args.out, [json.dumps(result, indent=2, allow_nan=False) + "\n"])


def run(args, cases, rubrics, lock, backend_factory=None, *, verify=None, summarize_run=None):
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    target = args.out_dir
    if target.exists():
        raise FileExistsError(f"output directory already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        args.out = staging / "generated.jsonl"
        generate(args, cases, lock, backend_factory)
        if verify is not None:
            verify(staging)
        args.records = [args.out]
        args.out = staging / "scored.jsonl"
        score(args, cases, rubrics, lock)
        args.scored = [args.out]
        args.out = staging / "report.json"
        report(args, cases, lock)
        if summarize_run is not None:
            summarize_run(staging)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    manifest = argparse.ArgumentParser(add_help=False)
    manifest.add_argument("--cases", required=True, type=Path, help="frozen case JSONL")
    manifest.add_argument("--rubric", required=True, type=Path, help="separate rubric JSON keyed by id")
    selection = argparse.ArgumentParser(add_help=False, parents=[manifest])
    selection.add_argument("--rubric-lock", required=True, type=Path, help="lock created by freeze")
    selection.add_argument("--case-id", action="append", default=[], help="select one ID, repeatable")
    selection.add_argument("--case-ids-file", type=Path, help="additional selected IDs, one per line")
    file_output = argparse.ArgumentParser(add_help=False)
    file_output.add_argument("--out", required=True, type=Path, help="new output file")
    generation = argparse.ArgumentParser(add_help=False)
    generation.add_argument("--adapter", required=True, type=Path, help="local PEFT adapter directory")
    generation.add_argument("--neutral-prompt", required=True, type=Path)
    generation.add_argument("--task-prompt", required=True, type=Path)
    generation.add_argument("--seeds", nargs=3, required=True, type=int)
    generation.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    generation.add_argument("--local-files-only", action="store_true", help="use a prepopulated model cache")
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--bootstrap-replicates", type=int, default=10000)
    bootstrap.add_argument("--bootstrap-seed", type=int, default=0)

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze", parents=[manifest, file_output],
                        help="validate the full corpus and rubric and write their lock")
    combined = commands.add_parser("run", parents=[selection, generation, bootstrap],
                                   help="generate, score and report in one invocation")
    combined.add_argument("--out-dir", required=True, type=Path, help="new result directory")
    commands.add_parser("generate", parents=[selection, generation, file_output],
                        help="run local model inference")
    scoring = commands.add_parser("score", parents=[selection, file_output], help="score generated JSONL")
    scoring.add_argument("--records", nargs="+", required=True, type=Path)
    scoring.add_argument("--seeds", nargs=3, type=int, help="declare seeds when all input files are empty")
    reports = commands.add_parser("report", parents=[selection, file_output, bootstrap],
                                  help="combine scored shards")
    reports.add_argument("--scored", nargs="+", required=True, type=Path)
    return parser, parser.parse_args(argv)


def main(argv=None, *, backend_factory=None):
    parser, args = parse_args(argv)
    try:
        cases, rubrics, lock = load_dataset(args.cases, args.rubric)
        if args.command == "freeze":
            write_atomic(args.out, [json.dumps(lock, indent=2, sort_keys=True) + "\n"])
            return 0
        recorded_lock = json.loads(args.rubric_lock.read_text(encoding="utf-8"),
                                   object_pairs_hook=json_object)
        if recorded_lock != lock:
            raise ValueError("rubric lock does not match the frozen cases, rubric, or scorer")
        cases = select_cases(args, cases)
        if args.command == "run":
            run(args, cases, rubrics, lock, backend_factory)
        elif args.command == "generate":
            generate(args, cases, lock, backend_factory)
        elif args.command == "score":
            score(args, cases, rubrics, lock)
        else:
            report(args, cases, lock)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"boomez_eval: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
