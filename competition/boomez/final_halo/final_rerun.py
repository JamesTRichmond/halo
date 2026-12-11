"""Pinned anonymous Hub inputs and audited outputs for the final Halo rerun."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

import boomez_eval as evaluator
from case_manifest import json_object, load_dataset, nonempty
from gemma_backend import GemmaBackend

ROOT = Path(__file__).resolve().parent
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
GROUPS = (("direct_answer_control", "Direct-answer control"),
          ("tech_translator", "Tech Translator"),
          ("settings_coach", "Settings Coach"))


def parse_revision(value):
    if not re.fullmatch(r"[0-9a-fA-F]{40}", value):
        raise argparse.ArgumentTypeError("adapter revision must be a full 40-character commit SHA")
    return value.lower()


def checkout_root():
    try:
        result = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                                capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return ROOT
    return Path(result.stdout.strip()).resolve() if result.returncode == 0 else ROOT


def external_path(path, root, label):
    resolved = path.resolve()
    if resolved.is_relative_to(root):
        raise ValueError(f"{label} must be outside the checkout: {resolved}")
    return resolved


def read_reference_set(path, expected_hash, cases):
    if (path is None) != (expected_hash is None):
        raise ValueError("--reference-set and --reference-set-sha256 are required together")
    if path is None:
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash.lower():
        raise ValueError("pinned reference set SHA-256 mismatch")
    reference_set = json.loads(raw, object_pairs_hook=json_object)
    if not isinstance(reference_set, dict) or reference_set.keys() != cases.keys():
        raise ValueError("reference set must map exactly the case IDs in the frozen corpus")
    for case_id, cards in reference_set.items():
        if not isinstance(cards, list):
            raise ValueError(f"{case_id}: reference cards must be an ordered list")
        for card in cards:
            fields = {"source_url", "ios_version", "text"}
            if not isinstance(card, dict) or card.keys() != fields or not all(map(nonempty, card.values())):
                raise ValueError(f"{case_id}: each card needs source_url, ios_version, and text")
            url = urlsplit(card["source_url"])
            if url.scheme != "https" or not url.hostname or url.username is not None:
                raise ValueError(f"{case_id}: reference source must be an HTTPS URL")
    return reference_set


def download_adapter(repo, revision, cache_dir, local_files_only):
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo)
    if repo.count("/") != 1:
        raise ValueError("adapter repo must be a fully qualified org/name Hub model repository")
    try:
        if not local_files_only:
            info = HfApi(token=False).model_info(
                repo, revision=revision, token=False, expand=["sha", "private", "gated"])
            if info.sha != revision or info.private is not False or info.gated is not False:
                raise ValueError("adapter must be public, ungated, and resolve to the exact commit")
        snapshot = Path(snapshot_download(
            repo_id=repo, repo_type="model", revision=revision, token=False,
            allow_patterns=list(ADAPTER_FILES), cache_dir=str(cache_dir),
            local_files_only=local_files_only,
        ))
    except HfHubHTTPError as exc:
        raise ValueError(f"anonymous adapter fetch failed for {repo}@{revision}: {exc}") from exc
    if snapshot.name != revision or not all((snapshot / file).is_file() for file in ADAPTER_FILES):
        raise ValueError("Hub snapshot did not contain both adapter files at the requested commit")
    return snapshot


def verify_generated(path, cases, seeds, references):
    rows = list(evaluator.jsonl(path))
    by_key = {evaluator.row_key(row): row for row in rows}
    expected = set(itertools.product(cases, seeds, evaluator.ARMS))
    if len(rows) != len(by_key) or by_key.keys() != expected:
        raise ValueError("generated coverage mismatch: expected exactly one record per case, seed and arm")
    per_case = defaultdict(dict)
    user_inputs = {}
    for case_id, seed, arm in expected:
        row = by_key[case_id, seed, arm]
        evidence = evaluator.digest(references[case_id] if references is not None else [])
        if row["evidence_sha256"] != evidence:
            raise ValueError(f"{case_id}: evidence differs from pinned case mapping")
        if user_inputs.setdefault(case_id, row["user_input_sha256"]) != row["user_input_sha256"]:
            raise ValueError(f"{case_id}: rendered user message differs across arms or seeds")
        fields = ("messages_sha256", "encoded_inputs_sha256")
        hashes = tuple(row[name] for name in fields)
        if per_case[case_id].setdefault(arm, hashes) != hashes:
            raise ValueError(f"{case_id}: arm inputs changed across seeds")
    for case_id, arms in per_case.items():
        if arms["base_task"] != arms["tuned_task"]:
            raise ValueError(f"{case_id}: task-arm messages or encoded inputs differ")
    return {
        "passed": True, "cases": len(cases), "expected_records": len(expected),
        "generated_records": len(rows), "seeds": seeds, "arms": list(evaluator.ARMS),
        "task_arm_messages_and_encoded_inputs_identical": True,
        "per_case_evidence_identical_across_all_arms": True,
    }


def write_summary(staging):
    report = json.loads((staging / "report.json").read_text(encoding="utf-8"))
    uncertainty = report["uncertainty"]
    lines = ["# BoomEZ final evaluation", "",
             f"Three seeds, {', '.join(map(str, report['seeds']))}. "
             f"{uncertainty['replicates']:,} paired case bootstrap draws for 95% intervals.",
             "Differences and intervals are in percentage points.", ""]
    for group, title in GROUPS:
        section = report[group]
        lines.extend([f"## {title}", "", f"{section['n_cases']} cases, {section['n_records']} records.", ""])
        if not section["n_cases"]:
            continue
        lines.extend(["| Arm | Score |", "| --- | ---: |"])
        for arm, value in section["arm_means"].items():
            lines.append(f"| {arm} | {value:.1%} |")
        lines.extend(["", "| Paired difference | Δ pp | 95% CI pp |", "| --- | ---: | ---: |"])
        for name, contrast in section["paired_differences"].items():
            interval = contrast["ci95"]
            bounds = f"[{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]" if interval else "—"
            lines.append(f"| {name} | {100 * contrast['mean']:+.1f} | {bounds} |")
        lines.append("")
    lines.append("An interval requires at least two cases in the group.")
    evaluator.write_atomic(staging / "SUMMARY.md", ["\n".join(lines) + "\n"])


def run(args, *, downloader=download_adapter, backend=GemmaBackend):
    root = checkout_root()
    args.out_dir = external_path(args.out_dir, root, "results directory")
    args.cache_dir = external_path(args.cache_dir, root, "Hub cache directory")
    if args.out_dir.exists():
        raise FileExistsError(f"output directory already exists: {args.out_dir}")
    if args.out_dir.is_relative_to(args.cache_dir) or args.cache_dir.is_relative_to(args.out_dir):
        raise ValueError("Hub cache and results must be separate directory trees")
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    args.seeds = evaluator.validated_seeds(args.seeds)
    cases, rubrics, lock = load_dataset(args.cases, args.rubric)
    if json.loads(args.rubric_lock.read_bytes(), object_pairs_hook=json_object) != lock:
        raise ValueError("rubric lock does not match the case file, rubric, and scorer")
    args.reference_set = read_reference_set(args.reference_set, args.reference_set_sha256, cases)
    if args.reference_set is not None:
        args.reference_set_sha256 = args.reference_set_sha256.lower()
    args.adapter = downloader(args.adapter_repo, args.adapter_revision, args.cache_dir, args.local_files_only)
    args.adapter_hub = {"repo": args.adapter_repo, "revision": args.adapter_revision}

    def evaluator_backend(adapter, device, local_files_only):
        return backend(adapter, device, local_files_only, cache_dir=args.cache_dir)

    def verify(staging):
        report = verify_generated(staging / "generated.jsonl", cases, args.seeds, args.reference_set)
        evaluator.write_atomic(staging / "VERIFICATION.json", [json.dumps(report, indent=2) + "\n"])

    evaluator.run(args, cases, rubrics, lock, evaluator_backend, verify=verify, summarize_run=write_summary)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "rubric", "rubric-lock", "cache-dir", "out-dir"):
        result.add_argument(f"--{name}", type=Path, required=True)
    result.add_argument("--adapter-repo", required=True)
    result.add_argument("--adapter-revision", required=True, type=parse_revision)
    result.add_argument("--neutral-prompt", type=Path, default=ROOT / "tests/fixtures/neutral.txt")
    result.add_argument("--task-prompt", type=Path, default=ROOT / "prompts/task.txt")
    result.add_argument("--seeds", nargs=3, type=int, default=[17, 43, 101])
    result.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    result.add_argument("--local-files-only", action="store_true")
    result.add_argument("--reference-set", type=Path)
    result.add_argument("--reference-set-sha256")
    result.add_argument("--bootstrap-replicates", type=int, default=10000)
    result.add_argument("--bootstrap-seed", type=int, default=0)
    return result


if __name__ == "__main__":
    cli = parser()
    try:
        run(cli.parse_args())
    except (ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        cli.exit(2, f"BoomEZ final rerun: {error}\n")
