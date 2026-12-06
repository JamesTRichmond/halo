"""Push the tuned checkpoint to the private Hugging Face model repository and evaluate it from the Hub."""

import hashlib
import subprocess
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
REMOTE = Path("/workspace/competition/coevolution")
ARTIFACTS = Path("/workspace/artifacts/coevolution")
REPO = "jamestrichmond/coevolution-reasoning-coach"
SECRETS = [modal.Secret.from_name("hf-token")]
app = modal.App("halo-coevolution-push")
volume = modal.Volume.from_name("halo-coevolution-retention-v2", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "COEV_HALO_IMAGE": IMAGE_TAG,
            "HF_HOME": str(ARTIFACTS / "hf"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)

if modal.is_local():
    directory = Path(__file__).resolve().parent
    root = directory.parents[1]
    image = image.add_local_file(
        root / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
        "/workspace/jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
    ).add_local_dir(directory, str(REMOTE), ignore=["__pycache__/**", ".gitignore"])


def checkpoint_path():
    marker = ARTIFACTS / "full/checkpoint.path"
    candidates = []
    if marker.exists():
        text = marker.read_text(encoding="utf-8").strip()
        candidates += [Path(text), ARTIFACTS / text, ARTIFACTS / "full" / text]
    candidates.append(ARTIFACTS / "full/checkpoints/checkpoint-210")
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "config.json").exists():
            return candidate
    raise SystemExit("Checkpoint directory not found on the retention volume.")


def digests(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != ".gitattributes"
    }


def push():
    from huggingface_hub import HfApi, snapshot_download  # noqa: PLC0415 - absent from the local CPU environment.

    checkpoint = checkpoint_path()
    api = HfApi()
    source = {name: want for name, want in digests(checkpoint).items() if name != "README.md"}
    commit = api.upload_folder(
        folder_path=str(checkpoint),
        repo_id=REPO,
        repo_type="model",
        commit_message="Upload tuned checkpoint-210",
    ).oid
    names = set(api.list_repo_files(repo_id=REPO, revision=commit, repo_type="model"))
    names -= {".gitattributes", "README.md"}
    if names != set(source):
        raise SystemExit(f"Listing mismatch: repo holds {sorted(names ^ set(source))[:10]} additionally.")
    verify = Path("/tmp/hub-verify")
    snapshot_download(repo_id=REPO, revision=commit, repo_type="model", local_dir=str(verify))
    for name, want in source.items():
        if hashlib.sha256((verify / name).read_bytes()).hexdigest() != want:
            raise SystemExit(f"Roundtrip mismatch for {name}.")
    api.upload_file(
        path_or_fileobj=str(REMOTE / "MODEL_CARD_DRAFT.md"),
        path_in_repo="README.md",
        repo_id=REPO,
        repo_type="model",
        commit_message="Restore model card after checkpoint upload",
    )
    print(f"pushed {REPO}@{commit} and verified {len(source)} files", flush=True)  # noqa: T201 - CLI progress output.
    return commit


@app.function(image=image, volumes={str(ARTIFACTS): volume}, timeout=3600, secrets=SECRETS)
def push_only():
    push()


@app.function(image=image, gpu="B300", volumes={str(ARTIFACTS): volume}, timeout=7200, secrets=SECRETS)
def push_and_eval(split):
    revision = push()
    subprocess.run(
        [
            "python",
            str(REMOTE / "evaluate.py"),
            "--mode",
            "single",
            "--split",
            split,
            "--model",
            REPO,
            "--revision",
            revision,
            "--out",
            str(ARTIFACTS / f"eval-hub-{split}"),
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(stage: str = "eval", split: str = "final"):
    if stage not in ("push", "eval"):
        raise SystemExit("Use --stage push|eval.")
    if split not in ("dev", "final"):
        raise SystemExit("Split must be dev or final.")
    directory = Path(__file__).resolve().parent
    root = directory.parents[1]
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", str(directory)], cwd=root, text=True)
    if dirty.strip():
        raise SystemExit("Commit the CoEvolution source before launching a tracked job.")
    if stage == "push":
        push_only.remote()
    else:
        push_and_eval.remote(split)
