"""Run on verified HALO competition credits in an authenticated Modal workspace."""

import os
import subprocess
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
REMOTE = Path("/workspace/competition/coevolution")
ARTIFACTS = Path("/workspace/artifacts/coevolution")
app = modal.App("halo-coevolution")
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


def training(stage, gpu_count, revision):
    try:
        subprocess.run(
            ["bash", str(REMOTE / "train.sh"), stage, str(gpu_count)],
            cwd="/workspace",
            env={**os.environ, "COEV_GIT_REVISION": revision},
            check=True,
        )
    finally:
        volume.commit()


@app.function(image=image, gpu="B300:2", volumes={str(ARTIFACTS): volume}, timeout=1800)
def smoke_two(revision):
    training("smoke", 2, revision)


@app.function(image=image, gpu="B300:2", volumes={str(ARTIFACTS): volume}, timeout=3600)
def full_two(revision):
    training("full", 2, revision)


@app.function(image=image, gpu="B300:8", volumes={str(ARTIFACTS): volume}, timeout=1800)
def smoke_eight(revision):
    training("smoke", 8, revision)


@app.function(image=image, gpu="B300:8", volumes={str(ARTIFACTS): volume}, timeout=3600)
def full_eight(revision):
    training("full", 8, revision)


@app.function(image=image, gpu="B300", volumes={str(ARTIFACTS): volume}, timeout=7200)
def evaluate(split):
    checkpoint = (ARTIFACTS / "full/checkpoint.path").read_text(encoding="utf-8").strip()
    subprocess.run(
        [
            "python",
            str(REMOTE / "evaluate.py"),
            "--split",
            split,
            "--model",
            checkpoint,
            "--out",
            str(ARTIFACTS / f"eval-{split}"),
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()


@app.local_entrypoint()
def main(stage: str = "smoke", gpu_count: int = 2, split: str = "dev"):
    work = {("smoke", 2): smoke_two, ("full", 2): full_two, ("smoke", 8): smoke_eight, ("full", 8): full_eight}
    if stage != "eval" and (stage, gpu_count) not in work:
        raise SystemExit("Use --stage smoke|full --gpu-count 2|8, or --stage eval --split dev|final.")
    if split not in ("dev", "final"):
        raise SystemExit("Split must be dev or final.")
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--", str(directory)], cwd=root, text=True)
    if dirty.strip():
        raise SystemExit("Commit the CoEvolution source before launching a tracked job.")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if stage == "eval":
        evaluate.remote(split)
    else:
        work[(stage, gpu_count)].remote(revision)
