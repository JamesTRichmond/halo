from pathlib import Path
import subprocess
from uuid import uuid4

import modal

entry = Path(__file__).resolve().parent
remote_entry = "/workspace/competition/boomez"

app = modal.App("boomez-e2b-train")
volume = modal.Volume.from_name("boomez-training", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .env({
        "PYTHONPATH": "/workspace",
        "PYTHONUNBUFFERED": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/boomez/hf",
    })
    .add_local_file(entry / "sft.yaml", f"{remote_entry}/sft.yaml")
    .add_local_file(entry / "train-full.jsonl", f"{remote_entry}/train-full.jsonl")
)


@app.function(
    image=image, gpu="H200", cpu=4, memory=32768,
    volumes={"/mnt/boomez": volume}, timeout=28800, retries=0,
)
def train():
    run_dir = Path("/mnt/boomez/runs") / uuid4().hex
    run_dir.mkdir(parents=True)
    output = run_dir / "checkpoints"
    print(f"Run directory: {run_dir}", flush=True)

    command = [
        "python", "scripts/training/sft.py", f"{remote_entry}/sft.yaml",
        "--num_train_epochs=20", "--save_strategy=steps",
        "--save_steps=75", "--save_total_limit=4", f"--output_dir={output}",
    ]
    try:
        with (run_dir / "training.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(
                command, cwd="/workspace", stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True,
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                if process.wait():
                    raise subprocess.CalledProcessError(process.returncode, command)

        for weights in output.rglob("adapter_model.safetensors"):
            if (weights.parent / "adapter_config.json").is_file():
                print(f"Saved adapter: {weights.parent}", flush=True)
                break
        else:
            raise RuntimeError("No saved PEFT adapter found.")
    finally:
        volume.commit()


@app.local_entrypoint()
def main():
    train.remote()
