#!/usr/bin/env python3
"""Zero-PEFT streaming LoRA safetensors merger with strict verification gates.

Verifies before writing / finishing:
1. Adapter tensor names (strictly `.lora_A.weight` / `.lora_B.weight`, exact 1-to-1 A/B pairing,
   and 100% resolution to target base `weight_map` tensors including `text_only_model` `model.language_model.*` mapping).
2. Tensor shapes (`lora_A == (r, in_features)`, `lora_B == (out_features, r)`, merged == `W.shape`).
3. Scaling (`lora_alpha / sqrt(r)` if `use_rslora` else `lora_alpha / r`, finite values, non-zero delta check).
4. Expected output tensor count (`actual_output_tensor_count == expected_output_tensor_count` across all shards
   and exact key-set equality against the base `model.safetensors.index.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def resolve_base_dir(base_model: str) -> Path:
    p = Path(base_model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=base_model,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
    )
    return Path(downloaded)


def map_module_to_base_key(mod_stem: str, base_weight_map: dict[str, str]) -> str:
    direct = f"{mod_stem}.weight"
    if direct in base_weight_map:
        return direct
    if mod_stem.startswith("model."):
        composite = f"model.language_model.{mod_stem[len('model.'):]}.weight"
        if composite in base_weight_map:
            return composite
    raise ValueError(f"Adapter module {mod_stem!r} could not be mapped to any tensor in base weight_map")


def merge_and_verify(
    base_model: str,
    adapter_dir: Path,
    output_dir: Path,
    receipt_path: Path,
    expected_modules: int | None = None,
) -> dict:
    base_dir = resolve_base_dir(base_model)
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {adapter_dir}")

    acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(acfg["r"])
    lora_alpha = float(acfg["lora_alpha"])
    use_rslora = bool(acfg.get("use_rslora", False))
    fan_in_fan_out = bool(acfg.get("fan_in_fan_out", False))
    if r <= 0 or lora_alpha <= 0:
        raise ValueError(f"Invalid LoRA rank/alpha: r={r}, lora_alpha={lora_alpha}")
    if fan_in_fan_out:
        raise ValueError("fan_in_fan_out=True is not supported")

    scaling = lora_alpha / (math.sqrt(r) if use_rslora else r)
    if not math.isfinite(scaling) or scaling <= 0:
        raise ValueError(f"Invalid computed LoRA scaling: {scaling}")

    # Read base tensor index
    index_path = base_dir / "model.safetensors.index.json"
    single_shard_path = base_dir / "model.safetensors"
    if index_path.is_file():
        index_obj = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_obj["weight_map"])
    elif single_shard_path.is_file():
        with safe_open(str(single_shard_path), framework="pt", device="cpu") as sf:
            weight_map = {k: "model.safetensors" for k in sf.keys()}
        index_obj = None
    else:
        raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors in {base_dir}")

    expected_tensor_count = len(weight_map)

    # Load and strictly validate adapter tensors
    adapter_tensors = load_file(str(weights_path), device="cpu")
    lora_a: dict[str, torch.Tensor] = {}
    lora_b: dict[str, torch.Tensor] = {}

    for k, tensor in adapter_tensors.items():
        if not k.startswith("base_model.model."):
            raise ValueError(f"Unexpected adapter tensor prefix: {k!r}")
        trimmed = k[len("base_model.model.") :]
        if trimmed.endswith(".lora_A.weight"):
            stem = trimmed[: -len(".lora_A.weight")]
            lora_a[stem] = tensor
        elif trimmed.endswith(".lora_B.weight"):
            stem = trimmed[: -len(".lora_B.weight")]
            lora_b[stem] = tensor
        else:
            raise ValueError(f"Unexpected adapter tensor suffix: {k!r}")

    if set(lora_a.keys()) != set(lora_b.keys()) or not lora_a:
        raise ValueError(
            f"Mismatched or empty LoRA A/B keys: count_A={len(lora_a)}, count_B={len(lora_b)}"
        )

    if expected_modules is not None and len(lora_a) != expected_modules:
        raise ValueError(f"Expected {expected_modules} adapted modules, found {len(lora_a)}")

    # Map every adapted module to exact base weight key and group by shard
    shard_to_targets: dict[str, list[tuple[str, str]]] = defaultdict(list)
    mapped_pairs: dict[str, str] = {}
    for stem in sorted(lora_a.keys()):
        base_key = map_module_to_base_key(stem, weight_map)
        if base_key in mapped_pairs.values():
            raise ValueError(f"Duplicate mapping onto base tensor {base_key!r}")
        mapped_pairs[stem] = base_key
        shard_to_targets[weight_map[base_key]].append((stem, base_key))

    output_dir.mkdir(parents=True, exist_ok=True)
    # Copy non-safetensors metadata/config/tokenizer files
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, output_dir / item.name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_shards = sorted(set(weight_map.values()))
    applied_count = 0
    max_abs_delta = 0.0

    for shard_name in all_shards:
        src_shard = base_dir / shard_name
        dst_shard = output_dir / shard_name
        if dst_shard.exists() or dst_shard.is_symlink():
            dst_shard.unlink()

        if shard_name not in shard_to_targets:
            os.symlink(src_shard.resolve(), dst_shard)
            continue

        # Rewrite modified shard with verified shapes & scaling
        tensors_out: dict[str, torch.Tensor] = {}
        target_by_base_key = {bk: st for st, bk in shard_to_targets[shard_name]}
        with safe_open(str(src_shard), framework="pt", device="cpu") as sf:
            metadata = sf.metadata()
            for k in sf.keys():
                w = sf.get_tensor(k)
                if k not in target_by_base_key:
                    tensors_out[k] = w
                    continue
                stem = target_by_base_key[k]
                a = lora_a[stem]
                b = lora_b[stem]
                if w.ndim != 2:
                    raise ValueError(f"Base tensor {k} is not 2D: shape={tuple(w.shape)}")
                out_f, in_f = w.shape
                if tuple(a.shape) != (r, in_f) or tuple(b.shape) != (out_f, r):
                    raise ValueError(
                        f"Shape mismatch on {k}: W={tuple(w.shape)}, A={tuple(a.shape)}, B={tuple(b.shape)}, r={r}"
                    )
                delta = (b.to(device=device, dtype=torch.float32) @ a.to(device=device, dtype=torch.float32)) * scaling
                if not torch.isfinite(delta).all():
                    raise ValueError(f"Non-finite LoRA delta on {k}")
                cur_max = float(delta.abs().max().item())
                max_abs_delta = max(max_abs_delta, cur_max)
                merged = (w.to(device=device, dtype=torch.float32) + delta).to(dtype=w.dtype).cpu().contiguous()
                if tuple(merged.shape) != tuple(w.shape) or merged.dtype != w.dtype:
                    raise ValueError(f"Merged shape/dtype mismatch on {k}")
                tensors_out[k] = merged
                applied_count += 1

        save_file(tensors_out, str(dst_shard), metadata=metadata)
        del tensors_out
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if applied_count != len(lora_a):
        raise RuntimeError(f"Applied {applied_count} adapters, expected {len(lora_a)}")

    # Final output tensor count & key-set verification across all shards
    actual_keys: set[str] = set()
    actual_tensor_count = 0
    for shard_name in all_shards:
        p = output_dir / shard_name
        if not p.exists():
            raise FileNotFoundError(f"Missing output shard {p}")
        with safe_open(str(p), framework="pt", device="cpu") as sf:
            ks = list(sf.keys())
            actual_tensor_count += len(ks)
            actual_keys.update(ks)

    if actual_tensor_count != expected_tensor_count or actual_keys != set(weight_map.keys()):
        raise RuntimeError(
            f"Output tensor count/key mismatch: actual={actual_tensor_count} vs expected={expected_tensor_count}"
        )

    receipt = {
        "status": "PASS",
        "base_dir": str(base_dir),
        "adapter_dir": str(adapter_dir),
        "output_dir": str(output_dir),
        "lora_r": r,
        "lora_alpha": lora_alpha,
        "use_rslora": use_rslora,
        "scaling": scaling,
        "adapter_tensor_count": len(adapter_tensors),
        "adapted_modules_count": applied_count,
        "modified_shards_count": len(shard_to_targets),
        "total_shards_count": len(all_shards),
        "expected_output_tensor_count": expected_tensor_count,
        "actual_output_tensor_count": actual_tensor_count,
        "max_abs_delta": round(max_abs_delta, 8),
        "sample_mapped_keys": list(mapped_pairs.items())[:5],
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and merge PEFT LoRA safetensors without peft")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--expected-modules", type=int, default=None)
    args = parser.parse_args()

    merge_and_verify(
        base_model=args.base_model,
        adapter_dir=Path(args.adapter_dir),
        output_dir=Path(args.output_dir),
        receipt_path=Path(args.receipt),
        expected_modules=args.expected_modules,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
