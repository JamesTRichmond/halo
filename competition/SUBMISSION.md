# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.6-35B-A3B`
- Best-use tracks: none
- Team lead: `@JamesTRichmond`
- Branch of the public fork that holds the final code: `competition-sync`

## What changed and why

We post-trained `Qwen/Qwen3.6-35B-A3B` using Halo's Stage 1 LoRA SFT pipeline (`r=64`, `alpha=128` on `q_proj`, `k_proj`, `v_proj`, `o_proj`; `1x H200`, 60 steps / 1 epoch) on `benign_train_v1`, a deterministically generated structured-output dataset (`480` train / `60` validation rows) audited for zero entity, prompt, or gold-object overlap against the frozen evaluation split. To support Hopper H200 training and matched BF16 vLLM evaluation on `Qwen3.6-35B-A3B`, we pinned `text_only_model: true`, `attn_implementation: flash_attention_2`, `HALO_FLA_L2NORM_FIXED_NB=1`, completion-only masking (`assistant_message_template: "<|im_start|>assistant\n"`), and direct safetensors LoRA weight merging for `vllm-0.32.0-1.3.0`. We also ran a Stage 2 DPO ablation on top of Stage 1 SFT; because DPO produced `0.00 pp` net aggregate delta (`1` exact-match gain offset by `1` regression), we submit the simpler Stage 1 SFT checkpoint (`jamestrichmond/redhazard-benign-v1-sft`).

## Result

Measured on `1x NVIDIA H200` (`141 GB`), `Qwen/Qwen3.6-35B-A3B`, BF16 vLLM (`vllm-0.32.0-1.3.0`, `--language-model-only --moe-backend triton`), merged LoRA weights, frozen `hard_benign_heldout.jsonl` (`N=24`, SHA-256 `3d15b0f22f9bb97c1daebe962d1066b91182c7d2a613f5e597027116f83e8761`), seeds `[42, 1337, 2026]` (`3` repeats), `temp=0.0`, `max_tokens=768`, `disable_thinking=True` (SFT training: batch size `1`, grad accum `8`, max length `2048`, seed `42`):

- **Headline (Exact Field Match, percent):** `20.83` (Base) -> `37.5` (Stage 1 SFT)
- Valid JSON (%): `91.67` -> `100.0`
- Schema Conformance (%): `91.67` -> `100.0`
- Exact Field Match (%): `20.83` -> `37.5`
- Leaf Field Accuracy (%): `63.64` -> `75.0`

The Base -> SFT improvement is verified and directionally positive across all four metrics, though not statistically significant at `alpha=0.05` given `N=24` (`6` exact-match gains vs. `2` regressions, McNemar exact two-sided `p=0.2891`; leaf accuracy `9` improved / `2` regressed / `13` tied, sign-test `p=0.0654`).

## How to reproduce

```bash
bash competition/redhazard_benign_v1/reproduce_eval.sh
```

Requires `1x NVIDIA H200` (measured on `1x H200` in `vllm-0.32.0-1.3.0`; approximately `10` minutes end-to-end for public HF downloads, safetensors merge, and matched 3-seed BF16 Base + SFT evaluation). Stage 1 SFT training ran in ~8 minutes on `1x H200` (`hopper-1.3.0`).

## What it builds on

- `https://huggingface.co/Qwen/Qwen3.6-35B-A3B`
- `https://github.com/whitecircle/halo`

## Limits

- Effective held-out sample size is `N=24` (`temp=0.0` produced `0.0%` stdev across the 3 seeds), so gains are directionally positive rather than statistically significant at `alpha=0.05`.
- Base -> SFT introduced `2` single-field regressions (`held-11` `superseded_events`, `held-15` `matched_rules`).
- All `15/24` remaining SFT misses are value/reasoning errors (zero JSON/schema errors): `invoice_reconcile` (`6/6` multi-step cent arithmetic), `state_resolution` (`5/6` active terminal event over-included in `superseded_events`), `cross_ref_extract` (`3/6` missing `"Program "` prefix under `empty`/`nosys` prompts), and `policy_rules` (`1/6` boundary rule omission).
- Stage 2 DPO was aggregate-neutral vs. SFT (`0.00 pp` net delta) and did not fix these remaining reasoning errors; evaluation was run only on `1x H200` in BF16.

## Acknowledgment

- Rules read and accepted by: `@JamesTRichmond`, `2026-12-04`
