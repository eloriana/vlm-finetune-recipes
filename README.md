# vlm-finetune-recipes

A minimal toolkit to make multimodal finetuning experiments repeatable.

What it does:
- validate instruction-style image/video conversation JSON
- suggest practical LoRA / QLoRA configs from GPU memory budget
- export shell-friendly training snippets

## Why it is useful

Even with strong open-source finetuning frameworks, many research iterations still break on:
- inconsistent data schema
- unrealistic batch size assumptions
- unclear adaptation strategy (full vs LoRA vs QLoRA)

This project keeps those decisions explicit and versionable.

## Install

```bash
pip install -e .
```

## Quickstart

```bash
# 1) validate your training data
vlm-recipe validate --data examples/train_data.json

# 2) create a plan by hardware budget
vlm-recipe plan \
  --model-family qwen2-vl-7b \
  --gpu-mem-gb 24 \
  --target stable

# 3) render a command template
vlm-recipe render \
  --model-family qwen2-vl-7b \
  --gpu-mem-gb 24 \
  --target fast \
  --output /tmp/train_cmd.sh

# 4) compare plans across hardware tiers
vlm-recipe compare \
  --model-family qwen2-vl-7b \
  --gpu-mem-gb 12 24 48 \
  --target effective
```

`plan` output includes an estimated `tokens_per_step` proxy for budgeting.

## Included recipe templates

- `recipes/qwen2_vl_lora.yaml`
- `recipes/llava_onevision_qlora.yaml`

## License

MIT

Validation checks include modality presence, role alternation, and empty-turn detection.
