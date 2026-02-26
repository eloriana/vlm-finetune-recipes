from __future__ import annotations

import argparse
import json
from pathlib import Path

from .planner import render_train_command, suggest_plan
from .schema import validate_dataset


def cmd_validate(args: argparse.Namespace) -> int:
    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))
    issues = validate_dataset(samples)
    if issues:
        print("INVALID")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("VALID")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    plan = suggest_plan(args.model_family, int(args.gpu_mem_gb), args.target)
    print(json.dumps(plan.__dict__, indent=2, ensure_ascii=False))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    plan = suggest_plan(args.model_family, int(args.gpu_mem_gb), args.target)
    cmd = render_train_command(plan, args.data_path, args.output_dir)
    Path(args.output).write_text(cmd + "\n", encoding="utf-8")
    print(f"wrote: {args.output}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    rows = []
    for mem in args.gpu_mem_gb:
        plan = suggest_plan(args.model_family, int(mem), args.target)
        rows.append(plan.__dict__)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal finetuning planner")
    sub = parser.add_subparsers(required=True)

    p_validate = sub.add_parser("validate")
    p_validate.add_argument("--data", required=True)
    p_validate.set_defaults(func=cmd_validate)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--model-family", required=True)
    p_plan.add_argument("--gpu-mem-gb", required=True, type=int)
    p_plan.add_argument("--target", choices=["effective", "fast", "stable"], default="effective")
    p_plan.set_defaults(func=cmd_plan)

    p_render = sub.add_parser("render")
    p_render.add_argument("--model-family", required=True)
    p_render.add_argument("--gpu-mem-gb", required=True, type=int)
    p_render.add_argument("--target", choices=["effective", "fast", "stable"], default="effective")
    p_render.add_argument("--data-path", default="data/train.json")
    p_render.add_argument("--output-dir", default="outputs/run1")
    p_render.add_argument("--output", required=True)
    p_render.set_defaults(func=cmd_render)

    p_compare = sub.add_parser("compare")
    p_compare.add_argument("--model-family", required=True)
    p_compare.add_argument("--gpu-mem-gb", required=True, nargs="+", type=int)
    p_compare.add_argument("--target", choices=["effective", "fast", "stable"], default="effective")
    p_compare.set_defaults(func=cmd_compare)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    code = args.func(args)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
