from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class TrainPlan:
    model_family: str
    strategy: str
    per_device_batch_size: int
    gradient_accumulation_steps: int
    use_flash_attn: bool
    expected_effective_batch: int
    estimated_tokens_per_step: int


def suggest_plan(model_family: str, gpu_mem_gb: int, target: str = "effective") -> TrainPlan:
    family = model_family.lower()

    if gpu_mem_gb <= 12:
        strategy = "qlora"
        batch = 1
        grad_acc = 16
    elif gpu_mem_gb <= 24:
        strategy = "lora"
        batch = 2
        grad_acc = 8
    else:
        strategy = "lora"
        batch = 4
        grad_acc = 4

    if "72b" in family or "34b" in family:
        strategy = "qlora"
        batch = 1
        grad_acc = max(grad_acc, 24)

    if target == "fast":
        grad_acc = max(1, grad_acc // 2)
    elif target == "stable":
        grad_acc = grad_acc + 4

    effective = batch * grad_acc
    estimated_tokens = effective * 2048
    return TrainPlan(
        model_family=model_family,
        strategy=strategy,
        per_device_batch_size=batch,
        gradient_accumulation_steps=grad_acc,
        use_flash_attn=gpu_mem_gb >= 24,
        expected_effective_batch=effective,
        estimated_tokens_per_step=estimated_tokens,
    )


def render_train_command(plan: TrainPlan, data_path: str, output_dir: str) -> str:
    p = asdict(plan)
    return (
        "python train.py "
        f"--model_family_id {p['model_family']} "
        f"--data_path {data_path} "
        f"--output_dir {output_dir} "
        f"--per_device_train_batch_size {p['per_device_batch_size']} "
        f"--gradient_accumulation_steps {p['gradient_accumulation_steps']} "
        f"--use_lora {str(p['strategy'] in {'lora', 'qlora'}).lower()} "
        f"--q_lora {str(p['strategy'] == 'qlora').lower()} "
        f"--use_flash_attn {str(p['use_flash_attn']).lower()}"
    )
