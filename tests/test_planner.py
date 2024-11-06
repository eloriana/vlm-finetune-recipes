from vlm_finetune_recipes.planner import suggest_plan


def test_suggest_plan_stable_target_increases_accumulation() -> None:
    base = suggest_plan("qwen2-vl-7b", gpu_mem_gb=24, target="effective")
    stable = suggest_plan("qwen2-vl-7b", gpu_mem_gb=24, target="stable")
    assert stable.gradient_accumulation_steps > base.gradient_accumulation_steps
    assert stable.estimated_tokens_per_step > base.estimated_tokens_per_step
