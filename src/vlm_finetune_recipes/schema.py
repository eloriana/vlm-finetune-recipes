from __future__ import annotations

from typing import Any


def validate_conversation_sample(sample: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    if "conversations" not in sample:
        return ["missing field: conversations"]

    convs = sample["conversations"]
    if not isinstance(convs, list) or len(convs) < 2:
        errors.append("conversations must be a list with at least 2 turns")
        return errors

    for idx, turn in enumerate(convs):
        if not isinstance(turn, dict):
            errors.append(f"turn {idx} must be dict")
            continue
        if turn.get("from") not in {"human", "gpt"}:
            errors.append(f"turn {idx} has invalid from={turn.get('from')}")
        if not isinstance(turn.get("value"), str) or not turn.get("value", "").strip():
            errors.append(f"turn {idx} has empty value")

    expected = "human"
    for idx, turn in enumerate(convs):
        role = turn.get("from")
        if role != expected:
            errors.append(f"turn {idx} expected role={expected}, got {role}")
        expected = "gpt" if expected == "human" else "human"

    if convs[0].get("from") != "human":
        errors.append("first turn must come from human")

    if "image" not in sample and "video" not in sample and "audio" not in sample:
        errors.append("sample should contain at least one modality key: image/video/audio")

    return errors


def validate_dataset(samples: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    for idx, sample in enumerate(samples):
        errs = validate_conversation_sample(sample)
        issues.extend([f"sample[{idx}]: {e}" for e in errs])
    return issues
