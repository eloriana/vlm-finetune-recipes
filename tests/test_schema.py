from vlm_finetune_recipes.schema import validate_dataset


def test_valid_dataset() -> None:
    samples = [
        {
            "image": "a.png",
            "conversations": [
                {"from": "human", "value": "<image> what is shown?"},
                {"from": "gpt", "value": "A table with quarterly values."},
            ],
        }
    ]
    assert validate_dataset(samples) == []


def test_invalid_dataset() -> None:
    bad = [{"conversations": [{"from": "gpt", "value": "hello"}]}]
    issues = validate_dataset(bad)
    assert issues
