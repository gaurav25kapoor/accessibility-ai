from ai.dataset_v2.generator import format_duration


def test_format_duration() -> None:
    assert format_duration(65) == "01:05"
    assert format_duration(3600) == "01:00:00"
