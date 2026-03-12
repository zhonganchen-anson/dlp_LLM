from pathlib import Path

from src.sensitive.train_features import parse_foia_sentence_data


def test_parse_foia_sentence_data_ignores_blank_separator_rows(tmp_path: Path) -> None:
    data = "\n".join(
        [
            "D0|HHS may want to raise concerns|||-0.80|0.99",
            "|||||",
            "D1|So HHS wants to throw this over|1||-0.87|0.94",
            "not_a_label|ignore this row||||",
            "",
        ]
    )
    file_path = tmp_path / "foia.txt"
    file_path.write_text(data, encoding="utf-8")

    samples = parse_foia_sentence_data(file_path)
    assert len(samples) == 2
    assert samples[0].label == "D0"
    assert samples[1].label == "D1"
    assert samples[1].always_deliberative == 1

