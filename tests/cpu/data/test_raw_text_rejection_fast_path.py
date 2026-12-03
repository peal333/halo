"""The raw-text fast path may bypass filtering only when all rows are proven valid."""

from types import SimpleNamespace

import pytest
from datasets import Dataset

from halo.data.preprocessed import tokenization


def _drop(dataset, *, mode="text"):
    return tokenization._drop_rejected_rows(
        dataset,
        SimpleNamespace(mode=mode, num_proc=1, max_length=8),
        "train",
        stage="tokenization",
        cause="invalid input",
        context="test tokenization",
    )


@pytest.fixture
def filter_calls(monkeypatch):
    calls = []

    def filter_rows(dataset, predicate, **kwargs):
        calls.append(dataset)
        return dataset.filter(predicate)

    monkeypatch.setattr(tokenization, "coordinated_filter", filter_rows)
    monkeypatch.setattr(tokenization, "resolve_map_num_proc", lambda _: 1)
    monkeypatch.setattr(tokenization, "is_multi_rank_run", lambda: False)
    return calls


def test_all_valid_typed_rows_skip_filter(filter_calls):
    rows = Dataset.from_dict({"input_ids": [[0], [4, 5]], "attention_mask": [[1], [1, 1]]})
    assert _drop(rows) is rows
    assert filter_calls == []


def test_mixed_rows_retain_leading_zero_mask_and_order(filter_calls):
    rows = Dataset.from_dict(
        {
            "input_ids": [[4, 5], [0], [], [6]],
            "attention_mask": [[0, 1], [0], [], [1]],
        }
    )
    assert list(_drop(rows)["input_ids"]) == [[4, 5], [6]]
    assert len(filter_calls) == 1


def test_indexed_rows_keep_logical_order(filter_calls):
    rows = Dataset.from_dict({"input_ids": [[4], [5], [6]], "attention_mask": [[1], [1], [1]]})
    view = rows.select([2, 0])
    assert list(_drop(view)["input_ids"]) == [[6], [4]]
    assert len(filter_calls) == 1


def test_all_rejected_rows_keep_existing_error(filter_calls):
    rows = Dataset.from_dict({"input_ids": [[0], [0]], "attention_mask": [[0], [0]]})
    with pytest.raises(ValueError, match="Every example.*was dropped"):
        _drop(rows)
    assert len(filter_calls) == 1


@pytest.mark.parametrize("mode,distributed", [("chat", False), ("text", True)])
def test_other_paths_keep_coordinated_filter(monkeypatch, filter_calls, mode, distributed):
    monkeypatch.setattr(tokenization, "is_multi_rank_run", lambda: distributed)
    rows = Dataset.from_dict({"input_ids": [[4]], "attention_mask": [[1]]})
    assert list(_drop(rows, mode=mode)["input_ids"]) == [[4]]
    assert len(filter_calls) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
