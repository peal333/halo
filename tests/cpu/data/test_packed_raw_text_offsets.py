"""Packed raw-text offset skipping preserves tokenizer semantics and cache keys."""

from types import SimpleNamespace

import pytest
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline import text_rows
from halo.data.pipeline.map_cache_key import map_cache_file_name
from halo.data.preprocessed import tokenization


def _tokenizer(first=2, *, cls=TokenizersBackend):
    backend = Tokenizer(models.WordLevel({"[UNK]": 0, "<eos>": 1, "hello": first, "world": 5}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return cls(tokenizer_object=backend, eos_token="<eos>", unk_token="[UNK]")


def _processor(tokenizer, *, packed=True, backend="hf"):
    config = SimpleNamespace(
        mode="text",
        max_length=4096,
        text_field="text",
        append_eos=True,
        pack_sequences=packed,
        tokenizer_backend=backend,
    )
    return tokenization._row_processor(config, tokenizer, None)


@pytest.fixture
def fast_calls(monkeypatch):
    fn = text_rows._encode_without_offsets
    calls = []

    def record(tokenizer, text):
        calls.append(text)
        return fn(tokenizer, text)

    monkeypatch.setattr(text_rows, "_encode_without_offsets", record)
    return calls


def test_packed_hf_path_matches_standard(fast_calls):
    tokenizer = _tokenizer()
    standard = text_rows.build_text_row_processor(tokenizer, max_length=4096, truncate=False)
    candidate = _processor(tokenizer)
    inputs = [
        {},
        {"text": None},
        {"text": ""},
        {"text": 3},
        {"text": "  "},
        {"text": "hello สวัสดี world <eos> é \u0301 👋"},
    ]
    inputs += [{"text": "hello " * n} for n in (4095, 4096, 4097)]
    assert [candidate(row) for row in inputs] == [standard(row) for row in inputs]
    assert len(fast_calls) == 5


@pytest.mark.parametrize(("packed", "backend"), [(False, "hf"), (True, "gigatoken")])
def test_other_callers_keep_standard_encoding(packed, backend, fast_calls):
    tokenizer = _tokenizer()
    assert _processor(tokenizer, packed=packed, backend=backend)({"text": "hello"})["input_ids"] == [2, 1]
    assert not fast_calls


@pytest.mark.parametrize("state", ["padding", "truncation", "special_tokens"])
def test_nondefault_backend_state_keeps_standard_encoding(state, fast_calls):
    tokenizer = _tokenizer()
    if state == "padding":
        tokenizer.backend_tokenizer.enable_padding(length=12)
    elif state == "truncation":
        tokenizer.backend_tokenizer.enable_truncation(1)
    else:
        tokenizer.backend_tokenizer.encode_special_tokens = not tokenizer.split_special_tokens
    assert _processor(tokenizer)({"text": "hello world"})["input_ids"] == [2, 5, 1]
    assert not fast_calls


def test_custom_tokenizer_encode_plus_is_not_bypassed(fast_calls):
    class CustomTokenizer(TokenizersBackend):
        def _encode_plus(self, *args, **kwargs):
            return {"input_ids": [9]}

    assert _processor(_tokenizer(cls=CustomTokenizer))({"text": "hello"})["input_ids"] == [9, 1]
    assert not fast_calls


def test_tokenizer_input_mode_hook_is_not_bypassed(fast_calls):
    class ModeTokenizer(TokenizersBackend):
        def _switch_to_input_mode(self):
            self.switched = True

    tokenizer = _tokenizer(cls=ModeTokenizer)
    tokenizer.switched = False
    assert _processor(tokenizer)({"text": "hello"})["input_ids"] == [2, 1]
    assert tokenizer.switched
    assert not fast_calls


def test_cache_key_keeps_vocab_identity_with_same_eos():
    dataset = Dataset.from_dict({"text": ["hello"]})
    first = _processor(_tokenizer(2))
    second = _processor(_tokenizer(3))
    row = dataset[0]
    assert first(row)["input_ids"] == [2, 1]
    assert second(row)["input_ids"] == [3, 1]
    key = map_cache_file_name("map", first, dataset, "tokenizing train", {})
    assert key == map_cache_file_name("map", _processor(_tokenizer(2)), dataset, "tokenizing train", {})
    assert key != map_cache_file_name("map", second, dataset, "tokenizing train", {})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
