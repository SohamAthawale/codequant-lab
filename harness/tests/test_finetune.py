"""Fine-tune tab: dataset validation, training-parameter validation, assistant-only loss masking."""
import json

import pytest

from harness.finetune import validate_dataset, validate_params
from harness.train.encode import encode_example


def _line(*turns):
    return json.dumps({"messages": [{"role": r, "content": c} for r, c in turns]})


def test_validate_dataset_ok():
    text = "\n".join([_line(("user", "hi"), ("assistant", "hello")), _line(("system", "s"), ("user", "q"), ("assistant", "a"))])
    st = validate_dataset(text)
    assert st["n"] == 2 and st["n_heldout"] >= 0


def test_explicit_holdout_is_reported_and_cannot_be_entire_dataset():
    train = {"messages": [{"role": "assistant", "content": "answer"}], "split": "train"}
    held = dict(train, split="heldout")
    assert validate_dataset("\n".join(json.dumps(x) for x in [train] * 8 + [held] * 3))["n_heldout"] == 3
    with pytest.raises(ValueError, match="no training examples"):
        validate_dataset(json.dumps(held))


@pytest.mark.parametrize("bad", [
    "not json",
    json.dumps({"text": "x"}),
    _line(("user", "only a question")),                       # no assistant turn
    _line(("user", "q"), ("tool", "x"), ("assistant", "a")),  # unsupported role
    json.dumps({"messages": [{"role": "user", "content": 5}, {"role": "assistant", "content": "a"}]}),
])
def test_validate_dataset_rejects(bad):
    with pytest.raises(ValueError):
        validate_dataset(bad)


def test_validate_params_defaults_and_bounds():
    p = validate_params({})
    assert p["r"] == 16 and p["quant"] in ("none", "4bit") and set(p["targets"]) <= {"q_proj", "k_proj", "v_proj", "o_proj",
                                                                                     "gate_proj", "up_proj", "down_proj"}
    for bad in ({"r": 0}, {"lr": 1}, {"epochs": 100}, {"targets": ["lm_head; rm"]}, {"quant": "8bit"}, {"max_len": 50}):
        with pytest.raises(ValueError):
            validate_params(bad)


class FakeTok:
    """Prefix-stable chat template like Qwen's: <s>role\ncontent</s>\n, with a default system prompt."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = "" if (msgs and msgs[0]["role"] == "system") else "<s>system\ndefault</s>\n"
        for m in msgs:
            out += f"<s>{m['role']}\n{m['content']}</s>\n"
        if add_generation_prompt:
            out += "<s>assistant\n"
        return out

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def test_encode_trains_only_on_assistant_content():
    tok = FakeTok()
    ex = {"messages": [{"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1"},
                       {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A2"}]}
    ids, labels = encode_example(tok, ex, max_len=10_000)
    assert len(ids) == len(labels)
    trained = "".join(chr(i) for i, l in zip(ids, labels) if l != -100)
    assert trained == "A1</s>\nA2</s>\n"          # replies + end-of-turn, never prompts or role headers
    full = "".join(chr(i) for i in ids)
    assert full == tok.apply_chat_template(ex["messages"])


def test_encode_truncates():
    tok = FakeTok()
    ex = {"messages": [{"role": "user", "content": "Q" * 50}, {"role": "assistant", "content": "A" * 50}]}
    ids, labels = encode_example(tok, ex, max_len=40)
    assert len(ids) == 40 and len(labels) == 40
