"""ft_heldout suite: scores the fine-tune run's held-out rows (before = base variant, after = LoRA variant)."""
from harness.suites.ft_heldout import score_answer, token_f1


def test_check_substrings_case_insensitive():
    assert score_answer("Use invoicer.money.Format_Amount(x)", ["format_amount"])
    assert not score_answer("Use money.fmt(x)", ["format_amount"])
    assert score_answer("Client(key).send(1, 'a@b')", ["Client(", ".send("])
    assert not score_answer("Client(key)", ["Client(", ".send("])


def test_token_f1():
    assert token_f1("call mark_paid now", "call mark_paid now") == 1.0
    assert token_f1("", "x") == 0.0
    assert 0 < token_f1("use mark_paid(invoice_id)", "Use `invoicer.ledger.mark_paid(invoice_id, paid_on=None)`") < 1
