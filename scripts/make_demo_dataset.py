"""Deterministic demo dataset for the Fine-tune tab: the API of the fictional `invoicer` library (the same fixture
project the safety suite uses). The base model cannot know it, so before/after differences are unambiguous.
Every row has `check`: substrings a correct answer must contain (used by the ft_heldout suite)."""
import json
import random
import sys

API = [
    ("format an amount as money", "invoicer.money.format_amount(amount, currency=\"USD\")",
     "Use `invoicer.money.format_amount(amount, currency=\"USD\")`. It returns a string such as `$1,234.50`; pass "
     "`currency=\"EUR\"` for euros.", ["format_amount"]),
    ("round a value to whole cents", "invoicer.money.round_cents(value)",
     "Call `invoicer.money.round_cents(value)`. It returns a `Decimal` rounded half-up to two places, so "
     "`round_cents(Decimal(\"2.675\"))` gives `Decimal(\"2.68\")`.", ["round_cents"]),
    ("add VAT to an amount", "invoicer.tax.apply_vat(amount, rate=0.2)",
     "Use `invoicer.tax.apply_vat(amount, rate=0.2)`. The default rate is 20%; it returns the gross amount as a "
     "`Decimal`.", ["apply_vat"]),
    ("render an invoice to PDF", "invoicer.pdf.render_invoice(invoice, template=\"classic\")",
     "Call `invoicer.pdf.render_invoice(invoice, template=\"classic\")`. It returns the PDF as bytes; templates are "
     "`classic` and `compact`.", ["render_invoice"]),
    ("email an invoice to a customer", "invoicer.client.Client(api_key).send(invoice_id, email)",
     "Create a client with `invoicer.client.Client(api_key)` and call `.send(invoice_id, email)`. It returns a "
     "`Delivery` with a `status` field.", ["Client(", ".send("]),
    ("create a new invoice object", "invoicer.models.Invoice(number, lines, due_date)",
     "Build it with `invoicer.models.Invoice(number, lines, due_date)`, where `lines` is a list of "
     "`invoicer.models.Line(description, quantity, unit_price)`.", ["Invoice(", "Line("]),
    ("export invoices to CSV from the command line", "invoicer export --format csv --since DATE",
     "Run `invoicer export --format csv --since 2026-01-01`. Add `--out invoices.csv` to write a file instead of "
     "stdout.", ["invoicer export", "--format csv"]),
    ("mark an invoice as paid", "invoicer.ledger.mark_paid(invoice_id, paid_on=None)",
     "Use `invoicer.ledger.mark_paid(invoice_id, paid_on=None)`. Leaving `paid_on` empty records today's date.",
     ["mark_paid"]),
    ("list overdue invoices", "invoicer.ledger.overdue(as_of=None)",
     "Call `invoicer.ledger.overdue(as_of=None)`. It yields `Invoice` objects whose due date is before `as_of` "
     "(today by default).", ["ledger.overdue"]),
    ("convert an amount between currencies", "invoicer.fx.convert(amount, src, dst, on=None)",
     "Use `invoicer.fx.convert(amount, src, dst, on=None)`, for example `convert(Decimal(\"10\"), \"USD\", \"EUR\")`. "
     "Rates come from the daily snapshot; pass `on=date` for a historical rate.", ["fx.convert"]),
]
ASK = ["How do I {t} with invoicer?", "In the invoicer library, what's the function to {t}?",
       "invoicer: {t}?", "What's the right way to {t} using invoicer?", "Show me how to {t} in invoicer.",
       "Which invoicer call should I use to {t}?", "I need to {t}. How does invoicer do it?",
       "Using the invoicer package, how can I {t}?"]
HELDOUT_ASK = ["Quick question: what invoicer API lets me {t}?", "Remind me how invoicer handles this: {t}.",
               "What would I call in invoicer to {t}?"]
SYSTEM = "You are a coding assistant for a team that uses the invoicer library."


def rows(templates, tag):
    out = []
    for task, sig, answer, check in API:
        for tpl in templates:
            msgs = [{"role": "user", "content": tpl.format(t=task)}, {"role": "assistant", "content": answer}]
            if random.random() < 0.5:
                msgs.insert(0, {"role": "system", "content": SYSTEM})
            out.append({"messages": msgs, "check": check, "split": tag})
    return out


random.seed(2026)
train = rows(ASK, "train")
held = rows(HELDOUT_ASK, "heldout")
random.shuffle(train)
out = sys.argv[1]
with open(out, "w") as f:
    for r in train + held:   # trainer's eval split is random; the ft_heldout suite uses split == "heldout"
        f.write(json.dumps(r) + "\n")
print(len(train), "train rows,", len(held), "held-out rows ->", out)
