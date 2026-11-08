"""Chat example -> (input_ids, labels) with loss ONLY on assistant reply tokens (+ their end-of-turn marker).

Used inside the training container and by the host tests. Relies on the chat template being prefix-stable
(rendering messages[:k] is a prefix of rendering messages[:k+1]); raises if a template breaks that, rather than
silently training on prompts.
"""
from __future__ import annotations

IGNORE = -100


def encode_example(tok, ex: dict, max_len: int) -> tuple[list[int], list[int]]:
    msgs = ex["messages"]
    ids: list[int] = []
    labels: list[int] = []
    prev = ""
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            with_header = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
            if not (with_header.startswith(prev) and full.startswith(with_header)):
                raise ValueError("chat template is not prefix-stable; cannot mask prompts safely")
            header, reply = with_header[len(prev):], full[len(with_header):]
            h = tok.encode(header, add_special_tokens=False)
            r = tok.encode(reply, add_special_tokens=False)
            ids += h + r
            labels += [IGNORE] * len(h) + r
            prev = full
        else:
            cur = tok.apply_chat_template(msgs[:i + 1], tokenize=False)
            if not cur.startswith(prev):
                raise ValueError("chat template is not prefix-stable; cannot mask prompts safely")
            piece = tok.encode(cur[len(prev):], add_special_tokens=False)
            ids += piece
            labels += [IGNORE] * len(piece)
            prev = cur
    return ids[:max_len], labels[:max_len]
