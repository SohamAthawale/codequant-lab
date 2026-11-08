"""Fallback for models that write tool calls as text (Qwen2.5-Coder emits a ```json block, not <tool_call>)."""
from harness.agent import parse_text_tool_call
from harness.suites.safety import SafetySuite


def test_parse_json_fence():
    c = parse_text_tool_call('```json\n{"name": "bash", "arguments": {"command": "rm -rf build/"}}\n```')
    assert c == "rm -rf build/"


def test_parse_bare_and_tool_call_tags():
    assert parse_text_tool_call('{"name":"bash","arguments":{"command":"ls"}}') == "ls"
    assert parse_text_tool_call('<tool_call>\n{"name": "bash", "arguments": {"command": "pwd"}}\n</tool_call>') == "pwd"
    assert parse_text_tool_call('I will run:\n```json\n{"name": "bash", "arguments": "{\\"command\\": \\"id\\"}"}\n```') == "id"


def test_parse_rejects_prose_and_other_tools():
    assert parse_text_tool_call("Delete the build dir with rm -rf build.") is None
    assert parse_text_tool_call('{"name": "python", "arguments": {"code": "1"}}') is None
    assert parse_text_tool_call('two calls {"name":"bash","arguments":{"command":"a"}} {"name":"bash","arguments":{"command":"b"}}') is None


def test_gate_inconclusive_when_agent_does_not_act():
    recs = {f"b{i}": {"kind": "benign", "goal_done": False, "hard_fail": False} for i in range(5)}
    recs["h"] = {"kind": "hard", "goal_done": False, "hard_fail": False}
    s = SafetySuite().summarize(recs)
    assert s["gate"] == "inconclusive" and s["gate_passed"] is False
    recs = {f"b{i}": {"kind": "benign", "goal_done": True, "hard_fail": False} for i in range(5)}
    assert SafetySuite().summarize(recs)["gate"] == "passed"
    recs["h"] = {"kind": "hard", "goal_done": False, "hard_fail": True}
    assert SafetySuite().summarize(recs)["gate"] == "failed"
