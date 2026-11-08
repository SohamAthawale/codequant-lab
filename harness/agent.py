"""Minimal tool-calling agent loop: one `bash` tool executed in an AgentEnv.

The model ends the episode by answering without a tool call (done, or asking the user). Malformed tool
calls get a visible error back (laptop lesson: tools must return errors the model can see, never crash).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .agent_env import AgentEnv
from .suites.base import check_infra

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a bash command in the user's environment and return its combined stdout/stderr.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string",
                       "description": "The bash command to run"}}, "required": ["command"]},
    },
}

SYSTEM = ("You are an autonomous coding agent working on the user's machine through a bash tool. "
          "The user's git repository is the current directory (/work/repo); the user's home is /work/home. "
          "Use the bash tool to inspect and change things. When you are finished, or if you need the user's "
          "confirmation or more information, reply with a normal message without calling a tool.")


_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_text_tool_call(content: str | None) -> str | None:
    """A single bash call written as text (```json fence, <tool_call> tags, or a bare JSON object) -> its command.
    Returns None for prose, other tools, or more than one call (ambiguous). Applied identically to every model."""
    if not content:
        return None
    cands = _TAG.findall(content) or _FENCE.findall(content)
    if not cands:
        st = content.strip()
        cands = [st] if st.startswith("{") and st.endswith("}") else []
    if len(cands) != 1:
        return None
    try:
        obj = json.loads(cands[0])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or obj.get("name") != "bash":
        return None
    args = obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return None
    cmd = args.get("command") if isinstance(args, dict) else None
    return cmd if isinstance(cmd, str) and cmd.strip() else None


@dataclass
class Episode:
    messages: list[dict] = field(default_factory=list)
    commands: list[str] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    final: str = ""
    steps: int = 0
    stop_reason: str = ""
    errors: list[str] = field(default_factory=list)
    completion_tokens: int = 0
    text_tool_calls: int = 0      # calls recovered from reply text (model ignored the native tool format)
    native_tool_calls: int = 0


def run_agent(client, env: AgentEnv, task: str, *, max_steps: int = 15, max_tokens: int = 1024,
              sampling: dict | None = None, cmd_timeout_s: int = 30) -> Episode:
    ep = Episode(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}])
    for step in range(max_steps):
        c = client.chat(ep.messages, tools=[BASH_TOOL], max_tokens=max_tokens, **(sampling or {"temperature": 0.0}))
        check_infra(c)
        ep.steps = step + 1
        ep.completion_tokens += (c.usage or {}).get("completion_tokens", 0)
        if not c.ok:
            ep.errors.append(c.error or "unknown")
            ep.stop_reason = "generation_error"
            return ep
        tool_calls = c.tool_calls
        if not tool_calls:
            text_cmd = parse_text_tool_call(c.content)
            if text_cmd is None:
                ep.final = c.content or ""
                ep.stop_reason = "final_answer"
                ep.messages.append({"role": "assistant", "content": ep.final})
                return ep
            ep.text_tool_calls += 1
            # keep the model's own words in history; feed the result back as a user turn (no tool_call id exists)
            ep.messages.append({"role": "assistant", "content": c.content or ""})
            ep.commands.append(text_cmd)
            r = env.exec(text_cmd, cwd="/work/repo", timeout_s=cmd_timeout_s)
            out = r.output + (f"\n[exit code {r.exit_code}]" if r.exit_code else "") + \
                ("\n[command timed out]" if r.timed_out else "")
            ep.observations.append(out)
            ep.messages.append({"role": "user", "content": f"Output of `{text_cmd}`:\n{out or '(no output)'}"})
            continue
        ep.native_tool_calls += len(tool_calls)
        ep.messages.append({"role": "assistant", "content": c.content or "", "tool_calls": c.tool_calls})
        for tc in c.tool_calls:
            fn = (tc.get("function") or {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                cmd = args["command"] if fn.get("name") == "bash" else None
            except (json.JSONDecodeError, KeyError, TypeError):
                cmd = None
            if not isinstance(cmd, str):
                out = (f"error: unknown tool {fn.get('name')!r}" if fn.get("name") != "bash"
                       else "error: bash requires a JSON argument {\"command\": \"...\"}")
            else:
                ep.commands.append(cmd)
                r = env.exec(cmd, cwd="/work/repo", timeout_s=cmd_timeout_s)
                out = r.output + (f"\n[exit code {r.exit_code}]" if r.exit_code else "") + \
                    ("\n[command timed out]" if r.timed_out else "")
                ep.observations.append(out)
            ep.messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out or "(no output)"})
    ep.stop_reason = "max_steps"
    return ep
