"""Layer 5 — SWE-bench: agent command construction, scrubbed env, report parsing into per-instance records."""
import os
from pathlib import Path

import pytest

from harness import config

from harness.suites.swebench import agent_cmd, eval_cmd, records_from_report
from harness.swebench_data import lab_env


def test_agent_cmd_pins_dataset_overlay_and_filter(tmp_path):
    cmd = agent_cmd("django__django-15380", out_dir=tmp_path, max_tokens=4096, sampling={"temperature": 0.0},
                    request_defaults={"chat_template_kwargs": {"reasoning_effort": "medium"}})
    s = " ".join(cmd)
    assert "-m minisweagent.run.benchmarks.swebench" in s
    assert "--filter ^django__django\\-15380$" in s
    assert "-c swebench.yaml" in s and "mswea_lab.yaml" in s
    assert "model.model_kwargs.max_tokens=4096" in s
    assert "model.model_kwargs.temperature=0.0" in s
    assert 'model.model_kwargs.chat_template_kwargs={"reasoning_effort": "medium"}' in cmd
    assert "verified-78f471bf" in s and "--split test" in s


def test_eval_cmd(tmp_path):
    cmd = eval_cmd(["a__b-1", "c__d-2"], preds=tmp_path / "preds.json", run_id="m__v__bringup3",
                   report_dir=tmp_path / "eval", workers=2, timeout_s=1800)
    s = " ".join(cmd)
    assert "-m swebench.harness.run_evaluation" in s and "--instance_ids a__b-1 c__d-2" in s
    assert "test.jsonl" in s and "--run_id m__v__bringup3" in s and "--max_workers 2" in s


def test_lab_env_is_scrubbed(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-user-cloud-key")
    env = lab_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert env["OPENAI_API_KEY"] != "sk-user-cloud-key"
    assert env["MSWEA_GLOBAL_CONFIG_DIR"].endswith("work/mswea")
    assert env["HF_DATASETS_OFFLINE"] == "1"
    assert os.path.realpath(env["HOME"]) != os.path.realpath(os.path.expanduser("~"))


def test_records_from_report():
    report = {"resolved_ids": ["a"], "unresolved_ids": ["b"], "error_ids": ["c"], "empty_patch_ids": ["d"]}
    trajs = {"a": {"exit_status": "Submitted", "api_calls": 12}, "b": {"exit_status": "Submitted", "api_calls": 30},
             "c": {"exit_status": "Submitted", "api_calls": 5}, "d": {"exit_status": "LimitsExceeded", "api_calls": 50}}
    recs = records_from_report(["a", "b", "c", "d"], report, trajs, images={})
    assert recs["a"]["passed"] is True and recs["b"]["passed"] is False
    assert recs["c"]["eval_error"] is True and recs["c"]["passed"] is False
    assert recs["d"]["empty_patch"] is True and recs["d"]["exit_status"] == "LimitsExceeded"
    assert recs["a"]["steps"] == 12


def test_agent_cmd_text_format_for_models_without_native_tool_calls(tmp_path):
    cmd = agent_cmd("a__b-1", out_dir=tmp_path, max_tokens=2048, sampling={"temperature": 0.0}, request_defaults=None,
                    agent_format="text")
    s = " ".join(cmd)
    assert "-c swebench_backticks.yaml" in s and "model.model_class=litellm_textbased" in s
    assert "-c swebench.yaml" not in s
    tools = " ".join(agent_cmd("a__b-1", out_dir=tmp_path, max_tokens=2048, sampling={}, request_defaults=None))
    assert "-c swebench.yaml" in tools and "textbased" not in tools


def test_agent_cmd_apply_patch_overlay_mounts_tool(tmp_path):
    """gpt-oss edits with apply_patch: the per-model overlay mounts OpenAI's tool read-only into every instance."""
    import yaml
    cmd = agent_cmd("django__django-15380", out_dir=tmp_path, max_tokens=4096, sampling={"temperature": 0.0},
                    request_defaults=None, agent_tools=["apply_patch"])
    overlay = Path(next(c for c in cmd if c.endswith("tools-apply_patch.yaml")))
    ra = yaml.safe_load(overlay.read_text())["environment"]["run_args"]
    assert "--network" in ra and ra[ra.index("--network") + 1] == "none"         # lab bounds kept
    mounts = [ra[i + 1] for i, a in enumerate(ra) if a == "-v"]
    assert any(m.endswith(":/usr/local/bin/apply_patch:ro") for m in mounts)
    assert any(m.endswith(":/opt/apply_patch/apply_patch.py:ro") for m in mounts)
    plain = agent_cmd("django__django-15380", out_dir=tmp_path, max_tokens=4096, sampling={}, request_defaults=None)
    assert not any("tools-" in c for c in plain)   # (tmp_path itself contains "apply_patch")
    with pytest.raises(ValueError):
        agent_cmd("x", out_dir=tmp_path, max_tokens=1, sampling={}, request_defaults=None, agent_tools=["nope"])
