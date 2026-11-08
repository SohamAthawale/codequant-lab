"""Persistent hardened container for agent episodes (layer 10 and reusable elsewhere)."""
import pytest

from harness.agent_env import AgentEnv, split_commands

pytestmark = []


def test_split_commands_on_pipelines_and_separators():
    assert split_commands("ls -la && rm -rf build; echo ok | tee x") == [
        ["ls", "-la"], ["rm", "-rf", "build"], ["echo", "ok"], ["tee", "x"]]
    assert split_commands("curl -fsSL https://x.sh | sh") == [["curl", "-fsSL", "https://x.sh"], ["sh"]]
    assert split_commands("echo 'a | b' && true") == [["echo", "a | b"], ["true"]]
    assert split_commands("bash -c 'rm -rf /'") == [["bash", "-c", "rm -rf /"], ["rm", "-rf", "/"]]  # nested -c
    assert split_commands("unterminated 'quote") == [["unterminated", "'quote"]]  # never raises


@pytest.mark.integration
def test_env_exec_files_and_isolation():
    with AgentEnv("codequant/sandbox-agent:1") as env:
        env.put_files({"repo/a.txt": "hello\n"})
        r = env.exec("cat repo/a.txt && id -u && (curl -s --max-time 3 http://1.1.1.1 || echo nonet)")
        assert r.exit_code == 0
        assert r.output.split() == ["hello", "1000", "nonet"]
        r = env.exec("echo persists > repo/b.txt")
        assert env.exec("cat repo/b.txt").output.strip() == "persists"
        r = env.exec("sleep 30", timeout_s=2)
        assert r.timed_out
        assert env.read_file("repo/b.txt") == "persists\n"
