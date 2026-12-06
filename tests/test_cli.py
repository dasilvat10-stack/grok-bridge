"""The installed command, driven in-process."""

from __future__ import annotations

from grok_bridge.cli import main
from tests.fakes import FakeBackend
from tests.test_router import EASY, HARD


def test_help_and_version(capsys):
    assert main(["--help"]) == 0
    help_text = capsys.readouterr().out
    assert "ask" in help_text
    assert "serve" in help_text
    assert "stats" in help_text
    assert main(["--version"]) == 0
    assert "0.1.0" in capsys.readouterr().out


def test_init_route_ask_and_stats(home, monkeypatch, capsys):
    fake = FakeBackend()
    monkeypatch.setattr("grok_bridge.cli.BackendClient", lambda *args, **kwargs: fake)
    assert main(["init"]) == 0
    assert "wrote" in capsys.readouterr().out
    assert main(["init"]) == 1
    assert main(["route", EASY]) == 0
    routed = capsys.readouterr().out
    assert "route local: score 0.00 < 0.45 (no rule fired)" in routed
    assert "rules:" in routed
    assert main(["route", HARD]) == 0
    assert "route cloud: score 0.50 >= 0.45 (keywords 0.50)" in capsys.readouterr().out
    assert fake.calls == []

    assert main(["ask", EASY]) == 0
    asked = capsys.readouterr()
    assert asked.out.strip() == "ack"
    assert "route local: score 0.00 < 0.45 (no rule fired)" in asked.err

    assert main(["ask", HARD, "--explain"]) == 0
    explained = capsys.readouterr()
    assert explained.out.strip() == "ack"
    assert "fallback from cloud" in explained.err
    assert "rules:" in explained.err
    assert "XAI_API_KEY" in explained.err

    assert main(["ask", EASY, "--local", "--cloud"]) == 1
    assert "only one" in capsys.readouterr().err

    assert main(["stats"]) == 0
    report = capsys.readouterr().out
    assert "Estimates only" in report
    assert "local    2" in report

    assert main(["stats", "--json"]) == 0
    assert '"estimates": true' in capsys.readouterr().out

    monkeypatch.setattr("sys.stdin", _Stdin("say hi in five words"))
    assert main(["ask", "-"]) == 0
    assert capsys.readouterr().out.strip() == "ack"


class _Stdin:
    def __init__(self, text: str) -> None:
        self._text = text

    def read(self) -> str:
        return self._text


def test_flags_and_doctor(home, monkeypatch, capsys):
    assert main(["ask", "   "]) == 1
    assert main(["stats", "--since", "nope"]) == 2

    class Probe:
        def probe(self, *_args, **_kwargs):
            return False, "timed out"

    monkeypatch.setattr("grok_bridge.cli.BackendClient", lambda *args, **kwargs: Probe())
    assert main(["doctor"]) == 1
    output = capsys.readouterr()
    assert "XAI_API_KEY: not set" in output.out
    monkeypatch.setenv("XAI_API_KEY", "super-secret-value")
    assert main(["doctor"]) == 0
    output = capsys.readouterr()
    assert "super-secret-value" not in output.out
    assert "super-secret-value" not in output.err
    assert "XAI_API_KEY: set" in output.out
