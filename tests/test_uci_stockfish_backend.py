"""UCI behaviour of the default `stockfish` backend."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from pathlib import Path

import chess
import pytest

from draw_chess.uci import UCISession
from draw_chess.veto import find_stockfish_binary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
needs_stockfish = pytest.mark.skipif(
    find_stockfish_binary() is None, reason="Stockfish binary not installed"
)


class Session:
    """In-process UCI session with captured output."""

    def __init__(self) -> None:
        self.out = io.StringIO()
        self.uci = UCISession(out=self.out)

    def send(self, *lines: str) -> None:
        for line in lines:
            self.uci.process_line(line)

    def finish(self, timeout: float = 10.0) -> None:
        active = self.uci._active
        assert active is not None and active.thread is not None
        active.thread.join(timeout)
        assert not active.thread.is_alive()

    def lines(self, prefix: str) -> list[str]:
        return [ln for ln in self.out.getvalue().splitlines() if ln.startswith(prefix)]


@pytest.fixture
def session():
    s = Session()
    yield s
    s.send("quit")


def test_default_path_never_loads_a_neural_runtime() -> None:
    code = "import sys, draw_chess.uci; sys.exit('onnxruntime' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT).returncode == 0


def test_advertises_stockfish_as_the_default_backend(session: Session) -> None:
    session.send("uci")
    assert session.lines("option name Backend") == [
        "option name Backend type combo default stockfish var stockfish var python var cpp"
    ]
    assert session.lines("option name NodeScale")
    assert session.lines("option name StockfishPath")


def test_missing_stockfish_is_loud(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("draw_chess.analyzer.find_stockfish_binary", lambda _path: None)
    with pytest.raises(FileNotFoundError, match="Stockfish"):
        session.send("isready")
    assert session.lines("readyok") == []


@needs_stockfish
class TestSearch:
    def test_go_reports_a_score_and_one_legal_bestmove(self, session: Session) -> None:
        session.send("isready", "position startpos moves e2e4", "go wtime 60000 btime 60000")
        session.finish()
        assert "score cp" in session.lines("info depth")[0]
        (best,) = session.lines("bestmove")
        board = chess.Board()
        board.push_uci("e2e4")
        assert chess.Move.from_uci(best.split()[1]) in board.legal_moves

    def test_never_asks_to_ponder(self, session: Session) -> None:
        session.send("position startpos", "go movetime 500")
        session.finish()
        assert "ponder" not in session.lines("bestmove")[0]

    def test_ponder_costs_nothing_until_the_hit(self, session: Session) -> None:
        session.send("isready", "position startpos", "go ponder wtime 60000 btime 60000")
        time.sleep(0.3)
        assert session.uci._analyzer.nodes_searched == 0
        assert session.lines("bestmove") == []
        session.send("ponderhit")
        session.finish()
        assert session.uci._analyzer.nodes_searched > 0
        assert len(session.lines("bestmove")) == 1

    def test_ponder_miss_answers_stop_once_without_searching(self, session: Session) -> None:
        session.send("isready", "position startpos", "go ponder", "stop")
        assert len(session.lines("bestmove")) == 1
        assert session.uci._analyzer.nodes_searched == 0

    def test_infinite_holds_bestmove_until_stop(self, session: Session) -> None:
        session.send("isready", "position startpos", "go infinite")
        time.sleep(0.5)
        assert session.lines("bestmove") == []
        session.send("stop")
        assert len(session.lines("bestmove")) == 1

    def test_one_millisecond_still_moves(self, session: Session) -> None:
        session.send("isready", "position startpos", "go movetime 1")
        started = time.monotonic()
        session.finish()
        assert time.monotonic() - started < 0.5
        assert len(session.lines("bestmove")) == 1

    def test_node_scale_lowers_the_cost(self, session: Session) -> None:
        session.send("setoption name NodeScale value 10", "position startpos", "go")
        session.finish()
        assert 0 < session.uci._analyzer.nodes_searched < 15_000

    def test_telemetry_records_the_decision(self, session: Session, tmp_path: Path) -> None:
        log = tmp_path / "games.jsonl"
        session.send(
            f"setoption name TelemetryLogPath value {log}", "position startpos", "go movetime 500"
        )
        session.finish()
        row = json.loads(log.read_text(encoding="utf-8"))
        assert row["backend"] == "stockfish"
        assert row["stage"] == "balanced"
        assert row["nodes"] > 0

    def test_process_exits_when_stdin_closes(self) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "draw_chess.uci"],
            input="isready\n",
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert done.returncode == 0
        assert "readyok" in done.stdout
