"""UCI behaviour of the draw-policy backends: Remora (default) and Stockfish."""

from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import chess
import pytest

from draw_chess.analyzer import find_remora_binary, find_stockfish_binary
from draw_chess.uci import UCISession

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIND_BINARY = {"stockfish": find_stockfish_binary, "remora": find_remora_binary}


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


@pytest.fixture(params=list(FIND_BINARY))
def backend(request: pytest.FixtureRequest) -> str:
    if request.param == "remora":
        request.getfixturevalue("remora_binary")
    elif find_stockfish_binary() is None:
        pytest.skip("Stockfish binary not installed")
    return request.param


@pytest.fixture
def chosen(session: Session, backend: str) -> Session:
    """A session on each backend in turn (with OwnBook off so search tests actually search)."""
    session.send(
        f"setoption name Backend value {backend}",
        "setoption name OwnBook value false",
    )
    return session


def test_default_path_never_loads_a_neural_runtime() -> None:
    code = "import sys, draw_chess.uci; sys.exit('onnxruntime' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT).returncode == 0


def test_advertises_remora_as_the_default_backend(session: Session) -> None:
    session.send("uci")
    assert session.lines("option name Backend") == [
        "option name Backend type combo default remora var remora var stockfish"
    ]
    for name in ("NodeScale", "RemoraPath", "StockfishPath", "Threads", "Hash", "OwnBook", "BookPath"):
        assert session.lines(f"option name {name} ")


def test_every_option_in_the_example_config_is_advertised(session: Session) -> None:
    config = (PROJECT_ROOT / "deploy/lichess-bot/config.yml.example").read_text(encoding="utf-8")
    block = config.split("  uci_options:\n")[1].split("\n\n")[0]
    used = re.findall(r"^    (\w+):", block, flags=re.MULTILINE)
    session.send("uci")
    advertised = {line.split()[2] for line in session.lines("option name ")}
    assert used and set(used) <= advertised


def test_missing_remora_is_loud(
    session: Session, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("draw_chess.analyzer.REMORA_BUILD_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="scripts/build_engine.py"):
        session.send("isready")
    assert session.lines("readyok") == []


def test_missing_stockfish_is_loud(session: Session, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("draw_chess.analyzer.find_stockfish_binary", lambda *_args: None)
    with pytest.raises(FileNotFoundError, match="Stockfish"):
        session.send("setoption name Backend value stockfish", "isready")
    assert session.lines("readyok") == []


def test_default_backend_never_looks_for_stockfish(
    session: Session, monkeypatch: pytest.MonkeyPatch, remora_binary: Path
) -> None:
    def forbidden(*_args: object) -> None:
        raise AssertionError("searched for Stockfish")

    monkeypatch.setattr("draw_chess.analyzer.find_stockfish_binary", forbidden)
    session.send("setoption name OwnBook value false", "isready", "position startpos", "go movetime 500")
    session.finish()
    assert session.lines("info depth")
    assert session.uci._analyzer.kind.name == "Remora"


def test_own_book_plays_curated_draw_move_without_starting_engine(session: Session) -> None:
    session.send("position startpos", "go wtime 60000 btime 60000")
    session.finish()
    assert session.uci._analyzer is None
    assert any("string book" in ln for ln in session.lines("info depth 0"))
    (best,) = session.lines("bestmove")
    assert chess.Move.from_uci(best.split()[1]) in chess.Board().legal_moves


def test_threads_and_hash_options_configure_analyzer(session: Session, remora_binary: Path) -> None:
    session.send(
        "setoption name Threads value 2",
        "setoption name Hash value 32",
        "isready",
    )
    assert session.uci._analyzer is not None
    assert session.uci._analyzer.threads == 2
    assert session.uci._analyzer.hash_mb == 32


def test_remora_path_option_selects_the_binary(
    session: Session, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, remora_binary: Path
) -> None:
    monkeypatch.setattr("draw_chess.analyzer.REMORA_BUILD_DIR", tmp_path)
    session.send(f"setoption name RemoraPath value {remora_binary}", "isready")
    assert session.lines("readyok")


def test_backend_option_selects_the_engine(chosen: Session, backend: str) -> None:
    chosen.send("isready")
    assert chosen.uci._analyzer.kind.name.lower() == backend


class TestSearch:
    def test_go_reports_a_score_and_one_legal_bestmove(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos moves e2e4", "go wtime 60000 btime 60000")
        chosen.finish()
        assert "score cp" in chosen.lines("info depth")[0]
        (best,) = chosen.lines("bestmove")
        board = chess.Board()
        board.push_uci("e2e4")
        assert chess.Move.from_uci(best.split()[1]) in board.legal_moves

    def test_never_asks_to_ponder(self, chosen: Session) -> None:
        chosen.send("position startpos", "go movetime 500")
        chosen.finish()
        assert "ponder" not in chosen.lines("bestmove")[0]

    def test_ponder_costs_nothing_until_the_hit(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos", "go ponder wtime 60000 btime 60000")
        time.sleep(0.3)
        assert chosen.uci._analyzer.nodes_searched == 0
        assert chosen.lines("bestmove") == []
        chosen.send("ponderhit")
        chosen.finish()
        assert chosen.uci._analyzer.nodes_searched > 0
        assert len(chosen.lines("bestmove")) == 1

    def test_ponder_miss_answers_stop_once_without_searching(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos", "go ponder", "stop")
        assert len(chosen.lines("bestmove")) == 1
        assert chosen.uci._analyzer.nodes_searched == 0

    def test_infinite_holds_bestmove_until_stop(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos", "go infinite")
        time.sleep(0.5)
        assert chosen.lines("bestmove") == []
        chosen.send("stop")
        assert len(chosen.lines("bestmove")) == 1

    def test_one_millisecond_still_moves(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos", "go movetime 1")
        started = time.monotonic()
        chosen.finish()
        assert time.monotonic() - started < 0.5
        assert len(chosen.lines("bestmove")) == 1

    def test_node_scale_lowers_the_cost(self, chosen: Session) -> None:
        chosen.send("setoption name NodeScale value 10", "position startpos", "go")
        chosen.finish()
        assert 0 < chosen.uci._analyzer.nodes_searched < 15_000

    def test_telemetry_records_the_decision(self, chosen: Session, backend: str, tmp_path: Path) -> None:
        log = tmp_path / "games.jsonl"
        chosen.send(
            f"setoption name TelemetryLogPath value {log}", "position startpos", "go movetime 500"
        )
        chosen.finish()
        row = json.loads(log.read_text(encoding="utf-8"))
        assert row["backend"] == backend
        assert row["stage"] == "balanced"
        assert row["nodes"] > 0

    def test_process_exits_when_stdin_closes(self, backend: str) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "draw_chess.uci"],
            input=f"setoption name Backend value {backend}\nisready\n",
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert done.returncode == 0
        assert "readyok" in done.stdout

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs pgrep and /proc")
    def test_runs_no_engine_but_the_chosen_one(self, backend: str) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-m", "draw_chess.uci"],
            cwd=PROJECT_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            proc.stdin.write(
                f"setoption name Backend value {backend}\n"
                "setoption name OwnBook value false\n"
                "isready\nposition startpos\ngo movetime 500\n"
            )
            proc.stdin.flush()
            while not proc.stdout.readline().startswith("bestmove"):
                assert proc.poll() is None
            children = subprocess.check_output(["pgrep", "-P", str(proc.pid)], text=True).split()
            (child,) = [Path(f"/proc/{c}/exe").resolve() for c in children]
            assert child == FIND_BINARY[backend]().resolve()
        finally:
            proc.kill()
            proc.wait()

    @pytest.mark.parametrize("bad", ["position startpos moves e2e5", "position fen garbage"])
    def test_bad_position_ends_the_process_instead_of_hanging(self, bad: str) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "draw_chess.uci"],
            input=f"isready\n{bad}\n",
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert done.returncode != 0

    def test_stop_is_prompt_even_at_the_largest_budget(self, chosen: Session) -> None:
        # A rook down: the danger budget at NodeScale 1000 takes several seconds.
        chosen.send(
            "setoption name NodeScale value 1000",
            "isready",
            "position fen r1bqkbnr/pppppppp/2n5/8/8/2N5/PPPPPPPP/2BQKBNR w Kkq - 0 1",
            "go infinite",
        )
        time.sleep(2.5)  # Past the scan and worried searches, inside the 8M-node one
        started = time.monotonic()
        chosen.send("stop")
        assert time.monotonic() - started < 1.0
        assert len(chosen.lines("bestmove")) == 1


class TestEngineCrash:
    def test_a_crash_right_before_go_is_survived(self, chosen: Session) -> None:
        chosen.send("isready", "position startpos")
        os.kill(chosen.uci._analyzer.pid, signal.SIGTERM)
        chosen.send("go movetime 500")
        chosen.finish()
        assert chosen.lines("info depth"), "played a fallback move without searching"

    @pytest.mark.skipif(os.name == "nt", reason="needs /bin/true")
    def test_a_broken_engine_is_loud_even_without_isready(self) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "draw_chess.uci"],
            input="setoption name OwnBook value false\nsetoption name RemoraPath value /bin/true\nposition startpos\ngo movetime 500\n",
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert done.returncode != 0
        assert "info string error" in done.stdout
        assert "bestmove" not in done.stdout

    @pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs pgrep and symlinks")
    def test_exits_loudly_when_the_engine_cannot_come_back(self, backend: str, tmp_path: Path) -> None:
        binary = tmp_path / backend
        binary.symlink_to(FIND_BINARY[backend]().resolve())
        proc = subprocess.Popen(
            [sys.executable, "-m", "draw_chess.uci"],
            cwd=PROJECT_ROOT,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        try:
            proc.stdin.write(
                f"setoption name Backend value {backend}\n"
                "setoption name OwnBook value false\n"
                f"setoption name {backend}Path value {binary}\nisready\n"
            )
            proc.stdin.flush()
            assert proc.stdout.readline().strip() == "readyok"
            binary.unlink()
            (child,) = subprocess.check_output(["pgrep", "-P", str(proc.pid)], text=True).split()
            os.kill(int(child), signal.SIGKILL)
            proc.stdin.write("position startpos\ngo movetime 500\n")
            proc.stdin.flush()
            # stdin stays open: the engine must leave on its own.
            assert proc.wait(timeout=10) != 0
            output = proc.stdout.read()
            assert "info string error" in output
            assert "bestmove" not in output
        finally:
            proc.kill()
            proc.wait()
