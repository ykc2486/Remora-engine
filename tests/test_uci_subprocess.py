"""End-to-end black-box UCI subprocess protocol tests (`draw-chess-uci`)."""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from pathlib import Path

import chess
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _UCIProcess:
    """Timeout-safe pipe wrapper around `uv run draw-chess-uci`."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            ["uv", "run", "--no-sync", "draw-chess-uci"],
            cwd=str(PROJECT_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._q: queue.Queue[str | None] = queue.Queue()
        self._stdout_lines: list[str] = []
        self._reader = threading.Thread(target=self._pump_stdout, daemon=True)
        self._reader.start()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for raw in self.proc.stdout:
                line = raw.rstrip("\r\n")
                self._stdout_lines.append(line)
                self._q.put(line)
        finally:
            self._q.put(None)

    def send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def read_until(self, predicate, *, timeout: float = 15.0) -> list[str]:
        lines: list[str] = []
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(
                    f"Timed out waiting for UCI response; got so far: {lines}"
                )
            try:
                item = self._q.get(timeout=rem)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Timed out waiting for UCI response; got so far: {lines}"
                ) from exc
            if item is None:
                raise EOFError(f"UCI process closed stdout prematurely; got: {lines}")
            lines.append(item)
            if predicate(item):
                return lines

    def close(self, *, timeout: float = 10.0) -> tuple[int, str]:
        try:
            if self.proc.poll() is None:
                try:
                    self.send("quit")
                except Exception:
                    pass
                rc = self.proc.wait(timeout=timeout)
            else:
                rc = self.proc.returncode
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5.0)
            raise AssertionError("UCI process did not exit on quit within timeout")

        stderr_txt = ""
        if self.proc.stderr is not None:
            stderr_txt = self.proc.stderr.read()
        return rc, stderr_txt


def _is_valid_uci_stdout_line(line: str) -> bool:
    return line.startswith(
        ("id ", "option ", "uciok", "readyok", "info ", "bestmove ")
    )


@pytest.mark.usefixtures("remora_binary")
class TestUCISubprocess:
    def test_uci_handshake_setoption_movetime_and_quit(self) -> None:
        uci = _UCIProcess()
        try:
            uci.send("uci")
            uci_lines = uci.read_until(lambda ln: ln == "uciok", timeout=15.0)
            assert any(ln.startswith("id name Remora") for ln in uci_lines)
            assert any("option name StrictDrawMode" in ln for ln in uci_lines)
            assert any("option name Backend" in ln for ln in uci_lines)
            assert any("option name NodeScale" in ln for ln in uci_lines)
            assert any("option name RemoraPath" in ln for ln in uci_lines)
            assert all(_is_valid_uci_stdout_line(ln) for ln in uci_lines)

            uci.send("isready")
            ready_lines = uci.read_until(lambda ln: ln == "readyok", timeout=20.0)
            assert ready_lines == ["readyok"]

            uci.send("setoption name StrictDrawMode value true")
            uci.send("setoption name DrawThreshold value 0.30")
            uci.send("setoption name LambdaVal value 0.50")
            uci.send("setoption name Threads value 2")

            uci.send("position startpos moves e2e4 e7e5")
            uci.send("go movetime 1000")
            go_lines = uci.read_until(
                lambda ln: ln.startswith("bestmove "), timeout=15.0
            )
            assert all(_is_valid_uci_stdout_line(ln) for ln in go_lines)

            bestmove_line = go_lines[-1]
            tokens = bestmove_line.split()
            assert len(tokens) >= 2 and tokens[0] == "bestmove"
            board = chess.Board()
            board.push_uci("e2e4")
            board.push_uci("e7e5")
            mv = chess.Move.from_uci(tokens[1])
            assert mv in board.legal_moves, f"Illegal UCI bestmove {tokens[1]}"

            rc, _stderr = uci.close(timeout=10.0)
            assert rc == 0
        except Exception:
            if uci.proc.poll() is None:
                uci.proc.kill()
            raise

    def test_uci_go_infinite_and_stop_emits_single_legal_bestmove(self) -> None:
        uci = _UCIProcess()
        try:
            uci.send("uci")
            uci.read_until(lambda ln: ln == "uciok", timeout=15.0)
            uci.send("isready")
            uci.read_until(lambda ln: ln == "readyok", timeout=20.0)

            uci.send("position startpos moves d2d4 d7d5 c2c4")
            uci.send("go infinite")
            time.sleep(0.35)
            uci.send("stop")

            stop_lines = uci.read_until(
                lambda ln: ln.startswith("bestmove "), timeout=10.0
            )
            bestmoves = [ln for ln in stop_lines if ln.startswith("bestmove ")]
            assert len(bestmoves) == 1
            mv_uci = bestmoves[0].split()[1]

            board = chess.Board()
            for u in ("d2d4", "d7d5", "c2c4"):
                board.push_uci(u)
            assert chess.Move.from_uci(mv_uci) in board.legal_moves

            # Verify no duplicate bestmove arrives after quit
            rc, _stderr = uci.close(timeout=10.0)
            assert rc == 0
            all_bestmoves = [
                ln for ln in uci._stdout_lines if ln.startswith("bestmove ")
            ]
            assert len(all_bestmoves) == 1
        except Exception:
            if uci.proc.poll() is None:
                uci.proc.kill()
            raise

    def test_uci_position_moves_preserves_repetition_history(self) -> None:
        uci = _UCIProcess()
        try:
            uci.send("uci")
            uci.read_until(lambda ln: ln == "uciok", timeout=15.0)
            uci.send("isready")
            uci.read_until(lambda ln: ln == "readyok", timeout=20.0)
            uci.send("setoption name StrictDrawMode value true")

            # Two repetitions of startpos; next `f6g8` achieves 3-fold repetition
            uci.send(
                "position startpos moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1"
            )
            uci.send("go depth 2")
            lines = uci.read_until(
                lambda ln: ln.startswith("bestmove "), timeout=15.0
            )
            assert lines[-1] == "bestmove f6g8"

            rc, _stderr = uci.close(timeout=10.0)
            assert rc == 0
        except Exception:
            if uci.proc.poll() is None:
                uci.proc.kill()
            raise
