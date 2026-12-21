"""Subprocess UCI bridge connecting Python outer shell to `draw-chess-cpp`."""

from __future__ import annotations

import logging
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import chess

logger = logging.getLogger("draw_chess.cpp")

_INFO_CP_RE = re.compile(r"\bscore\s+cp\s+(-?\d+)")
_INFO_DEPTH_RE = re.compile(r"\bdepth\s+(\d+)")
_INFO_NODES_RE = re.compile(r"\bnodes\s+(\d+)")
_INFO_NPS_RE = re.compile(r"\bnps\s+(\d+)")
_INFO_GAP_RE = re.compile(r"\bgap=([0-9.]+)")


@dataclass(frozen=True)
class CppSearchResult:
    best_move: chess.Move
    ponder_move: chess.Move = chess.Move.null()
    eval_cp: int | None = None
    depth: int = 0
    nodes: int = 0
    nps: int = 0
    root_gap: float | None = None
    immediate_draw: bool = False


class CppUCIBridge:
    """Manages a persistent `draw-chess-cpp` subprocess over UCI pipes."""

    def __init__(self, binary_path: str | Path) -> None:
        self.binary_path = Path(binary_path)
        self._proc: subprocess.Popen[str] | None = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._configured_key: tuple | None = None

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _start(self) -> None:
        if not self.binary_path.is_file():
            raise FileNotFoundError(
                f"C++ engine binary not found: {self.binary_path}. "
                "Build it with `uv run --no-sync python scripts/build_cpp.py`."
            )
        self.close()
        self._proc = subprocess.Popen(
            [str(self.binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

        def _pump_stderr(proc: subprocess.Popen[str]) -> None:
            assert proc.stderr is not None
            for raw in proc.stderr:
                line = raw.rstrip()
                if line:
                    logger.info("%s", line)

        self._stderr_thread = threading.Thread(
            target=_pump_stderr,
            args=(self._proc,),
            name="draw-chess-cpp-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        self._send("uci")
        self._wait_for(lambda ln: ln == "uciok")

    def _send(self, line: str) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            raise RuntimeError("C++ engine subprocess is not running")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _wait_for(self, predicate: Callable[[str], bool]) -> list[str]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("C++ engine subprocess stdout unavailable")
        lines: list[str] = []
        while True:
            raw = self._proc.stdout.readline()
            if not raw:
                rc = self._proc.poll()
                raise RuntimeError(
                    f"C++ engine exited unexpectedly (returncode={rc}); "
                    "check stderr log for CUDA/TensorRT EP errors."
                )
            line = raw.strip()
            lines.append(line)
            if predicate(line):
                return lines

    def configure(
        self,
        *,
        model_path: str,
        provider: str = "cuda",
        batch_size: int = 32,
        threads: int = 4,
        strict_draw_mode: bool = True,
        draw_threshold: float = 0.30,
        lambda_val: float = 0.50,
    ) -> None:
        key = (
            str(Path(model_path).resolve()) if Path(model_path).exists() else model_path,
            provider,
            int(batch_size),
            int(threads),
            bool(strict_draw_mode),
            float(draw_threshold),
            float(lambda_val),
        )
        with self._lock:
            if not self.is_alive():
                self._start()
                self._configured_key = None
            if self._configured_key == key:
                return
            self._send(f"setoption name ModelPath value {model_path}")
            self._send(f"setoption name Provider value {provider}")
            self._send(f"setoption name BatchSize value {int(batch_size)}")
            self._send(f"setoption name Threads value {int(threads)}")
            self._send(
                f"setoption name StrictDrawMode value {'true' if strict_draw_mode else 'false'}"
            )
            self._send(f"setoption name DrawThreshold value {draw_threshold:.4f}")
            self._send(f"setoption name LambdaVal value {lambda_val:.4f}")
            self._send("isready")
            self._wait_for(lambda ln: ln == "readyok")
            self._configured_key = key

    def new_game(self) -> None:
        with self._lock:
            if self.is_alive():
                self._send("ucinewgame")
                self._send("isready")
                self._wait_for(lambda ln: ln == "readyok")

    def stop(self) -> None:
        if self.is_alive():
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write("stop\n")
                self._proc.stdin.flush()
            except Exception:
                pass

    def ponderhit(self) -> None:
        if self.is_alive():
            try:
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write("ponderhit\n")
                self._proc.stdin.flush()
            except Exception:
                pass

    def _build_position_cmd(self, board: chess.Board) -> str:
        root = board.root()
        if root.fen() == chess.STARTING_FEN:
            cmd = "position startpos"
        else:
            cmd = f"position fen {root.fen()}"
        if board.move_stack:
            moves = " ".join(mv.uci() for mv in board.move_stack)
            cmd += f" moves {moves}"
        return cmd

    def search(
        self,
        board: chess.Board,
        *,
        movetime_ms: int = 0,
        max_depth: int = 16,
        max_nodes: int = 0,
        ponder: bool = False,
        stop_event: threading.Event | None = None,
        info_callback: Callable[[str], None] | None = None,
    ) -> CppSearchResult:
        with self._lock:
            if not self.is_alive():
                raise RuntimeError("C++ engine is not started; call configure() first.")

            pos_cmd = self._build_position_cmd(board)
            self._send(pos_cmd)

            go_parts = ["go"]
            if ponder:
                go_parts.append("ponder")
            if movetime_ms > 0:
                go_parts.extend(["movetime", str(int(movetime_ms))])
            elif max_nodes > 0:
                go_parts.extend(["nodes", str(int(max_nodes))])
            else:
                go_parts.extend(["depth", str(int(max_depth))])
            if max_depth > 0 and movetime_ms > 0:
                go_parts.extend(["depth", str(int(max_depth))])
            self._send(" ".join(go_parts))

            assert self._proc is not None and self._proc.stdout is not None
            stop_sent = False
            eval_cp: int | None = None
            depth = 0
            nodes = 0
            nps = 0
            root_gap: float | None = None
            best_mv = chess.Move.null()
            ponder_mv = chess.Move.null()

            while True:
                if stop_event is not None and stop_event.is_set() and not stop_sent:
                    self.stop()
                    stop_sent = True

                raw = self._proc.stdout.readline()
                if not raw:
                    rc = self._proc.poll()
                    raise RuntimeError(f"C++ engine closed stdout mid-search (returncode={rc})")
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("info "):
                    if info_callback is not None:
                        info_callback(line)
                    m_cp = _INFO_CP_RE.search(line)
                    if m_cp:
                        eval_cp = int(m_cp.group(1))
                    m_d = _INFO_DEPTH_RE.search(line)
                    if m_d:
                        depth = int(m_d.group(1))
                    m_n = _INFO_NODES_RE.search(line)
                    if m_n:
                        nodes = int(m_n.group(1))
                    m_nps = _INFO_NPS_RE.search(line)
                    if m_nps:
                        nps = int(m_nps.group(1))
                    m_gap = _INFO_GAP_RE.search(line)
                    if m_gap:
                        root_gap = float(m_gap.group(1))
                elif line.startswith("bestmove "):
                    toks = line.split()
                    if len(toks) >= 2 and toks[1] != "0000":
                        try:
                            cand = chess.Move.from_uci(toks[1])
                            if cand in board.legal_moves:
                                best_mv = cand
                        except ValueError:
                            pass
                    if len(toks) >= 4 and toks[2] == "ponder" and best_mv != chess.Move.null():
                        try:
                            tmp_p = board.copy(stack=False)
                            tmp_p.push(best_mv)
                            pcand = chess.Move.from_uci(toks[3])
                            if pcand in tmp_p.legal_moves:
                                ponder_mv = pcand
                        except ValueError:
                            pass
                    break

            immediate_draw = False
            if best_mv != chess.Move.null():
                tmp = board.copy(stack=True)
                tmp.push(best_mv)
                immediate_draw = (
                    tmp.is_stalemate()
                    or tmp.is_insufficient_material()
                    or tmp.is_repetition(3)
                    or tmp.is_fifty_moves()
                )

            return CppSearchResult(
                best_move=best_mv,
                ponder_move=ponder_mv,
                eval_cp=eval_cp,
                depth=depth,
                nodes=nodes,
                nps=nps,
                root_gap=root_gap,
                immediate_draw=immediate_draw,
            )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("quit\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
            self._configured_key = None
