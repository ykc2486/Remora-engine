"""Standard UCI protocol interface (`remora-uci` / `draw-chess-uci` entrypoint)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO

import chess

from draw_chess.analyzer import REMORA, STOCKFISH, EngineAnalyzer, EngineUnavailable
from draw_chess.book import DrawBook
from draw_chess.draw_policy import CONFIGS, DrawPolicy
from draw_chess.time_manager import DynamicTimeManager, TimeDecision

logger = logging.getLogger("draw_chess.uci")


@dataclass(frozen=True)
class _GoConfig:
    strict_draw_mode: bool = True
    movetime_ms: int = 0
    our_time_ms: int = 0
    max_nodes: int = 0
    infinite: bool = False
    is_ponder: bool = False


class _ActiveSearch:
    """Per-search state guarding thread lifecycle and single bestmove emission."""

    def __init__(self, fallback_move: chess.Move, *, is_ponder: bool = False) -> None:
        self.stop_event = threading.Event()
        self.ponder_release = threading.Event()
        if not is_ponder:
            self.ponder_release.set()
        self.lock = threading.Lock()
        self.bestmove_sent = False
        self.fallback_move = fallback_move
        self.is_ponder = is_ponder
        self.ponder_hit = False
        self.stopped_before_hit = False
        self.thread: threading.Thread | None = None


class UCISession:
    """Stateful UCI controller wrapping the draw-seeking policy over Remora (or Stockfish)."""

    def __init__(self, *, out: TextIO | None = None) -> None:
        self._out: TextIO = out if out is not None else sys.stdout
        self._out_lock = threading.Lock()

        self.board = chess.Board()
        self.strict_draw_mode: bool = True
        self.backend: str = "remora"  # "remora" (default) or "stockfish" (comparison)
        self.threads: int = 1
        self.hash_mb: int = 16
        self.own_book: bool = True
        self.book_path: str = ""
        self.node_scale: int = 100
        self.remora_path: str = ""
        self.stockfish_path: str = ""
        self.telemetry_log_path: str = ""
        self.ponder_enabled: bool = False

        self._analyzer: EngineAnalyzer | None = None
        self._book: DrawBook | None = None
        self._time_manager = DynamicTimeManager()
        self._active: _ActiveSearch | None = None

    def _send(self, line: str) -> None:
        with self._out_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _emit_bestmove(self, active: _ActiveSearch, move: chess.Move | None) -> None:
        mv = move if (move is not None and move != chess.Move.null()) else active.fallback_move
        with active.lock:
            if active.bestmove_sent:
                return
            active.bestmove_sent = True
        self._send(f"bestmove {mv.uci()}")

    def _ensure_analyzer(self) -> EngineAnalyzer:
        kind = REMORA if self.backend == "remora" else STOCKFISH
        path = (self.remora_path if kind is REMORA else self.stockfish_path) or None
        if (
            self._analyzer is None
            or self._analyzer.kind is not kind
            or self._analyzer.path != path
            or self._analyzer.threads != self.threads
            or self._analyzer.hash_mb != self.hash_mb
        ):
            if self._analyzer is not None:
                self._analyzer.close()
            self._analyzer = EngineAnalyzer(
                kind, path, threads=self.threads, hash_mb=self.hash_mb
            )
        self._analyzer.start()
        return self._analyzer

    def _ensure_book(self) -> DrawBook:
        target = Path(self.book_path) if self.book_path else None
        if self._book is None or (target is not None and self._book.path != target):
            if self._book is not None:
                self._book.close()
            self._book = DrawBook(target)
        return self._book

    def _stop_active_search(self) -> None:
        active = self._active
        if active is None:
            return
        if active.is_ponder and not active.ponder_hit:
            active.stopped_before_hit = True
        active.stop_event.set()
        active.ponder_release.set()
        if self._analyzer is not None:
            self._analyzer.stop()
        if active.thread is not None and active.thread.is_alive():
            active.thread.join(timeout=10.0)
        self._emit_bestmove(active, active.fallback_move)
        self._active = None

    def _handle_ponderhit(self) -> None:
        active = self._active
        if active is None or not active.is_ponder:
            return
        active.ponder_hit = True
        active.is_ponder = False
        active.ponder_release.set()

    def _handle_uci(self) -> None:
        self._send("id name Remora DrawChess")
        self._send("id author Remora-engine Contributors")
        strict_def = "true" if self.strict_draw_mode else "false"
        self._send(f"option name StrictDrawMode type check default {strict_def}")
        self._send(
            f"option name Backend type combo default {self.backend} var remora var stockfish"
        )
        self._send(f"option name RemoraPath type string default {self.remora_path}")
        self._send(f"option name StockfishPath type string default {self.stockfish_path}")
        self._send(f"option name Threads type spin default {self.threads} min 1 max 16")
        self._send(f"option name Hash type spin default {self.hash_mb} min 1 max 4096")
        own_book_def = "true" if self.own_book else "false"
        self._send(f"option name OwnBook type check default {own_book_def}")
        self._send(f"option name BookPath type string default {self.book_path}")
        self._send(f"option name NodeScale type spin default {self.node_scale} min 10 max 1000")
        self._send(f"option name TelemetryLogPath type string default {self.telemetry_log_path}")
        ponder_def = "true" if self.ponder_enabled else "false"
        self._send(f"option name Ponder type check default {ponder_def}")
        self._send("uciok")

    def _log_telemetry(self, record: dict) -> None:
        if not self.telemetry_log_path:
            return
        try:
            p = Path(self.telemetry_log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception:
            logger.exception("Failed to write telemetry record")

    def _handle_isready(self) -> None:
        self._ensure_analyzer()
        self._send("readyok")

    def _handle_setoption(self, tokens: list[str]) -> None:
        lower_tokens = [t.lower() for t in tokens]
        try:
            name_idx = lower_tokens.index("name")
        except ValueError:
            logger.debug("Ignoring malformed setoption: %s", tokens)
            return

        if "value" in lower_tokens[name_idx + 1 :]:
            val_idx = lower_tokens.index("value", name_idx + 1)
            opt_name = " ".join(tokens[name_idx + 1 : val_idx]).strip().lower()
            opt_val = " ".join(tokens[val_idx + 1 :]).strip()
        else:
            opt_name = " ".join(tokens[name_idx + 1 :]).strip().lower()
            opt_val = ""

        try:
            if opt_name == "strictdrawmode":
                self.strict_draw_mode = opt_val.lower() in ("true", "1", "yes", "on")
            elif opt_name == "backend":
                bval = opt_val.lower()
                if bval in ("remora", "stockfish"):
                    self.backend = bval
                else:
                    logger.warning("Unknown Backend value: %s", opt_val)
            elif opt_name == "remorapath":
                self.remora_path = opt_val
            elif opt_name == "stockfishpath":
                self.stockfish_path = opt_val
            elif opt_name == "threads":
                self.threads = max(1, min(16, int(opt_val)))
            elif opt_name == "hash":
                self.hash_mb = max(1, min(4096, int(opt_val)))
            elif opt_name == "ownbook":
                self.own_book = opt_val.lower() in ("true", "1", "yes", "on")
            elif opt_name == "bookpath":
                self.book_path = opt_val
                if self._book is not None:
                    self._book.close()
                    self._book = None
            elif opt_name == "nodescale":
                self.node_scale = max(10, min(1000, int(opt_val)))
            elif opt_name == "telemetrylogpath":
                self.telemetry_log_path = opt_val
            elif opt_name == "ponder":
                self.ponder_enabled = opt_val.lower() in ("true", "1", "yes", "on")
            else:
                logger.debug("Ignoring unknown UCI option: %s=%s", opt_name, opt_val)
        except ValueError as exc:
            logger.warning("Invalid value for option %s=%r: %s", opt_name, opt_val, exc)

    def _handle_ucinewgame(self) -> None:
        self._stop_active_search()
        self.board = chess.Board()
        self._time_manager.reset()
        if self._analyzer is not None:
            self._analyzer.new_game()

    def _handle_position(self, tokens: list[str]) -> None:
        if len(tokens) < 2:
            return
        idx = 1
        if tokens[idx] == "startpos":
            board = chess.Board()
            idx += 1
        elif tokens[idx] == "fen":
            idx += 1
            fen_parts: list[str] = []
            while idx < len(tokens) and tokens[idx] != "moves":
                fen_parts.append(tokens[idx])
                idx += 1
            board = chess.Board(" ".join(fen_parts))
        else:
            logger.warning("Invalid position command: %s", tokens)
            return

        if idx < len(tokens) and tokens[idx] == "moves":
            for mv_uci in tokens[idx + 1 :]:
                board.push_uci(mv_uci)

        self.board = board

    def _compute_go_config(self, tokens: list[str]) -> tuple[_GoConfig, TimeDecision | None]:
        movetime: int | None = None
        wtime: int | None = None
        btime: int | None = None
        winc = 0
        binc = 0
        nodes: int | None = None
        infinite = False
        is_ponder = False

        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "infinite":
                infinite = True
                i += 1
            elif tok == "ponder":
                is_ponder = True
                i += 1
            elif tok in ("movetime", "wtime", "btime", "winc", "binc", "nodes") and i + 1 < len(tokens):
                try:
                    val = int(tokens[i + 1])
                except ValueError:
                    i += 2
                    continue
                if tok == "movetime":
                    movetime = max(1, val)
                elif tok == "wtime":
                    wtime = max(0, val)
                elif tok == "btime":
                    btime = max(0, val)
                elif tok == "winc":
                    winc = max(0, val)
                elif tok == "binc":
                    binc = max(0, val)
                elif tok == "nodes":
                    nodes = max(1, val)
                i += 2
            else:
                i += 1

        movetime_ms = 0
        our_time_ms = 0
        max_nodes = nodes or 0
        time_decision: TimeDecision | None = None

        if infinite:
            movetime_ms = 0
            max_nodes = 0
        elif movetime is not None:
            movetime_ms = movetime
        elif wtime is not None or btime is not None:
            our_time = wtime if self.board.turn == chess.WHITE else btime
            our_inc = winc if self.board.turn == chess.WHITE else binc
            if our_time is None:
                our_time = 10_000
            our_time_ms = our_time
            time_decision = self._time_manager.allocate(self.board, our_time, our_inc)
            movetime_ms = time_decision.movetime_ms

        return (
            _GoConfig(
                strict_draw_mode=self.strict_draw_mode,
                movetime_ms=movetime_ms,
                our_time_ms=our_time_ms,
                max_nodes=max_nodes,
                infinite=infinite,
                is_ponder=is_ponder,
            ),
            time_decision,
        )

    def _handle_go(self, tokens: list[str]) -> None:
        self._stop_active_search()

        legal = list(self.board.legal_moves)
        if not legal:
            self._send("bestmove 0000")
            return

        go_cfg, time_decision = self._compute_go_config(tokens)
        board_snapshot = self.board.copy(stack=True)
        active = _ActiveSearch(fallback_move=legal[0], is_ponder=go_cfg.is_ponder)
        self._active = active

        def run_search() -> None:
            best_mv: chess.Move = active.fallback_move
            try:
                # Pondering idles to avoid burning power until ponderhit arrives.
                active.ponder_release.wait()
                if active.stopped_before_hit:
                    return

                if self.own_book and not go_cfg.infinite and go_cfg.max_nodes == 0:
                    book_mv = self._ensure_book().choose(board_snapshot)
                    if book_mv is not None:
                        best_mv = book_mv
                        self._send(
                            f"info depth 0 nodes 0 score cp 0 pv {best_mv.uci()} string book"
                        )
                        self._log_telemetry(
                            {
                                "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "backend": self.backend,
                                "fen": board_snapshot.fen(),
                                "ply": len(board_snapshot.move_stack),
                                "piece_count": len(board_snapshot.piece_map()),
                                "bestmove": best_mv.uci(),
                                "eval_cp": 0,
                                "depth": 0,
                                "nodes": 0,
                                "stage": "book",
                                "alloc_ms": go_cfg.movetime_ms,
                                "time_regime": time_decision.regime if time_decision else "fixed",
                                "time_reason": "own_book",
                            }
                        )
                        return

                analyzer = self._ensure_analyzer()
                policy = DrawPolicy(
                    analyzer,
                    replace(
                        CONFIGS[analyzer.kind],
                        strict_draw=go_cfg.strict_draw_mode,
                        node_scale=self.node_scale / 100.0,
                    ),
                )
                decision = policy.choose(
                    board_snapshot,
                    movetime_ms=go_cfg.movetime_ms,
                    our_time_ms=go_cfg.our_time_ms,
                    max_nodes=go_cfg.max_nodes,
                    stop_event=active.stop_event,
                )
                best_mv = decision.move
                self._send(
                    f"info depth {decision.depth} nodes {decision.nodes} "
                    f"score cp {decision.cp} pv {best_mv.uci()}"
                )
                if go_cfg.infinite:
                    active.stop_event.wait()

                if active.stopped_before_hit:
                    return

                self._time_manager.record_move_result(board_snapshot, eval_cp=decision.cp)
                self._log_telemetry(
                    {
                        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "backend": self.backend,
                        "fen": board_snapshot.fen(),
                        "ply": len(board_snapshot.move_stack),
                        "piece_count": len(board_snapshot.piece_map()),
                        "bestmove": best_mv.uci(),
                        "eval_cp": decision.cp,
                        "depth": decision.depth,
                        "nodes": decision.nodes,
                        "stage": decision.stage,
                        "alloc_ms": go_cfg.movetime_ms,
                        "time_regime": time_decision.regime if time_decision else "fixed",
                        "time_reason": time_decision.reason if time_decision else "fixed",
                    }
                )
            except (EngineUnavailable, FileNotFoundError) as exc:
                logger.exception("Engine is unavailable")
                self._send(f"info string error: {exc}; exiting")
                os._exit(1)
            except Exception:
                logger.exception("Search thread raised an exception")
            finally:
                self._emit_bestmove(active, best_mv)

        worker = threading.Thread(target=run_search, name="remora-uci-search", daemon=True)
        active.thread = worker
        worker.start()

    def process_line(self, raw_line: str) -> bool:
        """Process a single UCI command line. Returns False on `quit`."""
        line = raw_line.strip()
        if not line:
            return True

        tokens = line.split()
        cmd = tokens[0].lower()

        if cmd == "uci":
            self._handle_uci()
        elif cmd == "isready":
            self._handle_isready()
        elif cmd == "setoption":
            self._handle_setoption(tokens)
        elif cmd == "ucinewgame":
            self._handle_ucinewgame()
        elif cmd == "position":
            self._handle_position(tokens)
        elif cmd == "go":
            self._handle_go(tokens)
        elif cmd == "ponderhit":
            self._handle_ponderhit()
        elif cmd == "stop":
            self._stop_active_search()
        elif cmd == "quit":
            self._shutdown()
            return False
        else:
            logger.debug("Ignoring unknown UCI command: %s", line)
        return True

    def run_loop(self, inp: TextIO | None = None) -> None:
        stream = inp if inp is not None else sys.stdin
        try:
            for raw in stream:
                if not self.process_line(raw):
                    return
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        self._stop_active_search()
        if self._analyzer is not None:
            self._analyzer.close()
            self._analyzer = None
        if self._book is not None:
            self._book.close()
            self._book = None


def _configure_logging(log_file: str | None) -> None:
    handler: logging.Handler
    if log_file:
        handler = logging.FileHandler(log_file, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    root_logger = logging.getLogger("draw_chess")
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="remora-uci",
        description="Remora-engine draw-seeking UCI chess engine",
    )
    parser.add_argument("--log-file", default=None, help="Optional log file path (default stderr)")
    args = parser.parse_args(argv)

    _configure_logging(args.log_file)
    session = UCISession()
    session.run_loop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
