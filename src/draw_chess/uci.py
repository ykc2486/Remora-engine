"""Standard UCI protocol interface (`draw-chess-uci` entrypoint)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import TextIO

import chess

from draw_chess.analyzer import REMORA, STOCKFISH, EngineAnalyzer, EngineUnavailable
from draw_chess.cpp_bridge import CppUCIBridge
from draw_chess.draw_policy import CONFIGS, DrawPolicy
from draw_chess.evaluator import Lc0OnnxEvaluator
from draw_chess.search import (
    SearchConfig,
    SearchEngine,
    create_search_engine,
)
from draw_chess.time_manager import DynamicTimeManager, TimeDecision
from draw_chess.veto import StockfishVeto

DEFAULT_MODEL_PATH = "models/t1-256x10-distilled-swa-2432500.onnx"

# Backends that run the draw policy over a UCI engine; the others are the Lc0 searches.
_POLICY_BACKENDS = {"remora": REMORA, "stockfish": STOCKFISH}

logger = logging.getLogger("draw_chess.uci")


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
    """Stateful UCI engine controller."""

    def __init__(
        self,
        *,
        out: TextIO | None = None,
        model_path: str = DEFAULT_MODEL_PATH,
        threads: int = 4,
    ) -> None:
        self._out: TextIO = out if out is not None else sys.stdout
        self._out_lock = threading.Lock()

        self.board = chess.Board()
        self.config = SearchConfig()
        self.model_path: str = model_path
        self.threads: int = max(1, min(64, threads))

        self.veto_enabled: bool = False
        self.veto_depth: int = 10
        self.veto_threshold_cp: int = 150
        self.veto_threads: int = 2
        self.veto_stockfish_path: str = ""
        self._veto: StockfishVeto | None = None

        self.backend: str = "remora"  # or "stockfish", or the Lc0 searches "python" / "cpp"
        self.remora_path: str = ""
        self.node_scale: int = 100  # percent of the default node budgets
        self._analyzer: EngineAnalyzer | None = None
        self.cpp_engine_path: str = "cpp/build/draw-chess-cpp"
        self.provider: str = "openvino_gpu" if sys.platform == "win32" else "cuda"
        self.batch_size: int = 16 if sys.platform == "win32" else 32
        self.telemetry_log_path: str = ""
        self.ponder_enabled: bool = False
        self._cpp_bridge: CppUCIBridge | None = None
        self._time_manager = DynamicTimeManager()

        self._evaluator: Lc0OnnxEvaluator | None = None
        self._loaded_model_path: str | None = None
        self._loaded_threads: int | None = None
        self._loaded_provider: str | None = None
        self._loaded_batch_size: int | None = None
        self._engine: SearchEngine | None = None
        self._engine_algorithm: str | None = None

        self._active: _ActiveSearch | None = None

    def _send(self, line: str) -> None:
        with self._out_lock:
            self._out.write(line + "\n")
            self._out.flush()

    def _emit_bestmove(
        self,
        active: _ActiveSearch,
        move: chess.Move | None,
        ponder_move: chess.Move | None = None,
    ) -> None:
        mv = move if (move is not None and move != chess.Move.null()) else active.fallback_move
        with active.lock:
            if active.bestmove_sent:
                return
            active.bestmove_sent = True
        if ponder_move is not None and ponder_move != chess.Move.null():
            self._send(f"bestmove {mv.uci()} ponder {ponder_move.uci()}")
        else:
            self._send(f"bestmove {mv.uci()}")

    def _ensure_evaluator(self) -> Lc0OnnxEvaluator:
        needs_reload = (
            self._evaluator is None
            or self._loaded_model_path != self.model_path
            or self._loaded_threads != self.threads
            or self._loaded_provider != self.provider
            or self._loaded_batch_size != self.batch_size
        )
        if needs_reload:
            logger.info(
                "Loading Lc0OnnxEvaluator model=%s threads=%d provider=%s batch_size=%d",
                self.model_path,
                self.threads,
                self.provider,
                self.batch_size,
            )
            self._evaluator = Lc0OnnxEvaluator(
                Path(self.model_path),
                num_threads=self.threads,
                provider=self.provider,
                batch_size=self.batch_size,
            )
            logger.info(
                "Loaded Lc0OnnxEvaluator provider=%s active_providers=%s",
                getattr(self._evaluator, "provider", self.provider),
                getattr(self._evaluator, "active_providers", ["unknown"]),
            )
            self._loaded_model_path = self.model_path
            self._loaded_threads = self.threads
            self._loaded_provider = self.provider
            self._loaded_batch_size = self.batch_size
            self._engine = None
            self._engine_algorithm = None
        assert self._evaluator is not None
        return self._evaluator

    def _ensure_engine(self, search_cfg: SearchConfig) -> SearchEngine:
        evaluator = self._ensure_evaluator()
        if self._engine is None or self._engine_algorithm != search_cfg.algorithm:
            self._engine = create_search_engine(evaluator, search_cfg)
            self._engine_algorithm = search_cfg.algorithm
        else:
            self._engine.config = search_cfg
        return self._engine

    def _ensure_analyzer(self) -> EngineAnalyzer:
        kind = _POLICY_BACKENDS[self.backend]
        path = (self.remora_path if kind is REMORA else self.veto_stockfish_path) or None
        if self._analyzer is None or (self._analyzer.kind, self._analyzer.path) != (kind, path):
            if self._analyzer is not None:
                self._analyzer.close()
            self._analyzer = EngineAnalyzer(kind, path)
        self._analyzer.start()
        return self._analyzer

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
        if self.backend == "cpp" and self._cpp_bridge is not None:
            self._cpp_bridge.stop()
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
        if self.backend == "cpp" and self._cpp_bridge is not None:
            self._cpp_bridge.ponderhit()

    def _handle_uci(self) -> None:
        self._send("id name DrawChess")
        self._send("id author Draw-Chess Contributors")
        self._send(
            f"option name DrawThreshold type string default {self.config.draw_threshold:.2f}"
        )
        self._send(
            f"option name LambdaVal type string default {self.config.lambda_val:.2f}"
        )
        self._send(
            f"option name Threads type spin default {self.threads} min 1 max 64"
        )
        strict_def = "true" if self.config.strict_draw_mode else "false"
        self._send(f"option name StrictDrawMode type check default {strict_def}")
        self._send(f"option name ModelPath type string default {self.model_path}")
        self._send(
            f"option name SearchAlgorithm type combo default {self.config.algorithm} "
            "var minimax var mcts"
        )
        veto_def = "true" if self.veto_enabled else "false"
        self._send(f"option name VetoEnabled type check default {veto_def}")
        self._send(
            f"option name VetoDepth type spin default {self.veto_depth} min 1 max 20"
        )
        self._send(
            f"option name VetoThresholdCp type spin default {self.veto_threshold_cp} min 25 max 1000"
        )
        self._send(
            f"option name VetoThreads type spin default {self.veto_threads} min 1 max 8"
        )
        self._send(
            f"option name VetoStockfishPath type string default {self.veto_stockfish_path}"
        )
        self._send(
            f"option name Backend type combo default {self.backend} "
            "var remora var stockfish var python var cpp"
        )
        self._send(f"option name RemoraPath type string default {self.remora_path}")
        self._send(
            f"option name StockfishPath type string default {self.veto_stockfish_path}"
        )
        self._send(
            f"option name NodeScale type spin default {self.node_scale} min 10 max 1000"
        )
        self._send(
            f"option name CppEnginePath type string default {self.cpp_engine_path}"
        )
        self._send(
            f"option name Provider type combo default {self.provider} "
            "var openvino_gpu var openvino_npu var openvino_cpu var cuda var tensorrt var cpu"
        )
        self._send(
            f"option name BatchSize type spin default {self.batch_size} min 1 max 128"
        )
        self._send(
            f"option name TelemetryLogPath type string default {self.telemetry_log_path}"
        )
        ponder_def = "true" if self.ponder_enabled else "false"
        self._send(f"option name Ponder type check default {ponder_def}")
        self._send("uciok")

    def _ensure_cpp_bridge(self) -> CppUCIBridge:
        if self._cpp_bridge is None or self._cpp_bridge.binary_path != Path(self.cpp_engine_path):
            if self._cpp_bridge is not None:
                self._cpp_bridge.close()
            self._cpp_bridge = CppUCIBridge(self.cpp_engine_path)
        self._cpp_bridge.configure(
            model_path=self.model_path,
            provider=self.provider,
            batch_size=self.batch_size,
            threads=self.threads,
            strict_draw_mode=self.config.strict_draw_mode,
            draw_threshold=self.config.draw_threshold,
            lambda_val=self.config.lambda_val,
        )
        return self._cpp_bridge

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
        if self.backend in _POLICY_BACKENDS:
            self._ensure_analyzer()
        elif self.backend == "cpp":
            self._ensure_cpp_bridge()
        else:
            self._ensure_evaluator()
        self._send("readyok")

    def _handle_setoption(self, tokens: list[str]) -> None:
        # Format: setoption name <Name...> [value <Value...>]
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
            if opt_name == "drawthreshold":
                self.config.draw_threshold = max(0.0, float(opt_val))
            elif opt_name == "lambdaval":
                self.config.lambda_val = max(0.0, float(opt_val))
            elif opt_name == "threads":
                self.threads = max(1, min(64, int(opt_val)))
            elif opt_name == "strictdrawmode":
                self.config.strict_draw_mode = opt_val.lower() in (
                    "true",
                    "1",
                    "yes",
                    "on",
                )
            elif opt_name == "modelpath":
                if opt_val:
                    self.model_path = opt_val
            elif opt_name == "searchalgorithm":
                alg = opt_val.lower()
                if alg in ("minimax", "mcts"):
                    self.config.algorithm = alg  # type: ignore[assignment]
                else:
                    logger.warning("Unknown SearchAlgorithm value: %s", opt_val)
            elif opt_name == "vetoenabled":
                self.veto_enabled = opt_val.lower() in ("true", "1", "yes", "on")
            elif opt_name == "vetodepth":
                self.veto_depth = max(1, min(20, int(opt_val)))
            elif opt_name == "vetothresholdcp":
                self.veto_threshold_cp = max(25, min(1000, int(opt_val)))
            elif opt_name == "vetothreads":
                self.veto_threads = max(1, min(8, int(opt_val)))
            elif opt_name in ("stockfishpath", "vetostockfishpath"):
                self.veto_stockfish_path = opt_val
            elif opt_name == "remorapath":
                self.remora_path = opt_val
            elif opt_name == "backend":
                bval = opt_val.lower()
                if bval in (*_POLICY_BACKENDS, "python", "cpp"):
                    self.backend = bval
                else:
                    logger.warning("Unknown Backend value: %s", opt_val)
            elif opt_name == "nodescale":
                self.node_scale = max(10, min(1000, int(opt_val)))
            elif opt_name == "cppenginepath":
                if opt_val:
                    self.cpp_engine_path = opt_val
            elif opt_name == "provider":
                pval = opt_val.lower()
                alias_map = {
                    "gpu": "openvino_gpu",
                    "npu": "openvino_npu",
                    "openvino": "openvino_gpu",
                    "openvino_gpu": "openvino_gpu",
                    "openvino_npu": "openvino_npu",
                    "openvino_cpu": "openvino_cpu",
                    "cuda": "cuda",
                    "tensorrt": "tensorrt",
                    "cpu": "cpu",
                }
                if pval in alias_map:
                    self.provider = alias_map[pval]
                else:
                    logger.warning("Unknown Provider value: %s", opt_val)
            elif opt_name == "batchsize":
                self.batch_size = max(1, min(128, int(opt_val)))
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
        if self._engine is not None:
            self._engine.clear_cache()
        if self._cpp_bridge is not None:
            self._cpp_bridge.new_game()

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

    def _compute_go_config(
        self, tokens: list[str]
    ) -> tuple[SearchConfig, TimeDecision | None, bool]:
        depth: int | None = None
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
            elif tok in ("depth", "movetime", "wtime", "btime", "winc", "binc", "nodes") and i + 1 < len(tokens):
                try:
                    val = int(tokens[i + 1])
                except ValueError:
                    i += 2
                    continue
                if tok == "depth":
                    depth = max(1, val)
                elif tok == "movetime":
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

        max_depth = self.config.max_depth
        max_nodes = 0
        movetime_ms = 0
        time_decision: TimeDecision | None = None

        if infinite:
            max_depth = max(self.config.max_depth, 64)
            movetime_ms = 0
            max_nodes = 0
        elif movetime is not None:
            movetime_ms = movetime
            max_depth = max(self.config.max_depth, 16)
        elif wtime is not None or btime is not None:
            our_time = wtime if self.board.turn == chess.WHITE else btime
            our_inc = winc if self.board.turn == chess.WHITE else binc
            if our_time is None:
                our_time = 10_000
            time_decision = self._time_manager.allocate(
                self.board, our_time, our_inc
            )
            movetime_ms = time_decision.movetime_ms
            max_depth = max(self.config.max_depth, 16)
            logger.info(
                "DynamicTime regime=%s alloc=%dms base=%.0fms mult=%.2fx cap=%dms reason=%s",
                time_decision.regime,
                time_decision.movetime_ms,
                time_decision.base_ms,
                time_decision.multiplier,
                time_decision.cap_ms,
                time_decision.reason,
            )

        if depth is not None:
            max_depth = depth
        if nodes is not None:
            max_nodes = nodes
            if not infinite and movetime is None and wtime is None and btime is None:
                max_depth = max(self.config.max_depth, 16)

        return (
            replace(
                self.config,
                max_depth=max_depth,
                max_nodes=max_nodes,
                movetime_ms=movetime_ms,
                mcts_batch_size=self.batch_size,
            ),
            time_decision,
            is_ponder,
        )

    def _handle_go(self, tokens: list[str]) -> None:
        self._stop_active_search()

        legal = list(self.board.legal_moves)
        if not legal:
            self._send("bestmove 0000")
            return

        search_cfg, time_decision, is_ponder = self._compute_go_config(tokens)
        infinite = "infinite" in tokens
        board_snapshot = self.board.copy(stack=True)
        prev_eval_cp = self._time_manager.prev_eval_cp
        active = _ActiveSearch(fallback_move=legal[0], is_ponder=is_ponder)
        self._active = active

        def run_search() -> None:
            best_mv: chess.Move = active.fallback_move
            ponder_mv: chess.Move | None = None
            eval_cp: int | None = None
            depth = 0
            nodes = 0
            root_gap: float | None = None
            immediate_draw = False
            stage: str | None = None
            veto_info: dict | None = None
            try:
                if self.backend in _POLICY_BACKENDS:
                    # Pondering would only burn power, so wait for the hit before searching.
                    active.ponder_release.wait()
                    if active.stopped_before_hit:
                        return
                    analyzer = self._ensure_analyzer()
                    policy = DrawPolicy(
                        analyzer,
                        replace(
                            CONFIGS[analyzer.kind],
                            strict_draw=search_cfg.strict_draw_mode,
                            node_scale=self.node_scale / 100.0,
                        ),
                    )
                    decision = policy.choose(
                        board_snapshot,
                        movetime_ms=search_cfg.movetime_ms,
                        max_nodes=search_cfg.max_nodes,
                        stop_event=active.stop_event,
                    )
                    best_mv = decision.move
                    eval_cp = decision.cp
                    depth = decision.depth
                    nodes = decision.nodes
                    stage = decision.stage
                    immediate_draw = decision.immediate_draw
                    self._send(
                        f"info depth {depth} nodes {nodes} score cp {eval_cp} pv {best_mv.uci()}"
                    )
                    if infinite:
                        active.stop_event.wait()
                elif self.backend == "cpp":
                    bridge = self._ensure_cpp_bridge()
                    cres = bridge.search(
                        board_snapshot,
                        movetime_ms=search_cfg.movetime_ms,
                        max_depth=search_cfg.max_depth,
                        max_nodes=search_cfg.max_nodes,
                        ponder=is_ponder,
                        stop_event=active.stop_event,
                        info_callback=self._send,
                    )
                    if cres.best_move != chess.Move.null():
                        best_mv = cres.best_move
                    if cres.ponder_move != chess.Move.null():
                        ponder_mv = cres.ponder_move
                    eval_cp = cres.eval_cp
                    depth = cres.depth
                    nodes = cres.nodes
                    root_gap = cres.root_score_gap if hasattr(cres, "root_score_gap") else cres.root_gap
                    immediate_draw = cres.immediate_draw
                else:
                    engine = self._ensure_engine(search_cfg)
                    res = engine.search(
                        board_snapshot,
                        stop_event=active.stop_event,
                        info_callback=self._send,
                    )
                    if res.best_move != chess.Move.null():
                        best_mv = res.best_move
                    pw, _, pb = res.wdl_white
                    v = (pw - pb) if board_snapshot.turn == chess.WHITE else (pb - pw)
                    eval_cp = int(round(v * 400.0))
                    depth = res.depth
                    nodes = res.nodes
                    immediate_draw = res.immediate_draw
                    # UCI rule: in python backend ponder, wait until ponderhit or stop
                    active.ponder_release.wait()

                if active.stopped_before_hit:
                    return

                # The draw policy already verifies its own moves.
                if (
                    self.veto_enabled
                    and self.backend not in _POLICY_BACKENDS
                    and not active.stop_event.is_set()
                ):
                    if self._veto is None:
                        self._veto = StockfishVeto(
                            self.veto_stockfish_path or None,
                            depth=self.veto_depth,
                            threshold_cp=self.veto_threshold_cp,
                            threads=self.veto_threads,
                        )
                    else:
                        self._veto.stockfish_path = self.veto_stockfish_path or None
                        self._veto.depth = self.veto_depth
                        self._veto.threshold_cp = self.veto_threshold_cp
                        self._veto.threads = self.veto_threads
                    vr = self._veto.check(
                        board_snapshot,
                        best_mv,
                        immediate_draw=immediate_draw,
                        eval_cp=eval_cp,
                        prev_eval_cp=prev_eval_cp,
                    )
                    veto_info = {
                        "vetoed": vr.vetoed,
                        "reason": vr.reason,
                        "used_depth": vr.used_depth,
                        "candidate_cp": vr.candidate_cp,
                        "chosen_cp": vr.chosen_cp,
                        "best_cp": vr.best_cp,
                        "time_ms": round(vr.elapsed_ms, 1),
                    }
                    if vr.vetoed:
                        self._send(
                            f"info string veto {best_mv.uci()}->{vr.move.uci()} "
                            f"reason={vr.reason} d={vr.used_depth} cand_cp={vr.candidate_cp} "
                            f"chosen_cp={vr.chosen_cp} best_cp={vr.best_cp} "
                            f"time_ms={vr.elapsed_ms:.0f}"
                        )
                        best_mv = vr.move
                        ponder_mv = None
                        if vr.chosen_cp is not None:
                            eval_cp = vr.chosen_cp

                self._time_manager.record_move_result(
                    board_snapshot, eval_cp=eval_cp, root_gap=root_gap
                )
                self._log_telemetry(
                    {
                        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "backend": self.backend,
                        "provider": self.provider if self.backend == "cpp" else "auto",
                        "fen": board_snapshot.fen(),
                        "ply": len(board_snapshot.move_stack),
                        "piece_count": len(board_snapshot.piece_map()),
                        "bestmove": best_mv.uci(),
                        "pondermove": ponder_mv.uci() if ponder_mv is not None else None,
                        "ponder_hit": active.ponder_hit,
                        "eval_cp": eval_cp,
                        "depth": depth,
                        "nodes": nodes,
                        "stage": stage,
                        "root_gap": root_gap,
                        "alloc_ms": search_cfg.movetime_ms,
                        "time_regime": time_decision.regime if time_decision else "fixed",
                        "time_reason": time_decision.reason if time_decision else "fixed",
                        "veto": veto_info,
                    }
                )
            except (EngineUnavailable, FileNotFoundError) as exc:
                # Leave visibly: playing fallback moves for the rest of the game would lose it.
                logger.exception("The engine is unavailable")
                self._send(f"info string error: {exc}; exiting")
                os._exit(1)
            except Exception:
                logger.exception("Search thread raised an exception")
            finally:
                self._emit_bestmove(active, best_mv, None if active.stopped_before_hit else ponder_mv)

        worker = threading.Thread(target=run_search, name="draw-chess-search", daemon=True)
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
            # Engine threads are not daemons, so an unclosed one would keep a crashed process alive.
            self._shutdown()

    def _shutdown(self) -> None:
        """Stop searching and close every engine subprocess."""
        self._stop_active_search()
        if self._analyzer is not None:
            self._analyzer.close()
            self._analyzer = None
        if self._veto is not None:
            self._veto.close()
            self._veto = None
        if self._cpp_bridge is not None:
            self._cpp_bridge.close()
            self._cpp_bridge = None


def _configure_logging(log_file: str | None) -> None:
    handler: logging.Handler
    if log_file:
        handler = logging.FileHandler(log_file, encoding="utf-8")
    else:
        handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    root_logger = logging.getLogger("draw_chess")
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="draw-chess-uci",
        description="Draw-Chess UCI engine",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Default ONNX model path")
    parser.add_argument("--threads", type=int, default=4, help="Default ORT CPU threads")
    parser.add_argument("--log-file", default=None, help="Optional log file path (default stderr)")
    args = parser.parse_args(argv)

    _configure_logging(args.log_file)
    session = UCISession(model_path=args.model, threads=args.threads)
    session.run_loop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
