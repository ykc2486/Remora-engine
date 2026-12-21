"""Tests for DynamicTimeManager, Dynamic StockfishVeto, and C++ UCI backend integration."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path

import chess
import numpy as np
import pytest

from draw_chess.encoding import InputFormat, encode_board
from draw_chess.time_manager import DynamicTimeManager
from draw_chess.uci import UCISession
from draw_chess.veto import StockfishVeto, find_stockfish_binary


class TestDynamicTimeManager:
    def test_calm_opening_banks_time_within_3_to_6s(self) -> None:
        tm = DynamicTimeManager()
        b = chess.Board()
        b.push_san("e4")
        b.push_san("e5")
        dec = tm.allocate(b, our_time_ms=480_000, our_inc_ms=5_000)
        assert dec.regime == "calm"
        assert 3_000 <= dec.movetime_ms <= 6_000

    def test_critical_eval_swing_scales_above_10s(self) -> None:
        tm = DynamicTimeManager()
        b = chess.Board()
        for san in "e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3 O-O".split():
            b.push_san(san)
        tm.record_move_result(b, eval_cp=10, root_gap=0.10)
        b.push_san("h3")
        b.push_san("Na5")
        dec = tm.allocate(b, our_time_ms=480_000, our_inc_ms=5_000, current_eval_cp=-130)
        assert dec.regime == "critical"
        assert dec.movetime_ms > 10_000
        assert dec.movetime_ms <= 25_000

    def test_endgame_transition_gets_extra_budget_for_pawn_breaks(self) -> None:
        tm = DynamicTimeManager()
        # 10 pieces (epOTedlU-style endgame transition approaching 7-piece EGTB)
        fen = "8/5p2/6k1/5bp1/6P1/5B1P/5PK1/8 w - - 0 70"
        b = chess.Board(fen)
        assert 8 <= len(b.piece_map()) <= 14
        tm.record_move_result(b, eval_cp=-10, root_gap=0.12)
        b.push_san("Kg3")
        b.push_san("Kf6")
        dec = tm.allocate(b, our_time_ms=300_000, our_inc_ms=5_000, current_eval_cp=-12)
        assert dec.regime == "endgame_transition"
        assert dec.movetime_ms >= 7_000

    def test_low_clock_emergency_safety_buffer(self) -> None:
        tm = DynamicTimeManager()
        b = chess.Board()
        dec = tm.allocate(b, our_time_ms=3_000, our_inc_ms=0)
        assert dec.regime == "time_trouble"
        assert dec.movetime_ms <= 800

    def test_opening_with_close_gap_still_banks_time(self) -> None:
        tm = DynamicTimeManager()
        b = chess.Board()
        for san in "e4 e5 Nf3 Nc6".split():
            b.push_san(san)
        tm.record_move_result(b, eval_cp=-10, root_gap=0.008)
        b.push_san("d4")
        b.push_san("exd4")
        dec = tm.allocate(b, our_time_ms=540_000, our_inc_ms=5_000)
        assert dec.regime == "calm"
        assert 3_000 <= dec.movetime_ms <= 6_000

    def test_progressive_clock_pressure_below_30s_and_15s(self) -> None:
        tm = DynamicTimeManager()
        b = chess.Board("R7/5pk1/1p6/6pp/P7/6P1/4r1KP/8 w - - 0 45")
        tm.record_move_result(b, eval_cp=-120, root_gap=0.01)
        dec_25s = tm.allocate(b, our_time_ms=25_000, our_inc_ms=3_000)
        assert dec_25s.movetime_ms <= 4_500
        dec_12s = tm.allocate(b, our_time_ms=12_000, our_inc_ms=3_000)
        assert dec_12s.regime == "time_trouble"
        assert dec_12s.movetime_ms <= 2_500


class TestDynamicVeto:
    def test_dynamic_depth_scales_up_in_endgame_and_drift(self) -> None:
        veto = StockfishVeto(depth=10, threshold_cp=80, threads=2)
        # Normal opening position -> base depth 10
        d_norm, _ = veto.compute_dynamic_depth(chess.Board(), eval_cp=10, prev_eval_cp=5)
        assert d_norm == 10

        # Drifting middlegame -> depth >= 14
        d_drift, _ = veto.compute_dynamic_depth(chess.Board(), eval_cp=-40, prev_eval_cp=40)
        assert d_drift >= 14

        # Low-piece endgame with pawn push -> depth >= 16
        b_eg = chess.Board("8/8/5k2/5b1p/6P1/5B1P/5PK1/8 w - - 0 90")
        b_eg.push_san("gxh5")
        d_eg, _ = veto.compute_dynamic_depth(b_eg, eval_cp=-20, prev_eval_cp=-10)
        assert d_eg >= 16

    def test_veto_blocks_mate_in_1_and_allows_safe_equalization(self) -> None:
        if find_stockfish_binary() is None:
            pytest.skip("Stockfish binary not installed")
        veto = StockfishVeto(depth=10, threshold_cp=80, threads=2)
        try:
            # SPwqIgHU move 30: 30... Bxh4?? allows 31. R3g7#
            b = chess.Board()
            for s in (
                "d4 d5 e3 Nf6 Nf3 e6 Ne5 c5 Nc6 Qc7 Bb5 Na6 Qh5 Nxh5 e4 Qa5+ "
                "c3 Be7 Ne5+ Kf8 Bh6 Ng3 Nd2 Qa3 O-O-O Bf6 Ndf3 Rb8 Ng6+ fxg6 "
                "Ng5 Ke7 Bxg7 Nf1 e5 Qa5 Bf8+ Kxf8 h4 Qb4 Nxe6+ Ke7 Rh3 Kf7 "
                "Rdd3 Qa3 Nc7 Re8 Rdf3 Nb4 Rhg3 Be6 Rg5 Nc6 Rxg6 Qa5 Rfg3 h6 Rg8"
            ).split():
                b.push_san(s)
            res = veto.check(b, chess.Move.from_uci("f6h4"))
            assert res.vetoed is True
            assert res.reason == "forced_mate"
            assert res.used_depth >= 10
            assert res.move != chess.Move.from_uci("f6h4")

            # Safe equalizing move when way ahead should NOT be vetoed
            # White up a queen, plays a safe move keeping >= 0
            b_ahead = chess.Board("rnb1kbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1")
            r_ok = veto.check(b_ahead, chess.Move.from_uci("d2d4"))
            assert r_ok.vetoed is False
        finally:
            veto.close()


class TestCppBackendParityAndIntegration:
    CPP_BIN = Path("cpp/build/draw-chess-cpp")

    @pytest.mark.skipif(not CPP_BIN.is_file(), reason="C++ binary not built")
    def test_cpp_112_plane_encoder_matches_python_exact(self) -> None:
        cases = [
            (chess.STARTING_FEN, []),
            (chess.STARTING_FEN, ["e2e4", "c7c5", "g1f3", "d7d6"]),
            (chess.STARTING_FEN, ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6"]),
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", []),
            ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 12 40", []),
        ]
        for fen, moves in cases:
            b = chess.Board(fen)
            for u in moves:
                b.push_uci(u)
            py_planes, _ = encode_board(b, InputFormat.INPUT_CLASSICAL_112_PLANE)

            cmd = [str(self.CPP_BIN), "--dump-planes", fen, *moves]
            out = subprocess.check_output(cmd, text=True)
            cpp_planes = np.fromstring(out.strip(), sep=",", dtype=np.float32).reshape(112, 8, 8)
            diff = float(np.max(np.abs(py_planes - cpp_planes)))
            assert diff == 0.0, f"Mismatch for {fen} {moves}: max_abs_diff={diff}"

    @pytest.mark.skipif(not CPP_BIN.is_file(), reason="C++ binary not built")
    def test_cpp_refuses_invalid_provider_without_cpu_fallback(self) -> None:
        res = subprocess.run(
            [
                str(self.CPP_BIN),
                "--bench-gpu",
                "models/t1-256x10-distilled-swa-2432500.fp16.onnx",
                "16",
                "cpu",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0
        assert "Refusing silent CPU fallback" in res.stderr

    @pytest.mark.skipif(not CPP_BIN.is_file(), reason="C++ binary not built")
    def test_uci_cpp_backend_and_jsonl_telemetry(self, tmp_path: Path) -> None:
        telem = tmp_path / "games.jsonl"
        out_buf = io.StringIO()
        eng = UCISession(out=out_buf)
        try:
            eng.process_line("uci")
            eng.process_line("setoption name Backend value cpp")
            eng.process_line(f"setoption name CppEnginePath value {self.CPP_BIN.resolve()}")
            eng.process_line(
                "setoption name ModelPath value models/t1-256x10-distilled-swa-2432500.fp16.onnx"
            )
            eng.process_line("setoption name Provider value cuda")
            eng.process_line("setoption name BatchSize value 32")
            eng.process_line(f"setoption name TelemetryLogPath value {telem}")
            eng.process_line("isready")
            eng.process_line("position startpos moves e2e4 e7e5 g1f3 b8c6")
            eng.process_line("go movetime 800")
            eng._active.thread.join(timeout=15.0)
        finally:
            eng.process_line("quit")

        output = out_buf.getvalue()
        assert "uciok" in output
        assert "readyok" in output
        assert "bestmove " in output
        assert telem.is_file()
        rows = [json.loads(line) for line in telem.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
        assert rows[0]["backend"] == "cpp"
        assert rows[0]["provider"] == "cuda"
        assert rows[0]["nodes"] > 0

    @pytest.mark.skipif(not CPP_BIN.is_file(), reason="C++ binary not built")
    def test_uci_cpp_ponder_hit_and_miss(self, tmp_path: Path) -> None:
        import time

        telem = tmp_path / "ponder.jsonl"
        out_buf = io.StringIO()
        eng = UCISession(out=out_buf)
        try:
            eng.process_line("uci")
            assert "option name Ponder type check" in out_buf.getvalue()
            eng.process_line("setoption name Backend value cpp")
            eng.process_line(f"setoption name CppEnginePath value {self.CPP_BIN.resolve()}")
            eng.process_line(
                "setoption name ModelPath value models/t1-256x10-distilled-swa-2432500.fp16.onnx"
            )
            eng.process_line("setoption name Provider value cuda")
            eng.process_line("setoption name BatchSize value 32")
            eng.process_line("setoption name Ponder value true")
            eng.process_line(f"setoption name TelemetryLogPath value {telem}")
            eng.process_line("isready")

            # 1. Normal search should emit `bestmove <m1> ponder <m2>`
            eng.process_line("position startpos moves e2e4 e7e5 g1f3 b8c6")
            eng.process_line("go movetime 800")
            eng._active.thread.join(timeout=15.0)
            bm_lines = [l for l in out_buf.getvalue().splitlines() if l.startswith("bestmove ")]
            assert len(bm_lines) == 1
            parts = bm_lines[0].split()
            assert len(parts) == 4 and parts[2] == "ponder", f"Expected ponder move in {bm_lines[0]}"
            m1, m2 = parts[1], parts[3]

            # 2. Ponder hit: ponder for 700ms with movetime 500 -> must NOT emit before ponderhit,
            #    then after ponderhit should finish almost immediately!
            eng.process_line(f"position startpos moves e2e4 e7e5 g1f3 b8c6 {m1} {m2}")
            eng.process_line("go ponder movetime 500")
            time.sleep(0.75)
            bm_before_hit = [l for l in out_buf.getvalue().splitlines() if l.startswith("bestmove ")]
            assert len(bm_before_hit) == 1, "Engine emitted bestmove during ponder before ponderhit!"

            t_hit = time.monotonic()
            eng.process_line("ponderhit")
            eng._active.thread.join(timeout=5.0)
            hit_latency = time.monotonic() - t_hit
            assert hit_latency < 0.6, f"ponderhit took too long: {hit_latency:.3f}s"
            bm_after_hit = [l for l in out_buf.getvalue().splitlines() if l.startswith("bestmove ")]
            assert len(bm_after_hit) == 2

            # 3. Ponder miss: `stop` should stop quickly and NOT log telemetry
            eng.process_line("position startpos moves e2e4 e7e5")
            eng.process_line("go ponder movetime 5000")
            time.sleep(0.3)
            eng.process_line("stop")
            bm_after_miss = [l for l in out_buf.getvalue().splitlines() if l.startswith("bestmove ")]
            assert len(bm_after_miss) == 3
        finally:
            eng.process_line("quit")

        rows = [json.loads(line) for line in telem.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Only normal search (#1) and ponderhit (#2) should be logged; ponder miss (#3) skipped
        assert len(rows) == 2
        assert rows[0]["ponder_hit"] is False
        assert rows[1]["ponder_hit"] is True
