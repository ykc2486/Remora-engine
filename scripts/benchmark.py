#!/usr/bin/env python3
"""Automated Stockfish (and optional Maia-2) sparring benchmark for draw-chess-uci."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import stat
import sys
import tarfile
import time
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chess
import chess.engine
import chess.pgn

DEFAULT_SF_LATEST_API = (
    "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest"
)
DEFAULT_SF_FALLBACK_API = (
    "https://api.github.com/repos/official-stockfish/Stockfish/releases/tags/sf_17.1"
)
DEFAULT_SF_FALLBACK_TAG = "sf_17.1"


@dataclass
class TierStats:
    label: str
    elo: int | None
    games: int = 0
    win: int = 0
    draw: int = 0
    loss: int = 0
    unfinished: int = 0
    total_plies: int = 0
    our_moves: int = 0
    our_move_time_ms: float = 0.0
    termination_counts: dict[str, int] = field(default_factory=dict)

    @property
    def avg_plies(self) -> float:
        return self.total_plies / self.games if self.games else 0.0

    @property
    def avg_time_per_move_ms(self) -> float:
        return self.our_move_time_ms / self.our_moves if self.our_moves else 0.0

    @property
    def non_loss_rate(self) -> float:
        finished = self.win + self.draw + self.loss
        return (self.win + self.draw) / finished if finished else 0.0

    @property
    def draw_rate(self) -> float:
        finished = self.win + self.draw + self.loss
        return self.draw / finished if finished else 0.0


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".tmp")
    req = urllib.request.Request(
        url, headers={"User-Agent": "draw-chess-benchmark/0.1"}
    )
    with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
        while True:
            chunk = resp.read(128 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp_path, dest)


def _is_native_executable(path: Path) -> bool:
    if sys.platform.startswith("win"):
        return path.name.lower().endswith(".exe")
    try:
        with path.open("rb") as f:
            magic = f.read(4)
        if sys.platform.startswith("linux"):
            return magic == b"\x7fELF"
        if sys.platform == "darwin":
            return magic in (
                b"\xcf\xfa\xed\xfe",
                b"\xfe\xed\xfa\xcf",
                b"\xca\xfe\xba\xbe",
            )
    except OSError:
        return False
    return os.access(path, os.X_OK)


def _find_stockfish_binary(search_root: Path) -> Path | None:
    if not search_root.exists():
        return None
    is_win = sys.platform.startswith("win")
    candidates: list[Path] = []
    for p in search_root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        if is_win:
            if name.endswith(".exe") and "stockfish" in name:
                candidates.append(p)
        else:
            if "stockfish" in name and _is_native_executable(p):
                candidates.append(p)
    if not candidates:
        return None
    # Prefer shortest path / exact name match
    candidates.sort(key=lambda p: (len(p.parts), len(p.name)))
    chosen = candidates[0]
    if not is_win:
        chosen.chmod(chosen.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return chosen


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif lower.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir, filter="data")
    elif lower.endswith(".tar"):
        with tarfile.open(archive_path, "r:") as tf:
            tf.extractall(dest_dir, filter="data")
    else:
        raise ValueError(f"Unsupported Stockfish archive format: {archive_path}")


def _preferred_asset_patterns() -> list[str]:
    if sys.platform.startswith("win"):
        return [
            "stockfish-windows-x86-64-universal.zip",
            "stockfish-windows-x86-64-avx2.zip",
            "stockfish-windows-x86-64-sse41-popcnt.zip",
            "stockfish-windows-x86-64",
        ]
    if sys.platform.startswith("linux"):
        return [
            "stockfish-linux-x86-64-universal.tar.gz",
            "stockfish-linux-x86-64-universal.tar",
            "stockfish-ubuntu-x86-64-avx2.tar.gz",
            "stockfish-ubuntu-x86-64-avx2.tar",
            "stockfish-ubuntu-x86-64-sse41-popcnt.tar.gz",
            "stockfish-ubuntu-x86-64-sse41-popcnt.tar",
        ]
    if sys.platform == "darwin":
        return [
            "stockfish-macos-m1-apple-silicon.tar",
            "stockfish-macos-x86-64-avx2.tar",
        ]
    return []


def _select_release_asset(release_json: dict[str, Any]) -> tuple[str, str] | None:
    assets = release_json.get("assets", [])
    by_name = {a.get("name", "").lower(): a for a in assets if a.get("name")}
    for pat in _preferred_asset_patterns():
        if pat.lower() in by_name:
            a = by_name[pat.lower()]
            return a["name"], a["browser_download_url"]
        for name_low, a in by_name.items():
            if pat.lower() in name_low and name_low.endswith(
                (".tar.gz", ".tgz", ".tar", ".zip")
            ):
                return a["name"], a["browser_download_url"]
    return None


def _fetch_stockfish(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    asset_name: str | None = None
    asset_url: str | None = None

    for api_url in (DEFAULT_SF_LATEST_API, DEFAULT_SF_FALLBACK_API):
        try:
            req = urllib.request.Request(
                api_url, headers={"User-Agent": "draw-chess-benchmark/0.1"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                release_json = json.loads(resp.read().decode("utf-8"))
            selected = _select_release_asset(release_json)
            if selected is not None:
                asset_name, asset_url = selected
                break
        except Exception as exc:
            print(
                f"[benchmark] Warning: Stockfish release lookup failed ({api_url}): {exc}",
                file=sys.stderr,
            )

    if asset_name is None or asset_url is None:
        # Deterministic pinned sf_17.1 fallback URL
        if sys.platform.startswith("win"):
            asset_name = "stockfish-windows-x86-64-avx2.zip"
        else:
            asset_name = "stockfish-ubuntu-x86-64-avx2.tar"
        asset_url = (
            f"https://github.com/official-stockfish/Stockfish/releases/download/"
            f"{DEFAULT_SF_FALLBACK_TAG}/{asset_name}"
        )

    archive_path = cache_dir / asset_name
    if not archive_path.is_file():
        print(f"[benchmark] Downloading Stockfish ({asset_name}) from {asset_url}...")
        _download_file(asset_url, archive_path)

    extract_dir = cache_dir / "extracted"
    print(f"[benchmark] Extracting {archive_path} -> {extract_dir}...")
    _extract_archive(archive_path, extract_dir)

    binary = _find_stockfish_binary(extract_dir)
    if binary is None:
        raise RuntimeError(
            f"Stockfish binary not found inside {extract_dir} after extracting {archive_path}."
        )
    return binary


def resolve_stockfish(
    stockfish_arg: str | None,
    cache_dir: Path,
    auto_fetch: bool,
) -> Path:
    if stockfish_arg:
        p = Path(stockfish_arg).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"--stockfish path does not exist: {p}")
        return p

    env_sf = os.environ.get("STOCKFISH_PATH")
    if env_sf:
        p = Path(env_sf).expanduser().resolve()
        if p.is_file():
            return p

    which_sf = shutil.which("stockfish")
    if which_sf:
        return Path(which_sf)

    cached = _find_stockfish_binary(cache_dir)
    if cached is not None:
        return cached

    if not auto_fetch:
        os_hint = (
            "Install Stockfish (e.g. `sudo pacman -S stockfish` / `sudo apt install stockfish`) "
            if sys.platform.startswith("linux")
            else "Download Stockfish from https://stockfishchess.org/download/ "
        )
        raise FileNotFoundError(
            f"Stockfish not found and --no-auto-fetch was specified. {os_hint}"
            f"or pass --stockfish / set STOCKFISH_PATH."
        )

    return _fetch_stockfish(cache_dir)


def resolve_draw_chess_cmd(engine_cmd_arg: str | None) -> list[str]:
    if engine_cmd_arg:
        return engine_cmd_arg.split()
    venv_exe = Path(sys.executable).parent / (
        "draw-chess-uci.exe" if sys.platform.startswith("win") else "draw-chess-uci"
    )
    if venv_exe.is_file():
        return [str(venv_exe)]
    which_exe = shutil.which("draw-chess-uci")
    if which_exe:
        return [which_exe]
    return [sys.executable, "-m", "draw_chess.uci"]


def inspect_stockfish(sf_path: Path) -> tuple[dict[str, str], int, int]:
    """Open Stockfish briefly to inspect engine.id and UCI_Elo min/max bounds."""
    with chess.engine.SimpleEngine.popen_uci(str(sf_path)) as sf:
        sf_id = dict(sf.id)
        elo_opt = sf.options.get("UCI_Elo")
        if elo_opt is not None and elo_opt.min is not None and elo_opt.max is not None:
            min_elo = int(elo_opt.min)
            max_elo = int(elo_opt.max)
        else:
            min_elo, max_elo = 1320, 3190
        return sf_id, min_elo, max_elo


def _configure_draw_chess(
    engine: chess.engine.SimpleEngine,
    *,
    threads: int,
    strict_draw: bool,
    lambda_val: float,
    draw_threshold: float,
    model_path: str | None,
    search_algorithm: str | None,
) -> None:
    opts = {k.lower(): k for k in engine.options}
    cfg: dict[str, Any] = {}
    desired: list[tuple[str, Any]] = [
        ("Threads", threads),
        ("StrictDrawMode", strict_draw),
        ("LambdaVal", f"{lambda_val:.4f}"),
        ("DrawThreshold", f"{draw_threshold:.4f}"),
    ]
    if model_path:
        desired.append(("ModelPath", model_path))
    if search_algorithm:
        desired.append(("SearchAlgorithm", search_algorithm))

    for key, val in desired:
        actual = opts.get(key.lower())
        if actual is not None:
            cfg[actual] = val
    if cfg:
        engine.configure(cfg)


def _adjudicate_terminal(board: chess.Board) -> tuple[str, str] | None:
    """Return (pgn_result, termination_reason) ONLY for already-occurred terminal states."""
    if board.is_checkmate():
        winner = not board.turn
        return ("1-0" if winner == chess.WHITE else "0-1"), "checkmate"
    if board.is_stalemate():
        return "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return "1/2-1/2", "insufficient_material"
    if board.is_repetition(3):
        return "1/2-1/2", "threefold_repetition"
    if board.is_fifty_moves():
        return "1/2-1/2", "fifty_moves"
    return None


def _play_single_game(
    *,
    white_engine: chess.engine.SimpleEngine | Any,
    black_engine: chess.engine.SimpleEngine | Any,
    white_name: str,
    black_name: str,
    draw_chess_is_white: bool,
    our_limit: chess.engine.Limit,
    opp_limit: chess.engine.Limit,
    max_plies: int,
    event_name: str,
    round_str: str,
) -> tuple[chess.pgn.Game, str, str, int, int, float]:
    """Play one game with full board move_stack intact; return PGN + accounting stats."""
    board = chess.Board()
    game_token = object()
    our_moves = 0
    our_time_ms = 0.0
    result_str = "*"
    termination = "max_plies"

    while True:
        term = _adjudicate_terminal(board)
        if term is not None:
            result_str, termination = term
            break
        if len(board.move_stack) >= max_plies:
            result_str = "*"
            termination = "max_plies"
            break

        is_our_turn = (board.turn == chess.WHITE) == draw_chess_is_white
        active_engine = white_engine if board.turn == chess.WHITE else black_engine
        limit = our_limit if is_our_turn else opp_limit

        t0 = time.perf_counter()
        if hasattr(active_engine, "play"):
            play_res = active_engine.play(board, limit, game=game_token)
            move = play_res.move
        else:
            move = active_engine.choose_move(board)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if move is None or move not in board.legal_moves:
            # Illegal / forfeit fallback
            result_str = "0-1" if board.turn == chess.WHITE else "1-0"
            termination = "illegal_or_null_move"
            break

        if is_our_turn:
            our_moves += 1
            our_time_ms += elapsed_ms

        board.push(move)

    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = event_name
    game.headers["Site"] = f"Local CPU ({platform.node() or 'host'})"
    game.headers["Date"] = dt.datetime.now().strftime("%Y.%m.%d")
    game.headers["Round"] = round_str
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result_str
    game.headers["Termination"] = termination

    return game, result_str, termination, len(board.move_stack), our_moves, our_time_ms


def _record_game_into_stats(
    stats: TierStats,
    *,
    draw_chess_is_white: bool,
    result_str: str,
    termination: str,
    plies: int,
    our_moves: int,
    our_time_ms: float,
) -> None:
    stats.games += 1
    stats.total_plies += plies
    stats.our_moves += our_moves
    stats.our_move_time_ms += our_time_ms
    stats.termination_counts[termination] = (
        stats.termination_counts.get(termination, 0) + 1
    )

    if termination == "max_plies" or result_str == "*":
        # Critical rule: max_plies timeouts NEVER count as draw.
        stats.unfinished += 1
    elif result_str == "1/2-1/2":
        stats.draw += 1
    elif (result_str == "1-0" and draw_chess_is_white) or (
        result_str == "0-1" and not draw_chess_is_white
    ):
        stats.win += 1
    else:
        stats.loss += 1


class _Maia2Opponent:
    """Optional Maia-2 opponent wrapper when `maia` extra is installed."""

    def __init__(self, elo_level: int = 1500) -> None:
        from maia2 import inference, model as maia_model  # type: ignore[import-not-found]

        self._inference = inference
        self._elo = elo_level
        self._model = maia_model.from_pretrained(type="rapid", device="cpu")
        self._prepared = inference.prepare()

    def choose_move(self, board: chess.Board) -> chess.Move:
        move_probs, _ = self._inference.inference_each(
            self._model, self._prepared, board.fen(), self._elo, self._elo
        )
        legal_uci = {mv.uci(): mv for mv in board.legal_moves}
        best_uci = max(
            (u for u in move_probs if u in legal_uci),
            key=lambda u: move_probs[u],
            default=None,
        )
        if best_uci is None:
            return next(iter(board.legal_moves))
        return legal_uci[best_uci]


def _render_markdown_report(
    *,
    timestamp: str,
    sf_id: dict[str, str],
    sf_min_elo: int,
    sf_max_elo: int,
    args: argparse.Namespace,
    tier_stats: list[TierStats],
    pgn_path: Path,
) -> str:
    total = TierStats(label="TOTAL", elo=None)
    for st in tier_stats:
        total.games += st.games
        total.win += st.win
        total.draw += st.draw
        total.loss += st.loss
        total.unfinished += st.unfinished
        total.total_plies += st.total_plies
        total.our_moves += st.our_moves
        total.our_move_time_ms += st.our_move_time_ms
        for k, v in st.termination_counts.items():
            total.termination_counts[k] = total.termination_counts.get(k, 0) + v

    lines: list[str] = [
        f"# Draw-Chess Benchmark Summary ({timestamp})",
        "",
        "## Configuration",
        f"- **Stockfish**: `{sf_id.get('name', 'Stockfish')}` (author: `{sf_id.get('author', 'unknown')}`)",
        f"- **Stockfish `UCI_Elo` range**: `{sf_min_elo}..{sf_max_elo}`",
        f"- **StrictDrawMode**: `{args.strict_draw}` | **LambdaVal**: `{args.lambda_val}` | **DrawThreshold**: `{args.draw_threshold}`",
        f"- **Threads**: `{args.threads}` | **Draw-Chess Movetime**: `{args.movetime_ms} ms` | **Stockfish Movetime**: `{args.sf_movetime_ms or args.movetime_ms} ms` | **Max Plies**: `{args.max_plies}`",
        f"- **PGN Output**: `{pgn_path}`",
        "",
        "## Results by Opponent Tier",
        "",
        "| Opponent / Tier | Games | Win | Draw | Loss | Unfinished (`max_plies`) | Draw Rate | Non-Loss Rate | Avg Plies | Avg Time/Move (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for st in [*tier_stats, total]:
        lines.append(
            f"| {st.label} | {st.games} | {st.win} | {st.draw} | {st.loss} | "
            f"{st.unfinished} | {st.draw_rate * 100:.1f}% | {st.non_loss_rate * 100:.1f}% | "
            f"{st.avg_plies:.1f} | {st.avg_time_per_move_ms:.1f} |"
        )

    lines.extend(["", "## Termination Breakdown", ""])
    for st in tier_stats:
        terms = ", ".join(
            f"{k}={v}" for k, v in sorted(st.termination_counts.items())
        )
        lines.append(f"- **{st.label}**: {terms}")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark draw-chess-uci against Stockfish UCI_Elo tiers (and optional Maia-2)."
    )
    parser.add_argument("--stockfish", default=None, help="Explicit Stockfish binary path")
    parser.add_argument(
        "--auto-fetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Automatically download Stockfish if not found locally (default: True)",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Only resolve/fetch Stockfish and print engine.id + UCI_Elo range, then exit.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".cache/tools/stockfish"),
        help="Cache directory for auto-fetched Stockfish binary",
    )
    parser.add_argument(
        "--engine-cmd",
        default=None,
        help="Command to launch draw-chess-uci (default: auto-detected draw-chess-uci)",
    )
    parser.add_argument("--model", default=None, help="Optional ModelPath UCI option")
    parser.add_argument(
        "--search-algorithm",
        default=None,
        choices=["minimax", "mcts"],
        help="Optional SearchAlgorithm UCI option",
    )
    parser.add_argument(
        "--elos",
        "--tiers",
        dest="elos",
        default="1350,1500,1700,1900",
        help="Comma-separated Stockfish UCI_Elo tiers",
    )
    parser.add_argument("--games-per-tier", type=int, default=4)
    parser.add_argument("--movetime-ms", type=int, default=1000)
    parser.add_argument(
        "--sf-movetime-ms",
        type=int,
        default=None,
        help="Optional separate Stockfish movetime in ms (defaults to --movetime-ms)",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--strict-draw",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--lambda-val", type=float, default=0.50)
    parser.add_argument("--draw-threshold", type=float, default=0.30)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument(
        "--maia",
        action="store_true",
        help="Also run a tier against Maia-2 (if `maia` extra is installed)",
    )
    parser.add_argument("--maia-elo", type=int, default=1500)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    sf_path = resolve_stockfish(args.stockfish, args.cache_dir, args.auto_fetch)
    print(f"[benchmark] Stockfish binary: {sf_path}")
    sf_id, sf_min_elo, sf_max_elo = inspect_stockfish(sf_path)
    print(f"[benchmark] Stockfish engine.id: {sf_id}")
    print(f"[benchmark] Stockfish UCI_Elo range: {sf_min_elo}..{sf_max_elo}")

    if args.fetch_only:
        return 0

    requested_elos = [int(x.strip()) for x in args.elos.split(",") if x.strip()]
    clamped_elos: list[int] = []
    for elo in requested_elos:
        clamped = max(sf_min_elo, min(sf_max_elo, elo))
        if clamped != elo:
            print(
                f"[benchmark] Clamped requested Elo {elo} -> {clamped} "
                f"(Stockfish range {sf_min_elo}..{sf_max_elo})"
            )
        if clamped not in clamped_elos:
            clamped_elos.append(clamped)

    dc_cmd = resolve_draw_chess_cmd(args.engine_cmd)
    print(f"[benchmark] Draw-Chess UCI cmd: {dc_cmd}")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = args.runs_dir / f"{timestamp}_benchmark.pgn"
    summary_path = args.runs_dir / f"{timestamp}_summary.md"

    our_limit = chess.engine.Limit(time=args.movetime_ms / 1000.0)
    opp_movetime = args.sf_movetime_ms if args.sf_movetime_ms is not None else args.movetime_ms
    opp_limit = chess.engine.Limit(time=opp_movetime / 1000.0)

    all_games: list[chess.pgn.Game] = []
    all_stats: list[TierStats] = []
    dc_label = (
        f"DrawChess(strict={args.strict_draw},lam={args.lambda_val:.2f})"
    )

    with (
        chess.engine.SimpleEngine.popen_uci(dc_cmd) as dc_eng,
        chess.engine.SimpleEngine.popen_uci(str(sf_path)) as sf_eng,
    ):
        _configure_draw_chess(
            dc_eng,
            threads=args.threads,
            strict_draw=args.strict_draw,
            lambda_val=args.lambda_val,
            draw_threshold=args.draw_threshold,
            model_path=args.model,
            search_algorithm=args.search_algorithm,
        )
        # Ensure UCI_LimitStrength=True is set BEFORE UCI_Elo
        sf_eng.configure({"UCI_LimitStrength": True})

        for tier_idx, elo in enumerate(clamped_elos, start=1):
            sf_eng.configure({"UCI_LimitStrength": True})
            sf_eng.configure({"UCI_Elo": elo})
            tier_label = f"Stockfish Elo {elo}"
            stats = TierStats(label=tier_label, elo=elo)
            print(f"\n[benchmark] === Tier {tier_idx}/{len(clamped_elos)}: {tier_label} ===")

            for game_idx in range(args.games_per_tier):
                dc_is_white = (game_idx % 2) == 0
                white_eng = dc_eng if dc_is_white else sf_eng
                black_eng = sf_eng if dc_is_white else dc_eng
                white_name = dc_label if dc_is_white else tier_label
                black_name = tier_label if dc_is_white else dc_label

                game, res_str, term, plies, our_m, our_ms = _play_single_game(
                    white_engine=white_eng,
                    black_engine=black_eng,
                    white_name=white_name,
                    black_name=black_name,
                    draw_chess_is_white=dc_is_white,
                    our_limit=our_limit,
                    opp_limit=opp_limit,
                    max_plies=args.max_plies,
                    event_name=f"DrawChess vs {tier_label}",
                    round_str=f"{tier_idx}.{game_idx + 1}",
                )
                _record_game_into_stats(
                    stats,
                    draw_chess_is_white=dc_is_white,
                    result_str=res_str,
                    termination=term,
                    plies=plies,
                    our_moves=our_m,
                    our_time_ms=our_ms,
                )
                all_games.append(game)
                print(
                    f"  Game {game_idx + 1}/{args.games_per_tier} "
                    f"({'W' if dc_is_white else 'B'}): {res_str} ({term}, {plies} plies, "
                    f"{(our_ms / our_m) if our_m else 0.0:.1f} ms/move)"
                )

            all_stats.append(stats)

        if args.maia:
            try:
                maia_opp = _Maia2Opponent(elo_level=args.maia_elo)
                maia_label = f"Maia-2 Elo {args.maia_elo}"
                m_stats = TierStats(label=maia_label, elo=args.maia_elo)
                print(f"\n[benchmark] === Optional Maia-2 Tier: {maia_label} ===")
                for game_idx in range(args.games_per_tier):
                    dc_is_white = (game_idx % 2) == 0
                    white_eng = dc_eng if dc_is_white else maia_opp
                    black_eng = maia_opp if dc_is_white else dc_eng
                    white_name = dc_label if dc_is_white else maia_label
                    black_name = maia_label if dc_is_white else dc_label
                    game, res_str, term, plies, our_m, our_ms = _play_single_game(
                        white_engine=white_eng,
                        black_engine=black_eng,
                        white_name=white_name,
                        black_name=black_name,
                        draw_chess_is_white=dc_is_white,
                        our_limit=our_limit,
                        opp_limit=opp_limit,
                        max_plies=args.max_plies,
                        event_name=f"DrawChess vs {maia_label}",
                        round_str=f"maia.{game_idx + 1}",
                    )
                    _record_game_into_stats(
                        m_stats,
                        draw_chess_is_white=dc_is_white,
                        result_str=res_str,
                        termination=term,
                        plies=plies,
                        our_moves=our_m,
                        our_time_ms=our_ms,
                    )
                    all_games.append(game)
                    print(
                        f"  Game {game_idx + 1}/{args.games_per_tier} "
                        f"({'W' if dc_is_white else 'B'}): {res_str} ({term}, {plies} plies)"
                    )
                all_stats.append(m_stats)
            except ImportError:
                print(
                    "[benchmark] Skipping --maia: `maia2` is not installed. "
                    "Install optional extra with `uv sync --extra maia`.",
                    file=sys.stderr,
                )

    with pgn_path.open("w", encoding="utf-8") as f:
        for game in all_games:
            print(game, file=f, end="\n\n")

    report_md = _render_markdown_report(
        timestamp=timestamp,
        sf_id=sf_id,
        sf_min_elo=sf_min_elo,
        sf_max_elo=sf_max_elo,
        args=args,
        tier_stats=all_stats,
        pgn_path=pgn_path,
    )
    summary_path.write_text(report_md, encoding="utf-8")

    print("\n" + report_md)
    print(f"[benchmark] Saved PGN: {pgn_path}")
    print(f"[benchmark] Saved Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
