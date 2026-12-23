# Remora-engine

A **draw-seeking** (`鐵血逼和＋嚴格求和`) chess engine built on **Remora** — our own single-threaded C++20 chess engine (`engine/`) with an embedded 1.2 MB SCReLU NNUE network — paired with a lightweight draw-steering policy layer (`src/draw_chess/`).

No Stockfish required, no GPU/NPU required, no external model downloads.

> **Looking for the previous Stockfish-default / Lc0 ONNX versions?**
> They are preserved on the [`legacy`](../../tree/legacy) branch.

---

## Measured Results

Draws / games against Stockfish 19 (`scripts/draw_arena.py`, all games distinct, Ryzen AI 9 465, opponents resign when hopeless):

| Opponent | Remora (default) | CPU / move | `Backend=stockfish` (comparison) | CPU / move |
| --- | ---: | ---: | ---: | ---: |
| Elo 1350 | **81 / 96** (14 wins) | 159 ms | 93 / 96 (3 wins) | 100 ms |
| Elo 2800 | **92 / 96** | 138 ms | 96 / 96 | 90 ms |
| Full strength, 200k nodes/move | **35 / 96** | 367 ms | 95 / 96 | 157 ms |
| Full strength, 2M nodes/move | **3 / 48** | 451 ms | 44 / 48 | 251 ms |

Single-thread C++ speed (`remora bench 12` on Intel i7-11800H): **~1.95M NPS**.

---

## How It Works

### 1. Remora C++20 Core (`engine/`)
- **Board & Movegen**: Bitboard move generator with magic/attack tables and 3-fold / 50-move repetition tracking.
- **NNUE Evaluation**: Incremental `(768 -> 768) x 2 -> SCReLU -> 8 output buckets` network (`engine/nets/remora.rnn`, 1.2 MB embedded into the binary via `embed.cmake`; override at runtime with `REMORA_NET=/path/to/net.rnn`).
- **Search**: Iterative-deepening Principal Variation Search (PVS) with TT, ProbCut, Singular Extensions, Null Move Pruning, LMR, Capture History, Correction History, and safe quiet check ordering.
- **Training & Testing Tools**:
  - `engine/train/`: Self-play datagen (`datagen.cpp`), Lc0 data converter (`lc0_convert.cpp`), CPU trainer (`trainer.cpp`), and PyTorch GPU trainer (`gpu_trainer.py`).
  - `engine/match/`: Engine-vs-engine match runner with SPRT (`match.cpp`).

### 2. Draw-Steering Policy (`src/draw_chess/draw_policy.py`)
```text
legal moves
    │
    ▼
1-ply draw available? ──yes──► play immediately (0 nodes)
    │ no
    ▼
scan (100k nodes)
    ├─ score < 0.00  ──► escalate to 300k; < -0.80 ──► 800k (best defence)
    ├─ safe repetition exists (60k verify) ──────────► repeat
    ├─ balanced (up to +1.00) ───────────────────────► play best move
    └─ ahead (> +1.00) ──► MultiPV survey (150k) + verify (60k each) ──► safe move nearest +0.60
```
- **Compute follows danger**: Calm positions cost one 100k-node scan; deeper budgets are spent only when defending or steering back an advantage.
- **Anti-checkmate dodge**: Avoids accidentally checkmating a weaker opponent unless every alternative loses badly (`< -3.00`).
- **Idle pondering**: `go ponder` waits for `ponderhit` without burning CPU/power.

---

## Quick Start

Requires [`uv`](https://docs.astral.sh/uv/), Python `3.12`, CMake, and a C++20 compiler (GCC/Clang on Linux, MSVC Build Tools on Windows).

```bash
git clone https://github.com/ykc2486/Remora-engine.git
cd Remora-engine
uv sync --dev
uv run python scripts/build_engine.py
```

`scripts/build_engine.py` builds `engine/build/remora` (or `engine/build/Release/remora.exe` on Windows), which `remora-uci` / `draw-chess-uci` locates automatically.

### Run Standalone Remora (Pure Strength UCI)
```bash
./engine/build/remora bench 12
./engine/build/remora
```

### Run Draw-Seeking UCI Wrapper (for GUIs or `lichess-bot`)
```bash
uv run remora-uci
```

| UCI Option | Default | Description |
| --- | --- | --- |
| `Backend` | `remora` | `remora` (default) or `stockfish` (for A/B comparison) |
| `StrictDrawMode` | `true` | `true` = steer toward `0.00`; `false` = play for a win |
| `NodeScale` | `100` | Percentage scaling of node budgets (`10..1000`) |
| `RemoraPath` | *(auto)* | Optional custom path to `remora` binary |
| `StockfishPath` | *(auto)* | Optional path to Stockfish binary (only if `Backend=stockfish`) |
| `TelemetryLogPath` | *(empty)* | Optional `.jsonl` file recording per-move decisions |

---

## Lichess Bot Setup

1. Install [`lichess-bot`](https://github.com/lichess-bot-devs/lichess-bot) in its own virtual environment.
2. Copy [`deploy/lichess-bot/config.yml.example`](deploy/lichess-bot/config.yml.example) to `config.yml`, insert your Lichess bot token (`bot:play` scope), and adjust paths.
3. Keep `ponder: false` and `online_egtb.enabled: false` (online tablebases play winning moves in 7-piece endgames, turning drawable games into wins).

---

## Testing & Benchmarking

```bash
# Run full Python + Remora integration test suite
uv run pytest -v

# Run C++ unit tests (engine core, NNUE, search, trainer, match runner)
cmake --build engine/build --target test_core test_nnue test_search test_train test_match
ctest --test-dir engine/build --output-on-failure

# Measure live draw rate against Stockfish (requires Stockfish binary)
uv run python scripts/draw_arena.py --opponents 2000,2800 --games 8 --concurrency 4
```

---

## Repository Layout

```text
engine/
├── src/            # Remora C++20 chess engine (bitboard, movegen, PVS search, SIMD NNUE, UCI)
├── nets/           # Embedded NNUE weights (remora.rnn) & CMake embedding script
├── train/          # Self-play datagen, Lc0 converter, CPU & PyTorch GPU NNUE trainers
├── match/          # Parallel engine-vs-engine SPRT match runner
└── tests/          # C++ core, NNUE, and search unit tests
src/draw_chess/
├── analyzer.py     # Node-budgeted single-thread UCI analyzer (Remora / Stockfish)
├── draw_policy.py  # Multi-stage draw-steering policy
├── time_manager.py # Adaptive clock manager
└── uci.py          # UCI frontend (`remora-uci` / `draw-chess-uci`)
scripts/
├── build_engine.py # Cross-platform CMake build helper for Remora
└── draw_arena.py   # Parallel draw-rate benchmark arena
deploy/lichess-bot/ # lichess-bot configuration template
tests/              # Python unit & UCI integration tests
```

---

## License & Data Attribution

`engine/nets/remora.rnn` was trained on 252M positions (148M Remora self-play + 104M converted from [Leela Chess Zero training data](https://storage.lczero.org/files/training_data/), licensed under ODbL 1.0). See [`engine/nets/README.md`](engine/nets/README.md) for details.
