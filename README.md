# Draw-Chess (`draw-chess`)

A **draw-seeking** (`鐵血逼和＋嚴格求和`) UCI chess engine. A small policy layer sits on top of **Remora**, this project's own single-threaded, node-budgeted C++ engine (`engine/`), and steers every game toward `0.00`. No Stockfish, no GPU, no NPU, no model download.

## Measured Results

Draws / games against Stockfish 19 (`scripts/draw_arena.py`, all games different, Ryzen AI 9 465, opponents resign when hopeless), next to the same policy on Stockfish:

| Opponent | Remora (default) | CPU per move | `Backend=stockfish` | CPU per move |
| --- | ---: | ---: | ---: | ---: |
| Elo 1350 | 81 / 96 (14 wins) | 159 ms | 93 / 96 (3 wins) | 100 ms |
| Elo 2800 | 92 / 96 | 138 ms | 96 / 96 | 90 ms |
| Full strength, 200k nodes/move | 35 / 96 | 367 ms | 95 / 96 | 157 ms |
| Full strength, 2M nodes/move | 3 / 48 | 451 ms | 44 / 48 | 251 ms |

Remora holds limited-strength opponents but loses most games to full-strength Stockfish, and it needs more CPU time than Stockfish does. The Stockfish columns were measured shortly before the last fix to the policy (`4f1dfc9`).

---

## How It Picks a Move

```
 legal moves
     |
     v
 draw available right now? --yes--> play it                         (0 nodes)
     | no
     v
 scan, 100k nodes
     |
     +-- worse than 0.00 ---> 300k nodes; below -0.80 --> 800k ---> best defence
     |
     +-- a repeated position is safe (60k check) -----------------> repeat it
     |
     +-- balanced, up to +1.00 -----------------------------------> best move
     |
     +-- ahead --> survey all moves (150k), verify (60k each) ----> safe move nearest +0.60
```

- **Compute follows danger.** A quiet position costs one 100k-node search. The large budget is spent only in positions that could be lost.
- **No steering while balanced.** Playing second-best moves to look drawish loses to strong opponents, so steering starts only once there is an advantage to give back.
- **Being too far ahead is a failure too.** Opponents resign, so the bot returns material early, and it dodges checkmate unless every other move is below -3.00.
- **Pondering is idle.** `go ponder` waits for `ponderhit` without searching.
- **Only draws that already happened count as terminal** (stalemate, insufficient material, threefold, 50 moves), never merely claimable ones.

The policy is in `src/draw_chess/draw_policy.py`; every threshold and node budget is a field of `PolicyConfig`. The diagram shows Remora's values; Stockfish has its own set in `CONFIGS`.

The original Lc0 searches remain available as `Backend=python` and `Backend=cpp` (sections 2, 3 and 8). They need the `nn` extra.

---

## 1. Setup (`uv` on Linux & Windows)

Requires [`uv`](https://docs.astral.sh/uv/). Python `3.12` is pinned in `.python-version` (`requires-python = ">=3.11,<3.13"`).

### Linux
```bash
git clone <repo-url> draw-chess
cd draw-chess
uv sync --dev
```

### Windows (PowerShell)
```powershell
git clone <repo-url> draw-chess
cd draw-chess
uv sync --dev
```

### Build Remora (required)
Needs CMake and a C++20 compiler: GCC or Clang on Linux (`sudo apt install build-essential cmake`), Visual Studio Build Tools with "Desktop development with C++" plus CMake on Windows.

```bash
uv run python scripts/build_engine.py
```

It prints the binary's path (under `engine/build/`), where the bot finds it by itself; `RemoraPath` points elsewhere. The GCC/Clang build is tuned to the machine that builds it, and the MSVC build needs a CPU with AVX2. After every update that touches `engine/`, stop the bot (Windows locks a running engine's file) and run the command again.

### Upgrading from the Stockfish backend
1. Stop the bot. `git pull`, then `uv sync` (add `--extra nn` if you also use the Lc0 backends).
2. `uv run python scripts/build_engine.py`
3. In `config.yml` or your GUI, set `Backend` to `remora` (or delete the line) and delete `StockfishPath`.
4. Start the bot.

To compare the two, set `Backend=stockfish`. That backend alone needs Stockfish: `uv run python scripts/benchmark.py --fetch-only`, or `stockfish` on `PATH`, or the `StockfishPath` option.

### Optional Extras
- **Lc0 backends (ONNX Runtime + CUDA / OpenVINO wheels, about 2.3 GB on Linux)**: `uv sync --dev --extra nn`
  - **Upgrading with `Backend=python` or `cpp` in your config?** Always include `--extra nn`; a plain `uv sync` now removes ONNX Runtime.
- **Lc0 tooling (`lczerolens`)**: `uv sync --dev --extra lczerolens`
- **Maia-2 sparring opponent (`maia2` + `torch`)**: `uv sync --dev --extra maia`

---

## 2. Lc0 Backends Only: Model Download & `.pb.gz` → `.onnx` Conversion

Download the verified Lc0 network (`t1-256x10-distilled-swa-2432500.pb.gz`), verify its SHA-256 checksum, convert to `.onnx` via `lc0 leela2onnx`, inspect the protobuf `InputFormat` and ONNX graph, and generate the `.meta.json` sidecar:

```bash
uv run python scripts/setup_model.py --benchmark
```

How `scripts/setup_model.py` provisions `lc0`:
- Uses `--lc0-bin`, `lc0` on `$PATH`, or cached `.cache/tools/lc0[.exe]`.
- On **Windows**, auto-fetches the official `windows-cpu-dnnl.zip` release into `.cache/tools/lc0/`.
- On **Linux**, shallow-clones `LeelaChessZero/lc0` (`v0.31.2`) and builds the minimal CLI-only binary (`-Dbuild_backends=false -Dgtest=false`, requiring `git`, `meson`, `ninja`, `g++`).

Outputs in `models/` (gitignored):
- `models/t1-256x10-distilled-swa-2432500.pb.gz`
- `models/t1-256x10-distilled-swa-2432500.onnx`
- `models/t1-256x10-distilled-swa-2432500.meta.json` (`INPUT_CLASSICAL_112_PLANE`, `wdl_is_probs=true`, `policy_is_probs=false`)

---

## 3. Lc0 Backends Only: FP32 vs INT8 Quantization Evaluation

Evaluate FP32 against dynamic (`QInt8`, `QUInt8`) and static QDQ (`QInt8`) ONNX quantization across a 38-position diverse FEN suite:

```bash
uv run python scripts/eval_quantization.py --num-threads 4
```

INT8 is enabled by default **only** if `mean_wdl_mae < 0.02`, `max_wdl_mae < 0.05`, `policy_top1_agreement >= 0.95`, and CPU speedup exceeds `1.05x`.

### Measured Phase 2 Quantization & Search Results (`Threads=4`)

**FP32 vs INT8 (`scripts/eval_quantization.py`, 38 positions):**

| Variant | 1-pos/s | Batch=32 pos/s | Mean WDL MAE | Max WDL MAE | Policy Top-1 Agreement | Default? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fp32` | `143.4` | `209.2` | `0.00000` | `0.00000` | `100.0%` | **Yes (Default)** |
| `dynamic_qint8` | `310.1` | `545.5` | `0.02714` | `0.98231` | `86.8%` | No (accuracy degraded) |

**Search Algorithm Comparison (`scripts/compare_search.py`, 8 positions, `StrictDrawMode=True`):**

| Algorithm | Budget | Avg Depth | Avg Nodes | NPS | Avg `our_score` | Move Consistency (vs 1000ms) | Default? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `minimax` | `500 ms` | `1.12` | `85.2` | `163.9` | `+0.0903` | `8/8` | **Yes (Default)** |
| `minimax` | `1000 ms` | `1.25` | `169.9` | `160.4` | `+0.0903` | — | **Yes (Default)** |
| `mcts` | `500 ms` | `6.75` | `89.8` | `171.4` | `-0.1389` | `5/8` | No |
| `mcts` | `1000 ms` | `9.00` | `173.5` | `168.3` | `+0.0463` | — | No |

FP32 + Policy-guided Selective Asymmetric Minimax (`SearchAlgorithm=minimax`) is selected as the default for accuracy and move stability.

---

## 4. UCI Options & Draw-Behavior Tuning

Start the UCI engine directly:

```bash
uv run draw-chess-uci
```

### Supported UCI Options

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `Backend` | `combo` | `remora` (`remora` / `stockfish` / `python` / `cpp`) | Draw core described above on Remora or on Stockfish, or one of the Lc0 searches. |
| `RemoraPath` | `string` | the build in `engine/build/` | Remora binary. |
| `StockfishPath` | `string` | auto-detected | Stockfish binary, for `Backend=stockfish` and the veto. `VetoStockfishPath` sets the same value. |
| `NodeScale` | `spin` | `100` (`10..1000`) | Percent applied to every node budget. Raise for strength, lower for power. |
| `StrictDrawMode` | `check` | `true` | Enables relentless draw-seeking & 1-ply immediate draw forcing. Set `false` for standard win-maximizing play (`v_our`). |
| `DrawThreshold` | `string` (float) | `"0.30"` | Lower bound on $v_{\text{our}} = P(\text{our}) - P(\text{opp})$ for Zone 1. Higher values keep seeking draws even when slightly worse; lower values switch earlier to survival tie-breaking. |
| `LambdaVal` | `string` (float) | `"0.50"` | Penalty $\lambda$ on $\|v_{\text{our}}\|$ in $P(\text{Draw}) - \lambda \cdot \|v_{\text{our}}\|$. Higher values aggressively shed material/advantage to return to `0.00`; lower values prioritize raw $P(\text{Draw})$ over holding `0.00`. |
| `Threads` | `spin` | `4` (`1..64`) | ONNX Runtime `intra_op_num_threads` for CPU inference. |
| `ModelPath` | `string` | `models/t1-256x10-distilled-swa-2432500.onnx` | Path to the Lc0 or distilled student `.onnx` model (reads adjacent `.meta.json`). |
| `SearchAlgorithm` | `combo` | `minimax` (`minimax` / `mcts`) | Selects Policy-guided Selective Asymmetric Minimax or Batched Asymmetric MCTS. |

`DrawThreshold`, `LambdaVal`, `Threads`, `ModelPath`, `SearchAlgorithm` and the `Veto*` options (except the path) affect the Lc0 backends only.

The draw core treats clock time, `go movetime` and `go nodes` as caps on its own budget. It ignores `go depth`; use `NodeScale` instead.

### Tuning Recommendations (Lc0 Backends)
- **Maximum Fortress / Simplification (`DrawThreshold=0.35`, `LambdaVal=0.70`, `StrictDrawMode=true`)**: Aggressively trades pieces and repeats positions even when clearly ahead.
- **Balanced Draw-Seeking (`DrawThreshold=0.30`, `LambdaVal=0.50`, `StrictDrawMode=true`)**: Default setting; seeks safe draws without walking into tactical losses.
- **Standard Play Baseline (`StrictDrawMode=false`)**: Plays to maximize $P(\text{our\_win}) - P(\text{opp\_win})$.

---

## 5. Chess GUI Integration (CuteChess / Arena / Nibbler)

Build Remora, then point your chess GUI to the `.venv` UCI executable directly. No engine path needs to be set:

- **Linux binary**: `/path/to/draw-chess/.venv/bin/draw-chess-uci`
- **Windows binary**: `C:\path\to\draw-chess\.venv\Scripts\draw-chess-uci.exe`

### CuteChess
1. **Tools → Settings → Engines → Add**
2. **Command**: `/path/to/draw-chess/.venv/bin/draw-chess-uci` (or `.exe` on Windows)
3. **Working Directory**: `/path/to/draw-chess`
4. **Protocol**: `UCI`
5. Set `NodeScale` under **Configure** if you like.

### Arena Chess GUI
1. **Engines → Install New Engine** → select `.venv\Scripts\draw-chess-uci.exe` (Windows) or `.venv/bin/draw-chess-uci` (Linux).
2. Choose **UCI** protocol when prompted.
3. Open **Engines → Engine 1 → Configure** to adjust `NodeScale`.

### Nibbler
1. **Engine → Choose Engine** → select `.venv/bin/draw-chess-uci` (or `.exe` on Windows).
2. Adjust `NodeScale` via **Engine → Set Option** if you like.

The Lc0 backends also need `Backend`, an absolute `ModelPath`, and optionally `LambdaVal` / `DrawThreshold` / `Threads`.

---

## 6. Automated Benchmarking

### `scripts/draw_arena.py`: draw rate against compute

Plays games in parallel from 48 balanced openings, lets opponents resign when hopeless, and reports CPU time per move. Stockfish is needed here as the sparring opponent only (`--stockfish PATH`):

```bash
uv run python scripts/draw_arena.py --opponents 1350,2000,2800,full:200000 --games 12
```

`full:200000` is Stockfish at full strength with 200k nodes per move. Against it, both sides search a fixed number of nodes, so a game with the same opening and colours comes out the same: `--games` stops at 96, the number of different games. `--option NAME=VALUE` sets any UCI option of ours.

### `scripts/benchmark.py`

`scripts/benchmark.py` auto-detects local Stockfish (`--stockfish`, `STOCKFISH_PATH`, `PATH`, `.cache/tools/stockfish/`) or automatically downloads & extracts the latest official Stockfish release (`sf_17.1` fallback) from GitHub Releases.

Inspect Stockfish `engine.id` and supported `UCI_Elo` range only:

```bash
uv run python scripts/benchmark.py --fetch-only
```

Run multi-tier sparring benchmark (alternating White/Black, setting `UCI_LimitStrength=True` before `UCI_Elo`):

```bash
uv run python scripts/benchmark.py \
  --elos 1350,1500,1700,1900 \
  --games-per-tier 4 \
  --movetime-ms 1000 \
  --threads 4 \
  --max-plies 300
```

Optional flags:
- `--no-strict-draw`: benchmark baseline win-seeking mode.
- `--lambda-val 0.50 --draw-threshold 0.30`: override draw-seeking parameters.
- `--maia --maia-elo 1500`: include an optional Maia-2 tier (requires `uv sync --extra maia`).

Outputs written to `runs/` (gitignored):
- `runs/<timestamp>_benchmark.pgn`: Full PGNs (`Result="*"` and `Termination="max_plies"` for unfinished games; `max_plies` timeouts are **never** counted as `draw`).
- `runs/<timestamp>_summary.md`: Per-tier and aggregate table of `Win`, `Draw`, `Loss`, `Unfinished`, `Draw Rate`, `Non-Loss Rate`, `Avg Plies`, and `Avg Time/Move (ms)`.

### Measured Phase 3 Stockfish 19 Benchmark, Lc0 `python` Backend (`20261220_005806`)

Run command: `uv run python scripts/benchmark.py --elos 1350,1500,1700,1900 --games-per-tier 4 --movetime-ms 400 --threads 4`
- **Opponent**: `Stockfish 19` (`UCI_LimitStrength=True`, supported `UCI_Elo` range `1320..3190`)
- **Draw-Chess Config**: `StrictDrawMode=True`, `LambdaVal=0.50`, `DrawThreshold=0.30`, `Threads=4`, `Movetime=400 ms`, `Max Plies=300`
- **Artifacts**: `runs/20261220_005806_benchmark.pgn` (16 valid PGN games), `runs/20261220_005806_summary.md`

| Opponent / Tier | Games | Win | Draw | Loss | Unfinished (`max_plies`) | Draw Rate | Non-Loss Rate | Avg Plies | Avg Time/Move (ms) | Terminations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Stockfish Elo 1350 | 4 | 0 | 4 | 0 | 0 | 100.0% | 100.0% | 124.2 | 449.8 | `insufficient_material=2`, `threefold_repetition=2` |
| Stockfish Elo 1500 | 4 | 0 | 1 | 3 | 0 | 25.0% | 25.0% | 88.2 | 457.8 | `threefold_repetition=1`, `checkmate=3` |
| Stockfish Elo 1700 | 4 | 0 | 1 | 3 | 0 | 25.0% | 25.0% | 111.2 | 457.1 | `insufficient_material=1`, `checkmate=3` |
| Stockfish Elo 1900 | 4 | 0 | 2 | 2 | 0 | 50.0% | 50.0% | 133.5 | 449.1 | `threefold_repetition=2`, `checkmate=2` |
| **TOTAL** | **16** | **0** | **8** | **8** | **0** | **50.0%** | **50.0%** | **114.3** | **452.9** | **8 draws, 0 unfinished** |

---

## 7. Running Tests

```bash
uv run pytest -v
```

---

## 8. Phase 4: Colab T4 Distillation & Fine-Tuning Notebook

`notebooks/colab_distill_finetune.ipynb` provides a Colab T4 GPU pipeline to distill Lc0 WDL + Policy soft labels into an ultra-light CPU-friendly **64×6 SE-ResNet** (`StudentChessNet`) and/or fine-tune draw-seeking policy on streaming `Lichess/chess-position-evaluations` data.

Key safeguards enforced in the notebook:
- Pure Python in all code cells (no `!` or `%` IPython magics).
- **4-field FEN deduplication** (`" ".join(fen.split()[:4])`) keeping the highest-`depth` best line **before** shuffling each shard.
- **Zeroed `halfmove` feature** (plane `109`) to prevent train/inference distribution mismatch.
- **`python-chess` castling UCI handling** (`e1g1` / `e1c1` vs `e1h1` / `e1a1` and knight-promotion 4-char slots).
- **Atomic checkpoints** (`torch.save(..., tmp)` + `os.replace`) with lossless shard resume.
- **Config-hash output directory** (`runs/<run_hash>/`) computed from hyperparameters **excluding** `epochs`.

Validate all notebook code cells locally with Python `compile()`:

```bash
uv run python -c "import json; nb=json.load(open('notebooks/colab_distill_finetune.ipynb')); [compile(c['source'] if isinstance(c['source'], str) else ''.join(c['source']), f'cell_{i}', 'exec') for i,c in enumerate(nb['cells']) if c['cell_type']=='code']"
```
