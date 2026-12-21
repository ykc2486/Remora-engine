# Draw-Chess (`draw-chess`)

A CPU-only **"relentless draw-seeking & strict draw-forcing"** (`鐵血逼和＋嚴格求和`) chess engine written in Python from scratch, powered by **ONNX Runtime** inference on a pretrained **Lc0** network, an **asymmetric dual-objective search** engine, a standard **UCI** interface (`draw-chess-uci`), automated **Stockfish** sparring benchmarks, and a **Colab T4** distillation/fine-tuning notebook.

---

## Key Design Principles

- **Honest Neural WDL Predictions**: Uses a genuine pretrained Lc0 network (`t1-256x10-distilled-swa-2432500`, WDL + Policy heads) without distorting the Value/WDL head. All draw-seeking behavior lives in the asymmetric search objective.
- **Strict Terminal & Stack Purity**: Search operates strictly via `push`/`pop` on a single `chess.Board` retaining its full `move_stack`. Only already-occurred terminal states (`is_checkmate()`, `is_stalemate()`, `is_insufficient_material()`, `is_repetition(3)`, `is_fifty_moves()`) are treated as terminal—never `can_claim_threefold_repetition()` or `can_claim_fifty_moves()`.
- **Asymmetric Search Objective**:
  - **Opponent** assumes maximum win-seeking play: maximizes $P(\text{opp\_win}) - P(\text{our\_win})$.
  - **Our side** enforces:
    1. **Immediate 1-ply draw** if any legal move achieves stalemate, insufficient material, threefold repetition, or the 50-move rule.
    2. **Balanced / Ahead Zone** ($v_{\text{our}} \ge -\text{DrawThreshold}$): maximizes $P(\text{Draw}) - \lambda \cdot |v_{\text{our}}|$, actively steering even winning positions safely back toward $0.00$ via simplification or repetition while avoiding opponent counter-wins.
    3. **Clearly Behind Zone** ($v_{\text{our}} < -\text{DrawThreshold}$): prioritizes draw survival with a smooth tie-breaker (win/draw delta + material difference) so flat $P(\text{Draw}) \approx 0$ positions still fight with stubborn captures and counterplay.
    4. **Root Pruning Protection**: when clearly ahead ($v_{\text{our}} > 0.15$), all legal root moves are retained rather than pruned by the win-oriented Lc0 Policy Head.
- **CPU-Only `uv` Packaging**: Zero GPU/NPU requirement at inference/search time (`CPUExecutionProvider`).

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

### Optional Extras
- **Lc0 tooling (`lczerolens`)**: `uv sync --dev --extra lczerolens`
- **Maia-2 sparring opponent (`maia2` + `torch`)**: `uv sync --dev --extra maia`

---

## 2. Model Download & `.pb.gz` → `.onnx` Conversion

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

## 3. FP32 vs INT8 Quantization Evaluation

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
| `StrictDrawMode` | `check` | `true` | Enables relentless draw-seeking & 1-ply immediate draw forcing. Set `false` for standard win-maximizing play (`v_our`). |
| `DrawThreshold` | `string` (float) | `"0.30"` | Lower bound on $v_{\text{our}} = P(\text{our}) - P(\text{opp})$ for Zone 1. Higher values keep seeking draws even when slightly worse; lower values switch earlier to survival tie-breaking. |
| `LambdaVal` | `string` (float) | `"0.50"` | Penalty $\lambda$ on $\|v_{\text{our}}\|$ in $P(\text{Draw}) - \lambda \cdot \|v_{\text{our}}\|$. Higher values aggressively shed material/advantage to return to `0.00`; lower values prioritize raw $P(\text{Draw})$ over holding `0.00`. |
| `Threads` | `spin` | `4` (`1..64`) | ONNX Runtime `intra_op_num_threads` for CPU inference. |
| `ModelPath` | `string` | `models/t1-256x10-distilled-swa-2432500.onnx` | Path to the Lc0 or distilled student `.onnx` model (reads adjacent `.meta.json`). |
| `SearchAlgorithm` | `combo` | `minimax` (`minimax` / `mcts`) | Selects Policy-guided Selective Asymmetric Minimax or Batched Asymmetric MCTS. |

### Tuning Recommendations
- **Maximum Fortress / Simplification (`DrawThreshold=0.35`, `LambdaVal=0.70`, `StrictDrawMode=true`)**: Aggressively trades pieces and repeats positions even when clearly ahead.
- **Balanced Draw-Seeking (`DrawThreshold=0.30`, `LambdaVal=0.50`, `StrictDrawMode=true`)**: Default setting; seeks safe draws without walking into tactical losses.
- **Standard Play Baseline (`StrictDrawMode=false`)**: Plays to maximize $P(\text{our\_win}) - P(\text{opp\_win})$.

---

## 5. Chess GUI Integration (CuteChess / Arena / Nibbler)

Point your chess GUI to the `.venv` UCI executable directly (run from the project root so the default relative `ModelPath` resolves, or set `ModelPath` to the absolute `.onnx` path in the GUI's UCI options):

- **Linux binary**: `/path/to/draw-chess/.venv/bin/draw-chess-uci`
- **Windows binary**: `C:\path\to\draw-chess\.venv\Scripts\draw-chess-uci.exe`

### CuteChess
1. **Tools → Settings → Engines → Add**
2. **Command**: `/path/to/draw-chess/.venv/bin/draw-chess-uci` (or `.exe` on Windows)
3. **Working Directory**: `/path/to/draw-chess`
4. **Protocol**: `UCI`
5. Configure `StrictDrawMode`, `LambdaVal`, `DrawThreshold`, and `Threads` under **Configure**.

### Arena Chess GUI
1. **Engines → Install New Engine** → select `.venv\Scripts\draw-chess-uci.exe` (Windows) or `.venv/bin/draw-chess-uci` (Linux).
2. Choose **UCI** protocol when prompted.
3. Open **Engines → Engine 1 → Configure** to adjust `Threads`, `StrictDrawMode`, `LambdaVal`, `DrawThreshold`, and `ModelPath`.

### Nibbler
1. **Engine → Choose Engine** → select `.venv/bin/draw-chess-uci` (or `.exe` on Windows).
2. Ensure **Working Directory** / `ModelPath` points to `models/t1-256x10-distilled-swa-2432500.onnx` if launched outside the repo root.
3. Set custom UCI options via **Engine → Set Option** (e.g., `StrictDrawMode` = `true`, `LambdaVal` = `0.50`).

---

## 6. Automated Benchmarking (`scripts/benchmark.py`)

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

### Measured Phase 3 Stockfish 19 Benchmark (`20261220_005806`)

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
