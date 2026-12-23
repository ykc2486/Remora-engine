# Windows 移植交接說明（Intel Core Ultra 7 256V — NPU 4.0 / Arc 140V）

本文件給 Windows 上的 `agy` 或開發者接手完成環境建置、OpenVINO（`NPU` vs `Arc 140V`）測速與 `lichess-bot` 上線。

> **2026-12 更新**：預設後端改為 `Backend=remora`（本專案自製引擎，單執行緒 CPU，不需要 Stockfish / GPU / NPU / 模型 / OpenVINO）。
> 照第 0 節做完即可直接跳到第 5 節上線。
> 第 1 至 4 節只在你想繼續使用 Lc0（`Backend=python` / `cpp`）時才需要，且須先執行 `uv sync --extra nn`。

## 0. Remora（預設引擎）
1. 安裝 **Visual Studio Build Tools（Desktop development with C++）** 與 **CMake**（`winget install Kitware.CMake`，裝完重開 PowerShell）。不需要 Ninja。
2. 建置（CPU 需支援 AVX2）：
```powershell
uv sync
uv run python scripts/build_engine.py
```
3. 最後一行會印出 `remora.exe` 路徑（位於 `engine\build\Release\`），機器人會自己找到，不必設定。

**從 Stockfish 版升級**：先停掉機器人，`git pull` 後執行第 2 步，把 `config.yml` 的 `Backend` 改成 `remora`（或刪掉該行）、刪掉 `StockfishPath`，再啟動機器人。之後凡是 `engine/` 有更新，都要先停掉機器人再重新建置（執行中的 `remora.exe` 會被 Windows 鎖住）。
想對照舊版可設 `Backend: "stockfish"`，只有這時才需要 Stockfish（`uv run python scripts/benchmark.py --fetch-only`）。

## 1. 專案概要
- **目標**：嚴格逼和西洋棋機器人 `draw-chess`（Lichess 帳號 `miguel676869`），以 `0.00` 和棋為核心目標。
- **模型**：`models/t1-256x10-distilled-swa-2432500.fp16.onnx`（39 MB FP16，`112x8x8` 輸入，輸出 `/output/wdl` 與 `/output/policy`）。
  - 注意：`models/` 已被 `.gitignore` 排除，請手動拷貝 `.fp16.onnx` 與 `.fp16.meta.json`，或執行 `scripts/setup_model.py` 下載並轉 FP16。
- **現有架構**：
  - `cpp/src/`：C++20 Bitboard、112 層盤面編碼、GPU Batching 搜尋樹、置換表、**UCI Pondering（`go ponder` / `ponderhit` / `stop`）**。
  - `src/draw_chess/uci.py`：Python UCI 外殼（整合 `DynamicTimeManager`、動態 `StockfishVeto`、`CppUCIBridge`、`.jsonl` 遙測）。
  - `deploy/lichess-bot/config.yml.example`：`lichess-bot` 範本設定（不含 Token）。

## 2. Windows 必裝項目
1. 更新最新 **Intel NPU Driver** 與 **Intel Graphics Driver（Arc 140V）**。
2. 安裝 **Python 3.12**、**Git**、**`uv`**。
3. *(選用)* **Stockfish Windows 版**（`stockfish-windows-x86-64-avx2.exe`），僅用於 `Backend=stockfish`、Lc0 後端的 `VetoStockfishPath` 或對戰測試。
4. *(選用，若要編譯 Windows C++ 核心)*：**Visual Studio Build Tools（Desktop development with C++）** + **CMake**。

## 3. 第一步：快速測試 `OpenVINO (GPU Arc 140V)` vs `NPU 4.0`
```powershell
uv sync --extra nn
uv run --no-sync python scripts/bench_openvino.py --model models/t1-256x10-distilled-swa-2432500.fp16.onnx --devices GPU NPU --batch-sizes 1 16 32
```
- 如果 `NPU` 因動態 batch 失敗，改用靜態 batch 版：
```powershell
uv run --no-sync python scripts/bench_openvino.py --model models/t1-256x10-distilled-swa-2432500.fp16.onnx --devices NPU --static-batch 16 --batch-sizes 16
```
- 比較兩者的 **`pos/s`**、**功耗** 與 **風扇噪音**，挑勝出裝置作為正式後端。

## 4. 第二步：把勝出裝置接進正式引擎
- **Python 快速上線**：更新 `src/draw_chess/evaluator.py`，讓 Windows 可選用 `OpenVINOExecutionProvider`（`device_type="GPU"` 或 `"NPU"`），禁止靜默退回 CPU。
- **C++ 核心上線（最高 NPS）**：
  - 在 `cpp/src/ort_eval.cpp` 新增 `openvino` Execution Provider 分支（指定勝出的 `device_type`）。
  - 使用 OpenVINO / ONNX Runtime Windows C++ 套件搭配 MSVC + CMake 編譯出 `draw-chess-cpp.exe`。
  - 若使用 NPU 且需要靜態 batch，搜尋端補齊尾數 zero-padding 後再送推論。

## 5. 第三步：設定 `lichess-bot`
1. 在 Windows clone `https://github.com/lichess-bot-devs/lichess-bot` 並建獨立 venv。
2. 複製 `deploy/lichess-bot/config.yml.example` 為 `config.yml`，填入：
   - **Lichess Bot Token**（請放本地或環境變數，切勿 commit）
   - Windows 路徑：`engine.dir`、`engine.name`、`TelemetryLogPath`（Lc0 後端另需 `ModelPath`、`CppEnginePath`）
3. 建議保留的既有客製化行為：
   - **不主動提和**、**收到和棋請求直接接受**
   - 賽後訊息：贏 → `"sorry, It wasn't my intention."`、輸 → `"Don't tell my owner..."`、和 → `"Good game!"`
   - `ponder: false`：預設後端在對手思考時不運算，開啟也不會變強。
   - `online_moves`: 只保留 Masters 開局庫（前 12 ply）。請關閉 `online_egtb`：領先時它只會走殘局庫的必勝著法，把和棋變成贏棋。

## 6. 給 Windows `agy` 的建議提示詞
> 請閱讀 `WINDOWS_SETUP.md`，確認 `models/` 已放好 FP16 模型後，幫我執行 `scripts/bench_openvino.py` 比較 Arc 140V GPU 與 NPU 4.0 速度，並把較快的裝置接上 `draw-chess` 與 `lichess-bot`。
