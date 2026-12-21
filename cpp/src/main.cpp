#include "bitboard.hpp"
#include "encoder.hpp"
#include "ort_eval.hpp"
#include "search.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace draw_chess;

namespace {

int run_perft_suite() {
    struct TestCase {
        const char* name;
        const char* fen;
        int depth;
        uint64_t expected;
    };
    const TestCase cases[] = {
        {"startpos d1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1, 20},
        {"startpos d2", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, 400},
        {"startpos d3", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3, 8902},
        {"startpos d4", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281},
        {"kiwipete d1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48},
        {"kiwipete d2", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039},
        {"kiwipete d3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
    };
    bool ok = true;
    for (const auto& tc : cases) {
        Board b;
        b.set_fen(tc.fen);
        auto t0 = std::chrono::steady_clock::now();
        uint64_t got = b.perft(tc.depth);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        bool pass = (got == tc.expected);
        ok &= pass;
        std::cout << (pass ? "[PASS] " : "[FAIL] ") << tc.name
                  << " got=" << got << " expected=" << tc.expected
                  << " (" << std::fixed << std::setprecision(1) << ms << " ms)" << std::endl;
    }
    return ok ? 0 : 1;
}

int dump_planes_cmd(const std::string& fen, const std::vector<std::string>& moves) {
    Board b;
    if (!b.set_fen(fen)) {
        std::cerr << "Invalid FEN: " << fen << std::endl;
        return 1;
    }
    for (const auto& u : moves) {
        if (!b.push_uci(u)) {
            std::cerr << "Invalid move: " << u << std::endl;
            return 1;
        }
    }
    std::vector<float> planes(INPUT_TENSOR_SIZE);
    encode_classical_112(b, planes.data());
    for (int i = 0; i < INPUT_TENSOR_SIZE; ++i) {
        if (i > 0) std::cout << ",";
        std::cout << planes[i];
    }
    std::cout << std::endl;
    return 0;
}

int bench_gpu_cmd(const std::string& model_path, int batch_size, const std::string& provider) {
    OrtGpuEvaluator ev(model_path, provider, 0, 4, true);

    Board b;
    b.set_startpos();
    std::vector<float> raw(static_cast<size_t>(batch_size) * INPUT_TENSOR_SIZE);
    for (int i = 0; i < batch_size; ++i) {
        encode_classical_112(b, raw.data() + static_cast<size_t>(i) * INPUT_TENSOR_SIZE);
    }
    std::vector<EvalResult> out;
    // Warmup
    for (int i = 0; i < 5; ++i) ev.evaluate_raw_batch(raw.data(), batch_size, nullptr, out);
    auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 40;
    for (int i = 0; i < ITERS; ++i) ev.evaluate_raw_batch(raw.data(), batch_size, nullptr, out);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double raw_pps = (ITERS * batch_size) / dt;
    std::cout << "RAW_GPU batch=" << batch_size << " provider=" << ev.active_provider()
              << " throughput=" << std::fixed << std::setprecision(1) << raw_pps << " pos/s"
              << " (" << (dt * 1000.0 / (ITERS * batch_size)) << " ms/pos)" << std::endl;

    // Real search benchmark
    Board sb;
    sb.set_startpos();
    for (const char* u : {"e2e4", "e7e5", "g1f3", "b8c6"}) sb.push_uci(u);
    SearchConfig cfg;
    cfg.batch_size = batch_size;
    cfg.movetime_ms = 3000;
    cfg.max_depth = 16;
    BatchedStrictDrawSearcher searcher(ev, cfg);
    std::atomic<bool> stop{false};
    SearchResult res = searcher.search(sb, stop, [](const std::string& line) {
        std::cout << line << std::endl;
    });
    double nps = res.nodes / std::max(res.time_ms / 1000.0, 1e-4);
    std::cout << "SEARCH_GPU best=" << res.best_move.to_uci()
              << " depth=" << res.depth << " nodes=" << res.nodes
              << " time_ms=" << static_cast<int>(res.time_ms)
              << " nps=" << std::fixed << std::setprecision(1) << nps
              << " gap=" << std::setprecision(4) << res.root_score_gap << std::endl;
    return 0;
}

class UciApp {
public:
    void run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream iss(line);
            std::string cmd;
            if (!(iss >> cmd)) continue;

            if (cmd == "uci") {
                send("id name DrawChess-CPP");
                send("id author Draw-Chess Contributors");
                send("option name ModelPath type string default " + model_path_);
                send("option name Provider type combo default " + provider_ + " var openvino_gpu var openvino_npu var cuda var tensorrt");
                send("option name BatchSize type spin default " + std::to_string(cfg_.batch_size) + " min 1 max 128");
                send("option name Threads type spin default " + std::to_string(threads_) + " min 1 max 64");
                send(std::string("option name StrictDrawMode type check default ") + (cfg_.strict_draw_mode ? "true" : "false"));
                send("option name DrawThreshold type string default 0.30");
                send("option name LambdaVal type string default 0.50");
                send("option name MaxDepth type spin default " + std::to_string(cfg_.max_depth) + " min 1 max 64");
                send("option name Ponder type check default false");
                send("uciok");
            } else if (cmd == "isready") {
                try {
                    ensure_engine();
                    send("readyok");
                } catch (const std::exception& e) {
                    std::cerr << "[draw-chess-cpp] isready failed: " << e.what() << std::endl;
                    std::exit(2);
                }
            } else if (cmd == "setoption") {
                handle_setoption(iss);
            } else if (cmd == "ucinewgame") {
                stop_search();
                board_.set_startpos();
                if (searcher_) searcher_->clear_cache();
            } else if (cmd == "position") {
                handle_position(iss);
            } else if (cmd == "go") {
                handle_go(iss);
            } else if (cmd == "ponderhit") {
                ponder_flag_.store(false, std::memory_order_relaxed);
            } else if (cmd == "stop") {
                stop_search();
            } else if (cmd == "quit") {
                stop_search();
                break;
            }
        }
        stop_search();
    }

private:
    std::mutex out_mu_;
    Board board_;
    SearchConfig cfg_;
    std::string model_path_ = "models/t1-256x10-distilled-swa-2432500.fp16.onnx";
#ifdef _WIN32
    std::string provider_ = "openvino_gpu";
#else
    std::string provider_ = "cuda";
#endif
    int threads_ = 4;

    std::unique_ptr<OrtGpuEvaluator> eval_;
    std::unique_ptr<BatchedStrictDrawSearcher> searcher_;
    std::string loaded_model_;
    std::string loaded_provider_;
    int loaded_threads_ = -1;

    std::atomic<bool> stop_flag_{false};
    std::atomic<bool> ponder_flag_{false};
    std::atomic<bool> bestmove_sent_{true};
    std::thread worker_;
    Move fallback_move_ = NULL_MOVE;

    void send(const std::string& msg) {
        std::lock_guard<std::mutex> lk(out_mu_);
        std::cout << msg << std::endl;
    }

    void ensure_engine() {
        if (!eval_ || loaded_model_ != model_path_ || loaded_provider_ != provider_ || loaded_threads_ != threads_) {
            eval_ = std::make_unique<OrtGpuEvaluator>(model_path_, provider_, 0, threads_, true);
            searcher_ = std::make_unique<BatchedStrictDrawSearcher>(*eval_, cfg_);
            loaded_model_ = model_path_;
            loaded_provider_ = provider_;
            loaded_threads_ = threads_;
        } else {
            searcher_->set_config(cfg_);
        }
    }

    void stop_search() {
        stop_flag_.store(true, std::memory_order_relaxed);
        ponder_flag_.store(false, std::memory_order_relaxed);
        if (worker_.joinable()) worker_.join();
        if (!bestmove_sent_.exchange(true)) {
            send("bestmove " + fallback_move_.to_uci());
        }
    }

    void handle_setoption(std::istringstream& iss) {
        std::string tok, name, val;
        bool in_name = false, in_val = false;
        while (iss >> tok) {
            if (tok == "name") { in_name = true; in_val = false; continue; }
            if (tok == "value") { in_name = false; in_val = true; continue; }
            if (in_name) { if (!name.empty()) name.push_back(' '); name += tok; }
            else if (in_val) { if (!val.empty()) val.push_back(' '); val += tok; }
        }
        std::string lname = name;
        for (char& c : lname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        try {
            if (lname == "modelpath" && !val.empty()) model_path_ = val;
            else if (lname == "provider" && !val.empty()) provider_ = val;
            else if (lname == "batchsize") cfg_.batch_size = std::max(1, std::min(128, std::stoi(val)));
            else if (lname == "threads") threads_ = std::max(1, std::min(64, std::stoi(val)));
            else if (lname == "strictdrawmode") cfg_.strict_draw_mode = (val == "true" || val == "1" || val == "yes");
            else if (lname == "drawthreshold") cfg_.draw_threshold = std::max(0.0, std::stod(val));
            else if (lname == "lambdaval") cfg_.lambda_val = std::max(0.0, std::stod(val));
            else if (lname == "maxdepth") cfg_.max_depth = std::max(1, std::min(64, std::stoi(val)));
        } catch (const std::exception& e) {
            std::cerr << "[draw-chess-cpp] Invalid option " << name << "=" << val << ": " << e.what() << std::endl;
        }
    }

    void handle_position(std::istringstream& iss) {
        std::string tok;
        if (!(iss >> tok)) return;
        if (tok == "startpos") {
            board_.set_startpos();
            if (iss >> tok && tok != "moves") return;
        } else if (tok == "fen") {
            std::string fen;
            while (iss >> tok && tok != "moves") {
                if (!fen.empty()) fen.push_back(' ');
                fen += tok;
            }
            if (!board_.set_fen(fen)) {
                std::cerr << "[draw-chess-cpp] Invalid FEN: " << fen << std::endl;
                return;
            }
        }
        if (tok == "moves") {
            while (iss >> tok) {
                if (!board_.push_uci(tok)) {
                    std::cerr << "[draw-chess-cpp] Illegal move in position: " << tok << std::endl;
                    break;
                }
            }
        }
    }

    void handle_go(std::istringstream& iss) {
        stop_search();
        std::vector<Move> legal;
        board_.generate_legal_moves(legal);
        if (legal.empty()) {
            send("bestmove 0000");
            return;
        }

        try {
            ensure_engine();
        } catch (const std::exception& e) {
            std::cerr << "[draw-chess-cpp] Engine init failed: " << e.what() << std::endl;
            std::exit(2);
        }

        SearchConfig go_cfg = cfg_;
        go_cfg.movetime_ms = 0;
        go_cfg.max_nodes = 0;
        bool infinite = false;
        bool is_ponder = false;
        int wtime = -1, btime = -1, winc = 0, binc = 0;
        int movetime = -1;
        int depth = -1;

        std::string tok;
        while (iss >> tok) {
            if (tok == "infinite") infinite = true;
            else if (tok == "ponder") is_ponder = true;
            else if (tok == "movetime") iss >> movetime;
            else if (tok == "depth") iss >> depth;
            else if (tok == "nodes") iss >> go_cfg.max_nodes;
            else if (tok == "wtime") iss >> wtime;
            else if (tok == "btime") iss >> btime;
            else if (tok == "winc") iss >> winc;
            else if (tok == "binc") iss >> binc;
        }

        if (infinite) {
            go_cfg.max_depth = 64;
            go_cfg.movetime_ms = 0;
        } else if (movetime > 0) {
            go_cfg.movetime_ms = movetime;
        } else if (wtime >= 0 || btime >= 0) {
            int our_t = (board_.turn() == WHITE) ? wtime : btime;
            int our_i = (board_.turn() == WHITE) ? winc : binc;
            if (our_t < 0) our_t = 10000;
            int alloc = static_cast<int>(our_t / 28.0 + our_i * 0.70);
            int cap = (our_t > 5000) ? (our_t - 2000) : std::max(50, our_t / 4);
            go_cfg.movetime_ms = std::max(50, std::min(alloc, cap));
        }
        if (depth > 0) go_cfg.max_depth = depth;

        searcher_->set_config(go_cfg);
        Board snapshot = board_;
        fallback_move_ = legal[0];
        stop_flag_.store(false, std::memory_order_relaxed);
        ponder_flag_.store(is_ponder, std::memory_order_relaxed);
        bestmove_sent_.store(false, std::memory_order_relaxed);

        worker_ = std::thread([this, snapshot = std::move(snapshot)]() mutable {
            Move chosen = fallback_move_;
            Move ponder_mv = NULL_MOVE;
            try {
                SearchResult res = searcher_->search(
                    snapshot,
                    stop_flag_,
                    [this](const std::string& info) { send(info); },
                    &ponder_flag_
                );
                if (!res.best_move.is_null()) chosen = res.best_move;
                ponder_mv = res.ponder_move;
            } catch (const std::exception& e) {
                std::cerr << "[draw-chess-cpp] Search exception: " << e.what() << std::endl;
            }
            if (!bestmove_sent_.exchange(true)) {
                if (!ponder_mv.is_null()) {
                    send("bestmove " + chosen.to_uci() + " ponder " + ponder_mv.to_uci());
                } else {
                    send("bestmove " + chosen.to_uci());
                }
            }
        });
    }
};

}  // namespace

int main(int argc, char** argv) {
    init_attack_tables();
    init_encoder_tables();

    if (argc >= 2) {
        std::string arg1 = argv[1];
        if (arg1 == "--perft") {
            return run_perft_suite();
        }
        if (arg1 == "--dump-planes" && argc >= 3) {
            std::string fen = argv[2];
            std::vector<std::string> moves;
            for (int i = 3; i < argc; ++i) moves.push_back(argv[i]);
            return dump_planes_cmd(fen, moves);
        }
        if (arg1 == "--bench-gpu" && argc >= 3) {
            std::string model = argv[2];
            int bs = (argc >= 4) ? std::stoi(argv[3]) : 32;
            std::string prov = (argc >= 5) ? argv[4] : "cuda";
            try {
                return bench_gpu_cmd(model, bs, prov);
            } catch (const std::exception& e) {
                std::cerr << e.what() << std::endl;
                return 2;
            }
        }
    }

    UciApp app;
    app.run();
    return 0;
}
