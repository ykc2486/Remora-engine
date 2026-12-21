#include "ort_eval.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#ifndef _WIN32
#include <dlfcn.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace draw_chess {

namespace {

void preload_nvidia_libs() {
#ifndef _WIN32
    // Best-effort global preload of venv nvidia shared libs so CUDA/cuDNN symbols
    // resolve even if dlopen uses RTLD_LOCAL inside ORT provider bridges.
    const std::vector<std::string> base_dirs = {
        "/home/ykc2486/draw-chess/.venv/lib/python3.12/site-packages/nvidia",
    };
    const std::vector<std::string> lib_order = {
        "cu13/lib/libcudart.so.13",
        "cu13/lib/libnvrtc-builtins.so.13.5",
        "cu13/lib/libnvrtc.so.13",
        "cu13/lib/libnvJitLink.so.13",
        "cu13/lib/libcublasLt.so.13",
        "cu13/lib/libcublas.so.13",
        "cu13/lib/libcufft.so.12",
        "cu13/lib/libcurand.so.10",
        "cudnn/lib/libcudnn.so.9",
        "cudnn/lib/libcudnn_ops.so.9",
        "cudnn/lib/libcudnn_graph.so.9",
        "cudnn/lib/libcudnn_heuristic.so.9",
        "cudnn/lib/libcudnn_cnn.so.9",
        "cudnn/lib/libcudnn_adv.so.9",
        "cudnn/lib/libcudnn_engines_precompiled.so.9",
        "cudnn/lib/libcudnn_engines_runtime_compiled.so.9",
        "cudnn/lib/libcudnn_engines_tensor_ir.so.9",
    };
    for (const auto& base : base_dirs) {
        for (const auto& rel : lib_order) {
            std::string full = base + "/" + rel;
            if (std::filesystem::exists(full)) {
                dlopen(full.c_str(), RTLD_LAZY | RTLD_GLOBAL);
            }
        }
    }
#endif
}

void ensure_openvino_dll_path() {
#ifdef _WIN32
    const std::vector<std::filesystem::path> candidates = {
        std::filesystem::current_path() / ".venv" / "Lib" / "site-packages" / "openvino" / "libs",
        std::filesystem::current_path().parent_path() / ".venv" / "Lib" / "site-packages" / "openvino" / "libs",
    };
    for (const auto& dir : candidates) {
        if (std::filesystem::is_directory(dir) && std::filesystem::is_regular_file(dir / "openvino.dll")) {
            std::wstring wdir = dir.wstring();
            SetDllDirectoryW(wdir.c_str());
            const char* cur = std::getenv("PATH");
            std::string dir_str = dir.string();
            std::string new_path = cur ? (dir_str + ";" + cur) : dir_str;
            _putenv_s("PATH", new_path.c_str());
            break;
        }
    }
#endif
}

inline void check_ort_status(const OrtApi& api, OrtStatus* status, const char* ctx) {
    if (status != nullptr) {
        std::string msg = api.GetErrorMessage(status);
        api.ReleaseStatus(status);
        throw std::runtime_error(std::string("[draw-chess-cpp] ORT error in ") + ctx + ": " + msg);
    }
}

inline std::array<float, 3> normalize_wdl(float w, float d, float l) {
    w = std::max(0.0f, w);
    d = std::max(0.0f, d);
    l = std::max(0.0f, l);
    float s = w + d + l;
    if (s <= 0.0f || !std::isfinite(s)) {
        return {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    }
    return {w / s, d / s, l / s};
}

inline std::array<float, 3> softmax3(float a, float b, float c) {
    float m = std::max({a, b, c});
    float ea = std::exp(a - m);
    float eb = std::exp(b - m);
    float ec = std::exp(c - m);
    return normalize_wdl(ea, eb, ec);
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

}  // namespace

struct OrtGpuEvaluator::Impl {
    Ort::Env env;
    std::unique_ptr<Ort::Session> session;
    Ort::MemoryInfo mem_info;
    std::string input_name;
    std::string wdl_name;
    std::string policy_name;
    std::vector<float> encode_buf;
    std::vector<int> turn_buf;

    Impl()
        : env(ORT_LOGGING_LEVEL_WARNING, "draw-chess-cpp"),
          mem_info(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}
};

OrtGpuEvaluator::OrtGpuEvaluator(
    const std::string& model_path,
    const std::string& provider,
    int device_id,
    int intra_op_threads,
    bool wdl_is_probs
)
    : impl_(std::make_unique<Impl>()),
      model_path_(model_path),
      wdl_is_probs_(wdl_is_probs) {
    if (!std::filesystem::is_regular_file(model_path)) {
        throw std::runtime_error("[draw-chess-cpp] ONNX model not found: " + model_path);
    }

    const std::string prov = to_lower(provider);
    const bool is_openvino =
        (prov == "openvino" || prov == "openvino_gpu" || prov == "gpu" ||
         prov == "openvino_npu" || prov == "npu" || prov == "openvino_cpu");
    if (prov != "cuda" && prov != "tensorrt" && !is_openvino) {
        std::cerr << "[draw-chess-cpp] FATAL: Unsupported provider '" << provider
                  << "'. Refusing silent CPU fallback! Use 'openvino_gpu', 'openvino_npu', 'cuda', or 'tensorrt'." << std::endl;
        throw std::runtime_error("Unsupported execution provider: " + provider);
    }

    if (is_openvino) {
        ensure_openvino_dll_path();
    } else {
        preload_nvidia_libs();
    }

    const OrtApi& api = Ort::GetApi();
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    if (is_openvino) {
        std::string ov_device = "GPU";
        std::string ov_precision = "ACCURACY";
        if (prov == "openvino_npu" || prov == "npu") {
            ov_device = "NPU";
            ov_precision = "FP16";
        } else if (prov == "openvino_cpu") {
            ov_device = "CPU";
            ov_precision = "FP32";
        }
        std::string cache_dir = ".cache/openvino_cache";
        std::filesystem::create_directories(cache_dir);
        const char* keys[] = {"device_type", "precision", "cache_dir"};
        const char* vals[] = {ov_device.c_str(), ov_precision.c_str(), cache_dir.c_str()};
        OrtStatus* app = api.SessionOptionsAppendExecutionProvider(opts, "OpenVINO", keys, vals, 3);
        if (app != nullptr) {
            std::string msg = api.GetErrorMessage(app);
            api.ReleaseStatus(app);
            std::cerr << "[draw-chess-cpp] FATAL: OpenVINO EP unavailable (" << msg
                      << "). Refusing silent CPU fallback!" << std::endl;
            throw std::runtime_error("OpenVINO EP append failed: " + msg);
        }
        active_provider_ = "OpenVINOExecutionProvider(" + ov_device + "," + ov_precision + ")";
    } else if (prov == "tensorrt") {
        OrtTensorRTProviderOptionsV2* trt_opts = nullptr;
        check_ort_status(api, api.CreateTensorRTProviderOptions(&trt_opts), "CreateTensorRTProviderOptions");
        std::string dev_str = std::to_string(device_id);
        std::string cache_dir = ".cache/trt_cache";
        std::filesystem::create_directories(cache_dir);
        const char* keys[] = {
            "device_id",
            "trt_fp16_enable",
            "trt_engine_cache_enable",
            "trt_engine_cache_path",
        };
        const char* vals[] = {
            dev_str.c_str(),
            "1",
            "1",
            cache_dir.c_str(),
        };
        OrtStatus* upd = api.UpdateTensorRTProviderOptions(trt_opts, keys, vals, 4);
        if (upd != nullptr) {
            std::string msg = api.GetErrorMessage(upd);
            api.ReleaseStatus(upd);
            api.ReleaseTensorRTProviderOptions(trt_opts);
            std::cerr << "[draw-chess-cpp] FATAL: UpdateTensorRTProviderOptions failed: " << msg << std::endl;
            throw std::runtime_error("TensorRT EP options error: " + msg);
        }
        OrtStatus* app = api.SessionOptionsAppendExecutionProvider_TensorRT_V2(opts, trt_opts);
        api.ReleaseTensorRTProviderOptions(trt_opts);
        if (app != nullptr) {
            std::string msg = api.GetErrorMessage(app);
            api.ReleaseStatus(app);
            std::cerr << "[draw-chess-cpp] FATAL: TensorRT EP unavailable (" << msg
                      << "). Refusing silent CPU fallback!" << std::endl;
            throw std::runtime_error("TensorRT EP append failed: " + msg);
        }
        active_provider_ = "TensorrtExecutionProvider";
    } else {
        OrtCUDAProviderOptionsV2* cuda_opts = nullptr;
        check_ort_status(api, api.CreateCUDAProviderOptions(&cuda_opts), "CreateCUDAProviderOptions");
        std::string dev_str = std::to_string(device_id);
        const char* keys[] = {"device_id", "arena_extend_strategy", "cudnn_conv_algo_search"};
        const char* vals[] = {dev_str.c_str(), "kSameAsRequested", "EXHAUSTIVE"};
        OrtStatus* upd = api.UpdateCUDAProviderOptions(cuda_opts, keys, vals, 3);
        if (upd != nullptr) {
            std::string msg = api.GetErrorMessage(upd);
            api.ReleaseStatus(upd);
            api.ReleaseCUDAProviderOptions(cuda_opts);
            std::cerr << "[draw-chess-cpp] FATAL: UpdateCUDAProviderOptions failed: " << msg << std::endl;
            throw std::runtime_error("CUDA EP options error: " + msg);
        }
        OrtStatus* app = api.SessionOptionsAppendExecutionProvider_CUDA_V2(opts, cuda_opts);
        api.ReleaseCUDAProviderOptions(cuda_opts);
        if (app != nullptr) {
            std::string msg = api.GetErrorMessage(app);
            api.ReleaseStatus(app);
            std::cerr << "[draw-chess-cpp] FATAL: CUDA EP unavailable (" << msg
                      << "). Refusing silent CPU fallback!" << std::endl;
            throw std::runtime_error("CUDA EP append failed: " + msg);
        }
        active_provider_ = "CUDAExecutionProvider";
    }

#ifdef _WIN32
    std::wstring wmodel_path = std::filesystem::path(model_path).wstring();
    impl_->session = std::make_unique<Ort::Session>(impl_->env, wmodel_path.c_str(), opts);
#else
    impl_->session = std::make_unique<Ort::Session>(impl_->env, model_path.c_str(), opts);
#endif

    Ort::AllocatorWithDefaultOptions allocator;
    size_t n_in = impl_->session->GetInputCount();
    if (n_in == 0) {
        throw std::runtime_error("[draw-chess-cpp] ONNX model has no inputs");
    }
    impl_->input_name = impl_->session->GetInputNameAllocated(0, allocator).get();

    size_t n_out = impl_->session->GetOutputCount();
    for (size_t i = 0; i < n_out; ++i) {
        std::string name = impl_->session->GetOutputNameAllocated(i, allocator).get();
        auto ti = impl_->session->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo();
        auto shape = ti.GetShape();
        int64_t last_dim = shape.empty() ? -1 : shape.back();
        if (last_dim == 3 || name.find("wdl") != std::string::npos) {
            impl_->wdl_name = name;
        } else if (last_dim == POLICY_SIZE || name.find("policy") != std::string::npos) {
            impl_->policy_name = name;
        }
    }

    if (impl_->wdl_name.empty() || impl_->policy_name.empty()) {
        throw std::runtime_error(
            "[draw-chess-cpp] Failed to detect WDL/Policy output names in model: " + model_path
        );
    }

    std::cerr << "[draw-chess-cpp] Active Execution Provider: " << active_provider_
              << " (device_id=" << device_id << ") model=" << model_path
              << " in=" << impl_->input_name
              << " wdl=" << impl_->wdl_name
              << " policy=" << impl_->policy_name << std::endl;
}

OrtGpuEvaluator::~OrtGpuEvaluator() = default;

EvalResult OrtGpuEvaluator::evaluate(const Board& board) {
    std::vector<const Board*> ptrs{&board};
    std::vector<EvalResult> out;
    evaluate_batch(ptrs, out);
    return out[0];
}

void OrtGpuEvaluator::evaluate_batch(
    const std::vector<const Board*>& boards,
    std::vector<EvalResult>& out
) {
    const int n = static_cast<int>(boards.size());
    if (n == 0) {
        out.clear();
        return;
    }
    impl_->encode_buf.resize(static_cast<size_t>(n) * INPUT_TENSOR_SIZE);
    impl_->turn_buf.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        encode_classical_112(*boards[i], impl_->encode_buf.data() + static_cast<size_t>(i) * INPUT_TENSOR_SIZE);
        impl_->turn_buf[i] = boards[i]->turn();
    }
    evaluate_raw_batch(impl_->encode_buf.data(), n, impl_->turn_buf.data(), out);
}

void OrtGpuEvaluator::evaluate_raw_batch(
    const float* input_planes,
    int batch_size,
    const int* turns,
    std::vector<EvalResult>& out
) {
    if (batch_size <= 0) {
        out.clear();
        return;
    }

    const int64_t in_shape[4] = {batch_size, NUM_INPUT_PLANES, 8, 8};
    Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
        impl_->mem_info,
        const_cast<float*>(input_planes),
        static_cast<size_t>(batch_size) * INPUT_TENSOR_SIZE,
        in_shape,
        4
    );

    const char* in_names[1] = {impl_->input_name.c_str()};
    const char* out_names[2] = {impl_->wdl_name.c_str(), impl_->policy_name.c_str()};

    auto outputs = impl_->session->Run(
        Ort::RunOptions{nullptr},
        in_names,
        &in_tensor,
        1,
        out_names,
        2
    );

    const float* wdl_ptr = outputs[0].GetTensorData<float>();
    const float* pol_ptr = outputs[1].GetTensorData<float>();

    out.resize(static_cast<size_t>(batch_size));
    for (int i = 0; i < batch_size; ++i) {
        const float* wrow = wdl_ptr + static_cast<size_t>(i) * 3;
        std::array<float, 3> stm_wdl;
        if (wdl_is_probs_) {
            stm_wdl = normalize_wdl(wrow[0], wrow[1], wrow[2]);
        } else {
            stm_wdl = softmax3(wrow[0], wrow[1], wrow[2]);
        }

        // Convert side-to-move (W, D, L) to White perspective (pw, pd, pb)
        int turn = turns ? turns[i] : WHITE;
        if (turn == WHITE) {
            out[i].wdl_white = stm_wdl;
        } else {
            out[i].wdl_white = {stm_wdl[2], stm_wdl[1], stm_wdl[0]};
        }

        const float* prow = pol_ptr + static_cast<size_t>(i) * POLICY_SIZE;
        std::copy(prow, prow + POLICY_SIZE, out[i].policy_logits.begin());
    }
}

}  // namespace draw_chess
