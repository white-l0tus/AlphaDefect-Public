#include "sts2_aoti_runner.h"

#include <ATen/ops/empty.h>
#include <c10/core/InferenceMode.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#ifdef STS2_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace {
using Tensors = std::vector<at::Tensor>;
constexpr at::ScalarType types[] = {at::kFloat, at::kLong, at::kInt, at::kBool, at::kBFloat16};

void error(char* buf, size_t len, const char* message) noexcept {
    if (buf && len) std::snprintf(buf, len, "%s", message);
}

Tensors staging(const std::string& spec, bool pinned) {
    std::istringstream stream(spec);
    Tensors result;
    int dtype, rank;
    while (stream >> dtype) {
        if (!(stream >> rank) || rank < 0 || rank > 16 || dtype < 0 || dtype >= std::size(types))
            throw std::invalid_argument("bad STS2 tensor spec");
        std::vector<int64_t> shape(rank);
        for (auto& n : shape)
            if (!(stream >> n) || n < 0) throw std::invalid_argument("bad STS2 shape");
        result.push_back(at::empty(shape, at::TensorOptions().dtype(types[dtype]).pinned_memory(pinned)));
    }
    if (!stream.eof() || result.empty()) throw std::invalid_argument("bad STS2 metadata");
    return result;
}

void validate(const Tensors& expected, const Sts2TensorDesc* desc, int32_t count) {
    if (!desc || count < 0 || size_t(count) != expected.size())
        throw std::invalid_argument("wrong tensor count or null descriptor");
    for (int i = 0; i < count; ++i) {
        const auto& d = desc[i];
        const auto& t = expected[i];
        if ((!d.data && t.numel()) || d.dtype < 0 || d.dtype >= std::size(types) ||
            types[d.dtype] != t.scalar_type() || d.ndim != t.dim() || (d.ndim && !d.shape) ||
            !std::equal(t.sizes().begin(), t.sizes().end(), d.shape))
            throw std::invalid_argument("invalid tensor descriptor at index " + std::to_string(i));
    }
}
} // namespace

struct Sts2AotiHandle {
    std::mutex mutex;
    torch::inductor::AOTIModelPackageLoader loader;
    Tensors host_in, host_out, inputs, outputs;
#ifdef STS2_CUDA
    std::optional<c10::cuda::CUDAStream> stream;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
#endif

    Sts2AotiHandle(const char* path, int index) : loader(path, "model", true, 1, index) {
        const auto meta = loader.get_metadata();
        if (meta.at("STS2_DEVICE") != (index < 0 ? "cpu" : "cuda"))
            throw std::invalid_argument("package device mismatch");
        host_in = staging(meta.at("STS2_INPUTS"), index >= 0);
        host_out = staging(meta.at("STS2_OUTPUTS"), index >= 0);
#ifdef STS2_CUDA
        if (index >= 0) {
            stream = c10::cuda::getStreamFromPool(false, index);
            c10::cuda::CUDAStreamGuard guard(*stream);
            for (const auto& t : host_in)
                inputs.push_back(at::empty(t.sizes(), t.options().pinned_memory(false).device(at::kCUDA, index)));
        }
#endif
    }

    void forward(void* raw_stream) {
        if (raw_stream)
            for (size_t i = 0; i < inputs.size(); ++i) inputs[i].copy_(host_in[i], true);
        outputs = loader.run(raw_stream ? inputs : host_in, raw_stream);
        if (outputs.size() != host_out.size()) throw std::runtime_error("wrong output count");
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (outputs[i].sizes() != host_out[i].sizes() || outputs[i].scalar_type() != host_out[i].scalar_type())
                throw std::runtime_error("wrong output shape or dtype");
            host_out[i].copy_(outputs[i], raw_stream != nullptr);
        }
    }

    void execute() {
#ifdef STS2_CUDA
        if (stream) {
            c10::cuda::CUDAStreamGuard guard(*stream);
            if (!graph) {
                // 최초 유효 입력으로 준비 실행. 양방향 전송까지 고정 주소로 캡처한다.
                forward(stream->stream());
                stream->synchronize();
                auto capture = std::make_unique<at::cuda::CUDAGraph>();
                capture->capture_begin({0, 0}, cudaStreamCaptureModeThreadLocal);
                try {
                    forward(stream->stream());
                } catch (...) {
                    capture->capture_end();
                    throw;
                }
                capture->capture_end();
                graph = std::move(capture);
            }
            graph->replay();
            stream->synchronize();
            return;
        }
#endif
        forward(nullptr);
    }
};

extern "C" Sts2AotiHandle* sts2_aoti_load(const char* path, int32_t index, char* buf, size_t len) {
    try {
        error(buf, len, "");
        if (!path || !*path) throw std::invalid_argument("missing package path");
        if (index > INT8_MAX) throw std::invalid_argument("invalid device index");
#ifdef STS2_CUDA
        c10::cuda::OptionalCUDAGuard guard;
        if (index >= 0) guard.set_index(index);
#else
        if (index >= 0) throw std::invalid_argument("CPU-only libtorch");
#endif
        return new Sts2AotiHandle(path, index < 0 ? -1 : index);
    } catch (const std::exception& e) { error(buf, len, e.what()); }
      catch (...) { error(buf, len, "unknown load error"); }
    return nullptr;
}

extern "C" int32_t sts2_aoti_run(Sts2AotiHandle* h, const Sts2TensorDesc* in, int32_t ni,
                                  Sts2TensorDesc* out, int32_t no, char* buf, size_t len) {
    try {
        error(buf, len, "");
        if (!h) throw std::invalid_argument("null handle");
        std::lock_guard lock(h->mutex);
        c10::InferenceMode inference;
        validate(h->host_in, in, ni);
        validate(h->host_out, out, no);
        for (int i = 0; i < ni; ++i)
            if (auto n = h->host_in[i].nbytes()) std::memcpy(h->host_in[i].data_ptr(), in[i].data, n);
        h->execute();
        for (int i = 0; i < no; ++i)
            if (auto n = h->host_out[i].nbytes()) std::memcpy(const_cast<void*>(out[i].data), h->host_out[i].data_ptr(), n);
        return 0;
    } catch (const std::exception& e) { error(buf, len, e.what()); }
      catch (...) { error(buf, len, "unknown run error"); }
    return -1;
}

extern "C" void sts2_aoti_free(Sts2AotiHandle* handle) {
    try { delete handle; } catch (...) {}
}
