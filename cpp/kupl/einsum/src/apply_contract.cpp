/*
 * ============================================================================
 * apply_contract.cpp — KUPL(CPU) 数值执行引擎（version-2 计划 / compiled
 *                      context / sandwich 与 batch-dot 快路径）
 * ============================================================================
 *
 * 一、文件职责
 *   实现冻结 C ABI 的数值入口与 compiled-context 扩展：
 *     * `applyContractQcd`：解析 version-2 计划并执行；
 *     * `applyCompileQcd` / `applyCompiledQcd` / `applyDestroyQcd`：
 *       解析计划一次、缓存解析结果，重复执行时复用解析后的 `ExecutionPlan`；
 *     * 内部 `execute_parsed_contract` 也被声明于 `einsum_topology.h`，供其他
 *       TU 认识其签名（拓扑入口本身只走编译期步表，不再调用本函数）。
 *   数值实现为自包含 CPU 执行器：pack/unpack（转置拷贝）、一元归约、
 *   batched GEMM（动态加载 CBLAS/OpenBLAS）、M=N=1 的 batch-dot 快路径以及
 *   4×4 gamma sandwich 融合快路径。
 *
 * 二、在原生收缩栈中的位置与 Python 对应
 *   - 计划解析：共享 `einsum_runtime.h` / `src/runtime.cpp`；计划字节由
 *     `pyqcd/einsum/_native_plan.py` 生成。
 *   - 规划：`applyPlanQcd`（`apply_plan.cpp` + `plan_core.cpp`）。
 *   - 固定步表执行器：`dedicated_apply.cpp`（`qcd_kupl_dedicated_apply`），
 *     与本文件共享同一套 BLAS 发现/线程约定，但步表由
 *     `_kernel_kupl.py::_dedicated_plan` 展开。
 *   - 拓扑步表执行器：`topology_apply.cpp`（`qcd_kupl_topology_apply`）。
 *   - Python 调用侧：
 *       * `pyqcd/einsum/_native.py::execute/compile`；
 *       * `pyqcd/einsum/kupl/einsum.py::execute` / `compile_program`（ctypes
 *         绑定 `applyContractQcd` 与三入口）；
 *       * `pyqcd/einsum/cuda/einsum.pyx::contract_plan` 在 CUDA 库上走对应
 *         实现（本文件只属于 KUPL `.so`，不参与 CUDA 构建）。
 *
 * 三、ABI / 数据布局 / 错误码
 *   - `applyContractQcd(plan, tensors, out, params)`：四个参数都是 int64 地址。
 *     `plan` 指向 version-2 字节流；`tensors` 指向 `int64_t[num_inputs]` 地址表
 *     （每项是主机缓冲地址）；`out` 指向 `int64_t[1]`（输出主机缓冲地址）；
 *     `params` 必须非空但当前实现不消费其内容（保留以对齐冻结 ABI）。
 *     注意 Cython/ctypes 传的是“地址的地址”：地址表本身也在调用方内存中。
 *   - compiled context：`applyCompileQcd(plan, params, out_context)` 把不透明
 *     堆指针写入 `int64_t* out_context`；`applyCompiledQcd(context, tensors,
 *     out, params)` 解引用该指针；`applyDestroyQcd(context)` 释放并清零 magic。
 *     上下文带魔数 `0x5143454b55504c58`（与 CUDA 不同），禁止跨后端传递。
 *   - 数据按 C 行主序连续；复数使用交错 `(re, im)` 对（`std::complex` 仅用于
 *     类型宽度/语义）。dtype_id 为 0..3 四类 IEEE 精度，混合精度在此不处理。
 *   - 状态码：0 成功；1 参数/计划/形状校验失败；2 内存不足；3 内部错误。
 *     fail-closed：任何非 0 返回都不保证 `out` 完整。
 *   - 调试环境变量：`PYQCD_EINSUM_TRACE`（非空即打印步骤/耗时）、
 *     `PYQCD_EINSUM_DISABLE_FUSED`（强制关闭 4×4 sandwich 融合路径，用于
 *     A/B 对照）、`PYQCD_EINSUM_CBLAS_LIB`（指定 CBLAS/OpenBLAS 动态库路径）。
 *
 * 四、关键实现与注意事项
 *   - CBLAS 通过 `dlopen`/`dlsym` 动态发现（见 `load_cblas`），同时支持
 *     LP64（`cblas_*gemm`）与 SciPy/ILP64（`scipy_cblas_*gemm64_`）符号；
 *     不需要链接期 BLAS 头，但运行时必须能找到至少四个 GEMM 符号。
 *   - 大缓冲由进程级 `BufferPool` 复用（>=512 KiB 且总缓存 <=1 GiB），避免每次
 *     调用重复 mmap/缺页；池只增不缩是性能设计，不是泄漏。
 *   - `transpose_copy` 合并相邻连续轴、把源步长 1 的轴移入内层，按元素宽度
 *     （16/8/4 字节）选固定宽度拷贝，并对大张量按 OpenMP 切分；`reduce_values`
 *     与 `execute_unary` 处理一元转置/归约（不做并行）。
 *   - `execute_pair` 会在左右交换中选需要 pack 较少的一侧（`pack_score`）；
 *     `m==n==1` 走 `batched_dot_values` 不分配 pack；`k==0` 直接清零结果；
 *     其他走 `batched_gemm`（left `[B,M,K]`、right `[B,N,K]`，CBLAS 使用
 *     transpose-B）。
 *   - sandwich 快路径识别 `ab,...bce,cd->...dae` 两步收缩，绕过中间 tmatmul；
 *     仅接受无标签、形状精确匹配、4×4 gamma 且未设置关闭开关的输入。
 *   - 入口内所有异常在 C ABI 边界捕获；内部辅助函数通过 bool 返回并保持
 *     输出不变性。无全局 CPU 数值状态；CBLAS 句柄/函数表在 `call_once` 后只读。
 */

#include "einsum_define.h"
#include "einsum_runtime.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using pyqcd_einsum::ExecutionPlan;
using pyqcd_einsum::ExecutionStep;
using pyqcd_einsum::PairPlan;
using pyqcd_einsum::TensorMeta;
using pyqcd_einsum::UnaryPlan;

/* 诊断开关：`PYQCD_EINSUM_TRACE` 存在即开启（每次调用现读环境变量，便于
 * 同一进程内切换调试）。关闭时不进入计时/打印分支。 */
bool trace_enabled() {
    static const bool enabled = std::getenv("PYQCD_EINSUM_TRACE") != nullptr;
    return enabled;
}

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    const auto elapsed = std::chrono::steady_clock::now() - start;
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

/* CBLAS 枚举值硬编码（与 cblas.h 的 CblasRowMajor/CblasNoTrans/CblasTrans
 * 数值一致），避免本 TU 包含 BLAS 头或依赖链接期库。 */
constexpr int kCblasRowMajor = 101;
constexpr int kCblasNoTrans = 111;
constexpr int kCblasTrans = 112;

/* ABI 地址（int64）-> 类型指针；0 地址视为 nullptr，由调用方在解引用前做
 * 校验。注意此处不校验地址区间/对齐，调用方需自行保证。 */
template <typename Type>
const Type* as_const_pointer(int64_t address) {
    if (address == 0) {
        return nullptr;
    }
    return reinterpret_cast<const Type*>(static_cast<std::intptr_t>(address));
}

template <typename Type>
Type* as_pointer(int64_t address) {
    if (address == 0) {
        return nullptr;
    }
    return reinterpret_cast<Type*>(static_cast<std::intptr_t>(address));
}

/* 以下一组 checked_* / valid_shape / scalar_size / element_size 为数值内核
 * 的安全基础：乘法/字节数/形状乘积全部检查负值与 int64/size_t 溢出；失败
 * 返回 false 或 0，由上层映射为 QCD_STATUS_INVALID。复数元素宽度 = 2×实部。 */
bool checked_mul(int64_t left, int64_t right, int64_t* result) {
    if (left < 0 || right < 0 ||
        (left != 0 && right > std::numeric_limits<int64_t>::max() / left)) {
        return false;
    }
    *result = left * right;
    return true;
}

bool checked_product(const std::vector<int64_t>& shape, int64_t* result) {
    int64_t product = 1;
    for (int64_t extent : shape) {
        if (!checked_mul(product, extent, &product)) {
            return false;
        }
    }
    *result = product;
    return true;
}

bool checked_bytes(int64_t count, std::size_t element_size, std::size_t* bytes) {
    if (count < 0 || element_size == 0 ||
        static_cast<uint64_t>(count) >
            static_cast<uint64_t>(std::numeric_limits<std::size_t>::max() / element_size)) {
        return false;
    }
    *bytes = static_cast<std::size_t>(count) * element_size;
    return true;
}

bool valid_shape(const std::vector<int64_t>& shape) {
    return std::all_of(shape.begin(), shape.end(), [](int64_t extent) { return extent >= 0; });
}

std::size_t scalar_size(int32_t dtype_id) {
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
        case QCD_DTYPE_FLOAT64:
            return sizeof(double);
        case QCD_DTYPE_COMPLEX64:
        case QCD_DTYPE_FLOAT32:
            return sizeof(float);
        default:
            return 0;
    }
}

std::size_t element_size(int32_t dtype_id) {
    const std::size_t scalar = scalar_size(dtype_id);
    if (dtype_id == QCD_DTYPE_COMPLEX128 || dtype_id == QCD_DTYPE_COMPLEX64) {
        return 2 * scalar;
    }
    return scalar;
}

bool tensors_match(const std::vector<int32_t>& left, const std::vector<int32_t>& right) {
    return left == right;
}

bool contains_label(const std::vector<int32_t>& labels, int32_t label) {
    return std::find(labels.begin(), labels.end(), label) != labels.end();
}

int64_t label_position(const std::vector<int32_t>& labels, int32_t label) {
    const auto found = std::find(labels.begin(), labels.end(), label);
    return found == labels.end() ? -1 : static_cast<int64_t>(found - labels.begin());
}

/* Recycles the large step buffers: a fresh 256 MiB mapping costs ~90 ms of
 * first-touch page faults, and a single E1 call maps about 1 GiB.
 * 中文：进程级主机缓冲池。`acquire` 优先复用大小落在 [bytes, 2*bytes] 的最
 * 小块（最佳适配），否则 `posix_memalign(64, bytes)` 新分配；`release` 只
 * 回收 >=512 KiB 且总缓存不超过 1 GiB 的块，其余直接 free。内部互斥量保护，
 * 只增不缩（进程退出析构释放）。这是性能缓存，不是内存泄漏；不保证清零。 */
class BufferPool {
  public:
    BufferPool() = default;
    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    ~BufferPool() {
        for (Block& block : blocks_) {
            std::free(block.data);
        }
    }

    uint8_t* acquire(std::size_t bytes, std::size_t* capacity) {
        *capacity = bytes;
        if (bytes == 0) {
            return nullptr;
        }
        std::lock_guard<std::mutex> guard(mutex_);
        std::size_t best = blocks_.size();
        for (std::size_t index = 0; index < blocks_.size(); ++index) {
            const std::size_t available = blocks_[index].bytes;
            if (available < bytes || available > bytes * 2) {
                continue;
            }
            if (best == blocks_.size() || available < blocks_[best].bytes) {
                best = index;
            }
        }
        if (best != blocks_.size()) {
            const Block block = blocks_[best];
            blocks_[best] = blocks_.back();
            blocks_.pop_back();
            cached_ -= block.bytes;
            *capacity = block.bytes;
            return block.data;
        }
        void* allocated = nullptr;
        if (posix_memalign(&allocated, 64, bytes) != 0) {
            return nullptr;
        }
        return static_cast<uint8_t*>(allocated);
    }

    void release(uint8_t* data, std::size_t bytes) {
        if (data == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> guard(mutex_);
        if (bytes >= kMinPooledBytes && cached_ + bytes <= kMaxPooledBytes) {
            blocks_.push_back(Block{data, bytes});
            cached_ += bytes;
            return;
        }
        std::free(data);
    }

  private:
    static constexpr std::size_t kMinPooledBytes = std::size_t(1) << 19;
    static constexpr std::size_t kMaxPooledBytes = std::size_t(1) << 30;

    struct Block {
        uint8_t* data;
        std::size_t bytes;
    };

    std::mutex mutex_;
    std::vector<Block> blocks_;
    std::size_t cached_ = 0;
};

/* 进程级单例（首次使用构造）；C++11 局部静态初始化线程安全。 */
BufferPool& buffer_pool() {
    static BufferPool pool;
    return pool;
}

/* RAII 缓冲句柄：持有 `BufferPool` 借出的内存，析构时归还；支持 move 不支持
 * 拷贝。`allocate(0)` 合法（data 为空）；实际分配失败返回 false。 */
class Buffer {
  public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept : data_(other.data_), bytes_(other.bytes_) {
        other.data_ = nullptr;
        other.bytes_ = 0;
    }

    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            bytes_ = other.bytes_;
            other.data_ = nullptr;
            other.bytes_ = 0;
        }
        return *this;
    }

    ~Buffer() { release(); }

    bool allocate(std::size_t bytes) {
        release();
        if (bytes == 0) {
            return true;
        }
        data_ = buffer_pool().acquire(bytes, &bytes_);
        return data_ != nullptr;
    }

    uint8_t* data() {
        return data_;
    }

    const uint8_t* data() const {
        return data_;
    }

  private:
    void release() noexcept {
        buffer_pool().release(data_, bytes_);
        data_ = nullptr;
        bytes_ = 0;
    }

    uint8_t* data_ = nullptr;
    std::size_t bytes_ = 0;
};

/* 执行期活表中的一个槽位：
 *   - 输入槽 data() 返回 external（调用方指针），不拥有内存；
 *   - 中间/结果槽由 execute_unary/execute_pair 分配 `storage` 并置
 *     `owns_storage=true`，data() 返回池缓冲；
 *   - `labels`/`shape` 记录已知元数据（`has_labels` 区分“已有标签”与刚分配的
 *     无标签槽）；`resolve_input` 用预期标签与槽位已记录标签比对。 */
struct SlotData {
    const uint8_t* external = nullptr;
    Buffer storage;
    bool owns_storage = false;
    std::vector<int32_t> labels;
    std::vector<int64_t> shape;
    bool has_labels = false;

    const uint8_t* data() const {
        return owns_storage ? storage.data() : external;
    }
};

/* CBLAS 函数指针签名：LP64 用 int 长度（cblas_*gemm），ILP64/SciPy 用
 * int64_t（scipy_cblas_*gemm64_）。复数版 alpha/beta 以 void* 指向本精度
 * 复常量；所有函数均为行主序（RowMajor）+ 3 个显式 trans 参数形态。 */
using SgemmFn = void (*)(int, int, int, int, int, int, float, const void*, int, const void*, int,
                         float, void*, int);
using DgemmFn = void (*)(int, int, int, int, int, int, double, const void*, int, const void*,
                         int, double, void*, int);
using CgemmFn = void (*)(int, int, int, int, int, int, const void*, const void*, int,
                         const void*, int, const void*, void*, int);
using ZgemmFn = void (*)(int, int, int, int, int, int, const void*, const void*, int,
                         const void*, int, const void*, void*, int);
using Sgemm64Fn = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, float,
                           const void*, int64_t, const void*, int64_t, float, void*, int64_t);
using Dgemm64Fn = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, double,
                           const void*, int64_t, const void*, int64_t, double, void*, int64_t);
using Cgemm64Fn = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           const void*, const void*, int64_t, const void*, int64_t,
                           const void*, void*, int64_t);
using Zgemm64Fn = void (*)(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           const void*, const void*, int64_t, const void*, int64_t,
                           const void*, void*, int64_t);

/* 动态解析出的 CBLAS 能力表：保留 dlopen 句柄（防止卸载）、8 个函数指针
 * （32/64 位各四个精度）与 ILP64 标志。`complete()` 要求某组长度的四个精度
 * 全部齐备（当前 `batched_gemm` 也依赖四个符号齐全，即使某次只用一个 dtype）。 */
struct CblasApi {
    void* handle = nullptr;
    SgemmFn sgemm = nullptr;
    DgemmFn dgemm = nullptr;
    CgemmFn cgemm = nullptr;
    ZgemmFn zgemm = nullptr;
    Sgemm64Fn sgemm64 = nullptr;
    Dgemm64Fn dgemm64 = nullptr;
    Cgemm64Fn cgemm64 = nullptr;
    Zgemm64Fn zgemm64 = nullptr;
    bool ilp64 = false;

    bool complete() const {
        return sgemm64 != nullptr && dgemm64 != nullptr && cgemm64 != nullptr &&
                   zgemm64 != nullptr
               ? true
               : sgemm != nullptr && dgemm != nullptr && cgemm != nullptr &&
                     zgemm != nullptr;
    }
};

/* dlsym 绑定辅助：dlsym 返回 void*，按 POSIX 用 memcpy 写入函数指针，避免
 * 直接函数指针转换的未定义行为；符号缺失时把目标置 nullptr 返回 false。 */
template <typename Function>
bool bind_symbol(void* handle, const char* name, Function* function) {
    *function = nullptr;
    void* symbol = dlsym(handle, name);
    if (symbol == nullptr) {
        return false;
    }
    static_assert(sizeof(Function) == sizeof(symbol), "dlsym function-pointer size mismatch");
    std::memcpy(function, &symbol, sizeof(Function));
    return true;
}

bool bind_cblas(void* handle, CblasApi* api) {
    return bind_symbol(handle, "cblas_sgemm", &api->sgemm) &&
           bind_symbol(handle, "cblas_dgemm", &api->dgemm) &&
           bind_symbol(handle, "cblas_cgemm", &api->cgemm) &&
           bind_symbol(handle, "cblas_zgemm", &api->zgemm);
}

bool bind_cblas64(void* handle, CblasApi* api) {
    const bool ready =
        bind_symbol(handle, "scipy_cblas_sgemm64_", &api->sgemm64) &&
        bind_symbol(handle, "scipy_cblas_dgemm64_", &api->dgemm64) &&
        bind_symbol(handle, "scipy_cblas_cgemm64_", &api->cgemm64) &&
        bind_symbol(handle, "scipy_cblas_zgemm64_", &api->zgemm64);
    api->ilp64 = ready;
    return ready;
}

/* CBLAS 动态发现顺序：
 *   1. 若设置了 `PYQCD_EINSUM_CBLAS_LIB`，先 dlopen 该路径（支持 SciPy
 *      ILP64 符号或普通 cblas 符号，二选一绑定成功即用）；
 *   2. 尝试进程内已加载符号 `RTLD_DEFAULT`（例如 Python 已导入 numpy/cupy
 *      带入的 OpenBLAS）；
 *   3. 依次 dlopen `libcblas.so.3`、`libcblas.so`、`libopenblas.so.0`、
 *      `libopenblas.so`、macOS 的 `.dylib` 变体。
 * 失败时不 dlclose 成功句柄（保持符号可解析）；全部失败返回空 API，后续
 * `complete()` 为 false，GEMM 路径 fail-closed。注意 KUPL 构建期 `make.sh`
 * 已强制要求 BLAS 可发现，此处仍保留运行期探测以支持环境切换。 */
CblasApi load_cblas() {
    CblasApi api;
    const char* requested = std::getenv("PYQCD_EINSUM_CBLAS_LIB");
    if (requested != nullptr && requested[0] != '\0') {
        void* handle = dlopen(requested, RTLD_NOW | RTLD_LOCAL);
        if (handle != nullptr) {
            CblasApi requested_api;
            requested_api.handle = handle;
            if (bind_cblas64(handle, &requested_api) ||
                bind_cblas(handle, &requested_api)) {
                return requested_api;
            }
            dlclose(handle);
        }
    }
    if (bind_cblas(RTLD_DEFAULT, &api)) {
        return api;
    }

    constexpr std::array<const char*, 6> candidates = {
        "libcblas.so.3", "libcblas.so", "libopenblas.so.0", "libopenblas.so",
        "libopenblas.dylib", "libcblas.dylib"};
    for (const char* candidate : candidates) {
        void* handle = dlopen(candidate, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            continue;
        }
        CblasApi candidate_api;
        candidate_api.handle = handle;
        if (bind_cblas(handle, &candidate_api)) {
            return candidate_api;
        }
        dlclose(handle);
    }
    return CblasApi{};
}

const CblasApi& cblas_api() {
    static CblasApi api;
    static std::once_flag initialized;
    std::call_once(initialized, [] { api = load_cblas(); });
    return api;
}

bool allocate_buffer(Buffer* buffer, int64_t count, int32_t dtype_id) {
    std::size_t bytes = 0;
    return checked_bytes(count, element_size(dtype_id), &bytes) && buffer->allocate(bytes);
}

/* 计划内形状必须严格等于 sizes[label]（用于步骤输出元数据）；与下面的
 * `validate_actual_shape` 不同，这里不允许 size-1 广播。 */
bool shape_matches_symbols(const TensorMeta& tensor, const std::vector<int64_t>& sizes) {
    if (tensor.labels.size() != tensor.shape.size()) {
        return false;
    }
    for (std::size_t axis = 0; axis < tensor.labels.size(); ++axis) {
        const int32_t label = tensor.labels[axis];
        if (label < 0 || static_cast<std::size_t>(label) >= sizes.size() ||
            tensor.shape[axis] < 0 || tensor.shape[axis] != sizes[static_cast<std::size_t>(label)]) {
            return false;
        }
    }
    return true;
}

/* 实际张量形状校验：逐轴要求 label 合法且实际 extent == sizes[label] 或 1
 * （允许 size-1 广播）；不接受负 extent 或其它不等长。 */
bool validate_actual_shape(const TensorMeta& tensor, const std::vector<int64_t>& sizes) {
    if (tensor.labels.size() != tensor.shape.size()) {
        return false;
    }
    for (std::size_t axis = 0; axis < tensor.labels.size(); ++axis) {
        const int32_t label = tensor.labels[axis];
        if (label < 0 || static_cast<std::size_t>(label) >= sizes.size()) {
            return false;
        }
        const int64_t expected = sizes[static_cast<std::size_t>(label)];
        const int64_t actual = tensor.shape[axis];
        if (actual < 0 || (actual != expected && actual != 1)) {
            return false;
        }
    }
    return true;
}

/* 把活表槽位与计划期望元数据合并成“实际张量元数据”：若槽位已知标签必须与
 * expected 一致；形状必须与 expected rank 相同（值由调用方实际张量决定），
 * 再经 validate_actual_shape 检查广播/尺寸。用于逐步执行前解析输入槽。 */
bool resolve_input(const SlotData& slot, const TensorMeta& expected,
                   const std::vector<int64_t>& sizes, TensorMeta* actual) {
    if (slot.has_labels && !tensors_match(slot.labels, expected.labels)) {
        return false;
    }
    if (slot.shape.size() != expected.labels.size()) {
        return false;
    }
    *actual = expected;
    actual->shape = slot.shape;
    return validate_actual_shape(*actual, sizes);
}

/* One loop level of a strided copy: ``destination`` advances by the element
 * size, ``source`` by ``source_step`` elements.
 * 中文：转置拷贝循环的一级轴描述：`extent` 轴长；`source_step` 为源侧元素
 * 步长（0 表示广播）；`dest_step` 为目的侧元素步长。`copy_axes_fixed` 按
 * 增量里程计遍历，最内轴按步长分支做连续 memcpy / 广播 / strided copy。 */
struct CopyAxis {
    int64_t extent = 1;
    int64_t source_step = 0;
    int64_t dest_step = 0;
};

/* 固定宽度拷贝字：16 字节（complex128）用两个 uint64；8/4 字节用
 * uint64_t/uint32_t。`copy_axes_fixed` 对最内轴连续时直接 memcpy，步长 0 时
 * 广播填充，其余按 step 搬运；固定宽度避免内部逐字节分支。 */
struct alignas(16) Word128 {
    uint64_t low;
    uint64_t high;
};

template <typename Word>
void copy_axes_fixed(uint8_t* output, const uint8_t* input, const std::vector<CopyAxis>& axes,
                     int64_t begin, int64_t end) {
    const std::size_t outer = axes.size() - 1;
    const int64_t item_size = static_cast<int64_t>(sizeof(Word));
    const CopyAxis inner = axes[outer];
    std::vector<int64_t> coordinates(outer, 0);
    int64_t remainder = begin;
    int64_t source_index = 0;
    int64_t dest_index = 0;
    for (std::size_t reverse = outer; reverse > 0; --reverse) {
        const std::size_t axis = reverse - 1;
        coordinates[axis] = remainder % axes[axis].extent;
        remainder /= axes[axis].extent;
        source_index += coordinates[axis] * axes[axis].source_step;
        dest_index += coordinates[axis] * axes[axis].dest_step;
    }
    const int64_t inner_step = inner.source_step * item_size;
    const int64_t inner_span = inner.extent * item_size;
    for (int64_t index = begin; index < end; ++index) {
        uint8_t* target = output + dest_index * item_size;
        const uint8_t* value = input + source_index * item_size;
        if (inner.source_step == 1) {
            std::memcpy(target, value, static_cast<std::size_t>(inner_span));
        } else if (inner_step == 0) {
            Word first;
            std::memcpy(&first, value, sizeof(Word));
            for (int64_t lane = 0; lane < inner.extent; ++lane) {
                std::memcpy(target + lane * item_size, &first, sizeof(Word));
            }
        } else {
            for (int64_t lane = 0; lane < inner.extent; ++lane) {
                Word element;
                std::memcpy(&element, value + lane * inner_step, sizeof(Word));
                std::memcpy(target + lane * item_size, &element, sizeof(Word));
            }
        }
        if (index + 1 == end) {
            break;
        }
        for (std::size_t reverse = outer; reverse > 0; --reverse) {
            const std::size_t axis = reverse - 1;
            if (++coordinates[axis] < axes[axis].extent) {
                source_index += axes[axis].source_step;
                dest_index += axes[axis].dest_step;
                break;
            }
            coordinates[axis] = 0;
            source_index -= axes[axis].source_step * (axes[axis].extent - 1);
            dest_index -= axes[axis].dest_step * (axes[axis].extent - 1);
        }
    }
}

void copy_axes_generic(uint8_t* output, const uint8_t* input,
                       const std::vector<CopyAxis>& axes, std::size_t item_size, int64_t begin,
                       int64_t end) {
    const std::size_t outer = axes.size() - 1;
    const CopyAxis inner = axes[outer];
    std::vector<int64_t> coordinates(outer, 0);
    int64_t remainder = begin;
    int64_t source_index = 0;
    int64_t dest_index = 0;
    for (std::size_t reverse = outer; reverse > 0; --reverse) {
        const std::size_t axis = reverse - 1;
        coordinates[axis] = remainder % axes[axis].extent;
        remainder /= axes[axis].extent;
        source_index += coordinates[axis] * axes[axis].source_step;
        dest_index += coordinates[axis] * axes[axis].dest_step;
    }
    for (int64_t index = begin; index < end; ++index) {
        uint8_t* target = output + dest_index * static_cast<int64_t>(item_size);
        const uint8_t* value = input + source_index * static_cast<int64_t>(item_size);
        for (int64_t lane = 0; lane < inner.extent; ++lane) {
            std::memcpy(target + lane * static_cast<int64_t>(item_size),
                        value + lane * inner.source_step * static_cast<int64_t>(item_size),
                        item_size);
        }
        if (index + 1 == end) {
            break;
        }
        for (std::size_t reverse = outer; reverse > 0; --reverse) {
            const std::size_t axis = reverse - 1;
            if (++coordinates[axis] < axes[axis].extent) {
                source_index += axes[axis].source_step;
                dest_index += axes[axis].dest_step;
                break;
            }
            coordinates[axis] = 0;
            source_index -= axes[axis].source_step * (axes[axis].extent - 1);
            dest_index -= axes[axis].dest_step * (axes[axis].extent - 1);
        }
    }
}

/* 通用转置/打包拷贝（pack = 沿轴重排到 C 连续目的布局）：
 *   - `destination_to_source[dest_axis]` 给出目的第 i 轴来自源张量的物理轴；
 *     要求映射是合法排列（每个源轴恰出现一次）且轴长一致或源轴为 1；
 *   - 先计算目的字节数并按需从 `BufferPool` 分配；
 *   - 把源步长/目的步长组成 `CopyAxis`，折叠相邻可合并轴（源步长延续且目的
 *     连续），加入广播步长 0；若最内层源步长不是 1，尝试把源步长 1 的轴
 *     交换到次内层（倒数第二）以改善读局部性；
 *   - 小元素按 item_size 选择 16/8/4 字节固定宽度路径，其它走 generic；
 *   - 目的元素数 >=32768 时按 `destination_count/65536` 限线程（避免小张量
 *     OpenMP 启动开销），在 `outer` 维度瓜分（或 `outer==0` 时沿唯一内轴切分）。
 * 成功返回 true；源形状/映射不合法、分配失败或源为空而需读取时返回 false。
 * 不要求 source 与 destination 重叠（本函数不处理叠层，调用方保证分开）。 */
bool transpose_copy(const uint8_t* source, const std::vector<int64_t>& source_shape,
                    const std::vector<int64_t>& destination_shape,
                    const std::vector<int32_t>& destination_to_source, std::size_t item_size,
                    Buffer* destination) {
    if (source_shape.size() != destination_shape.size() ||
        source_shape.size() != destination_to_source.size() || !valid_shape(source_shape) ||
        !valid_shape(destination_shape)) {
        return false;
    }

    std::vector<bool> seen(source_shape.size(), false);
    for (int32_t source_axis : destination_to_source) {
        if (source_axis < 0 || static_cast<std::size_t>(source_axis) >= source_shape.size() ||
            seen[static_cast<std::size_t>(source_axis)]) {
            return false;
        }
        seen[static_cast<std::size_t>(source_axis)] = true;
    }

    int64_t source_count = 1;
    int64_t destination_count = 1;
    if (!checked_product(source_shape, &source_count) ||
        !checked_product(destination_shape, &destination_count)) {
        return false;
    }

    std::size_t destination_bytes = 0;
    if (!checked_bytes(destination_count, item_size, &destination_bytes)) {
        return false;
    }
    if (destination_bytes == 0) {
        destination->allocate(0);
        return true;
    }
    if (!destination->allocate(destination_bytes) || source == nullptr) {
        return false;
    }
    if (source_count == 0) {
        return false;
    }

    for (std::size_t destination_axis = 0; destination_axis < destination_shape.size();
         ++destination_axis) {
        const std::size_t source_axis =
            static_cast<std::size_t>(destination_to_source[destination_axis]);
        const int64_t source_extent = source_shape[source_axis];
        const int64_t destination_extent = destination_shape[destination_axis];
        if (source_extent != destination_extent && source_extent != 1) {
            return false;
        }
    }

    std::vector<int64_t> strides(source_shape.size(), 1);
    for (std::size_t axis = source_shape.size(); axis > 1; --axis) {
        strides[axis - 2] = strides[axis - 1] * source_shape[axis - 1];
    }

    const std::size_t rank = destination_shape.size();
    std::vector<CopyAxis> raw(rank);
    int64_t dest_step = 1;
    for (std::size_t reverse = rank; reverse > 0; --reverse) {
        const std::size_t axis = reverse - 1;
        const std::size_t source_axis =
            static_cast<std::size_t>(destination_to_source[axis]);
        raw[axis].extent = destination_shape[axis];
        raw[axis].source_step = source_shape[source_axis] == 1 ? 0 : strides[source_axis];
        raw[axis].dest_step = dest_step;
        dest_step *= destination_shape[axis];
    }

    std::vector<CopyAxis> axes;
    axes.reserve(rank);
    for (const CopyAxis& axis : raw) {
        if (axis.extent == 1) {
            continue;
        }
        if (!axes.empty() && axes.back().source_step == axis.source_step * axis.extent) {
            axes.back().extent *= axis.extent;
            axes.back().source_step = axis.source_step;
            axes.back().dest_step = axis.dest_step;
            continue;
        }
        axes.push_back(axis);
    }
    if (axes.empty()) {
        // 所有目标维都是 1：仍需拷贝唯一的那个元素，否则目标缓冲保持未初始化。
        if (destination_count != 1 || source_count != 1) {
            return false;
        }
        std::memcpy(destination->data(), source,
                    static_cast<std::size_t>(item_size));
        return true;
    }
    if (axes.size() > 1 && axes.back().source_step != 1) {
        std::size_t best = axes.size() - 1;
        for (std::size_t axis = 0; axis + 1 < axes.size(); ++axis) {
            if (axes[axis].source_step != 1) {
                continue;
            }
            if (best + 1 == axes.size() || axes[axis].extent > axes[best].extent) {
                best = axis;
            }
        }
        if (best + 1 != axes.size()) {
            std::swap(axes[best], axes[axes.size() - 2]);
        }
    }

    const std::size_t outer = axes.size() - 1;
    int64_t outer_count = 1;
    for (std::size_t axis = 0; axis < outer; ++axis) {
        outer_count *= axes[axis].extent;
    }

    uint8_t* output = destination->data();
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
#else
    const int max_threads = 1;
#endif
    int threads = 1;
    if (max_threads > 1 && destination_count >= 32768) {
        threads = static_cast<int>(
            std::min<int64_t>(max_threads, std::max<int64_t>(1, destination_count / 65536)));
    }
    const int64_t units = outer == 0 ? 1 : outer_count;
    const int64_t chunk = (units + threads - 1) / threads;

    const auto run_range = [&](int64_t begin, int64_t end) {
        if (item_size == 16) {
            copy_axes_fixed<Word128>(output, source, axes, begin, end);
        } else if (item_size == 8) {
            copy_axes_fixed<uint64_t>(output, source, axes, begin, end);
        } else if (item_size == 4) {
            copy_axes_fixed<uint32_t>(output, source, axes, begin, end);
        } else {
            copy_axes_generic(output, source, axes, item_size, begin, end);
        }
    };

    if (threads > 1 && outer > 0 && units >= 2) {
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int thread = 0; thread < threads; ++thread) {
            const int64_t begin = static_cast<int64_t>(thread) * chunk;
            const int64_t end = std::min(outer_count, begin + chunk);
            if (begin < end) {
                run_range(begin, end);
            }
        }
    } else if (threads > 1 && outer == 0) {
        const int64_t count = axes[0].extent;
        const int64_t step = (count + threads - 1) / threads;
        const int64_t source_step = axes[0].source_step * static_cast<int64_t>(item_size);
        const int64_t element = static_cast<int64_t>(item_size);
        const uint8_t* value = source;
#pragma omp parallel for schedule(static) num_threads(threads)
        for (int thread = 0; thread < threads; ++thread) {
            const int64_t begin = static_cast<int64_t>(thread) * step;
            const int64_t end = std::min(count, begin + step);
            if (begin >= end) {
                continue;
            }
            uint8_t* target = output + begin * element;
            if (source_step == 0) {
                for (int64_t lane = begin; lane < end; ++lane) {
                    std::memcpy(output + lane * element, value, item_size);
                }
            } else {
                std::memcpy(target, value + begin * source_step,
                            static_cast<std::size_t>((end - begin) * element));
            }
        }
    } else {
        run_range(0, units);
    }
    return true;
}

/* pack 语义别名：把源张量按 `packed_axes`（目的轴 -> 源轴）重排成
 * `packed_shape` 连续缓冲；直接转调 `transpose_copy`。 */
bool pack_tensor(const uint8_t* source, const std::vector<int64_t>& source_shape,
                 const std::vector<int64_t>& packed_shape,
                 const std::vector<int32_t>& packed_axes, std::size_t item_size,
                 Buffer* packed) {
    return transpose_copy(source, source_shape, packed_shape, packed_axes, item_size, packed);
}

/* 一元归约实际计算：对输出坐标 `output_index` 逐项初始化源基址，再遍历全部
 * 归约坐标累加到目的（调用前已清零）。`Scalar` 为 double/float，`Complex`
 * 为 true 时源/目的按 [re, im] 两个通道分别累加，实虚部无交叉项（纯求和）。
 * 采用坐标取模解码（输出/归约各做一次里程计）而非增量步长，实现简单但
 * 每元素有除法；结果与顺序无关（加法），精度与存储类型一致（不额外升档）。 */
template <typename Scalar, bool Complex>
void reduce_values(const uint8_t* source, uint8_t* destination,
                   const std::vector<int64_t>& source_shape,
                   const std::vector<int32_t>& output_to_source,
                   const std::vector<int64_t>& output_shape,
                   const std::vector<int32_t>& reduction_axes,
                   const std::vector<int64_t>& reduction_shape, int64_t output_count) {
    std::vector<int64_t> source_strides(source_shape.size(), 1);
    for (std::size_t axis = source_shape.size(); axis > 1; --axis) {
        source_strides[axis - 2] = source_strides[axis - 1] * source_shape[axis - 1];
    }
    int64_t reduction_count = 1;
    checked_product(reduction_shape, &reduction_count);

    for (int64_t output_index = 0; output_index < output_count; ++output_index) {
        std::vector<int64_t> source_coordinates(source_shape.size(), 0);
        int64_t remainder = output_index;
        for (std::size_t reverse = output_shape.size(); reverse > 0; --reverse) {
            const std::size_t output_axis = reverse - 1;
            const int64_t coordinate = remainder % output_shape[output_axis];
            remainder /= output_shape[output_axis];
            const int32_t source_axis = output_to_source[output_axis];
            source_coordinates[static_cast<std::size_t>(source_axis)] =
                source_shape[static_cast<std::size_t>(source_axis)] == 1 ? 0 : coordinate;
        }
        int64_t base_source_index = 0;
        for (std::size_t axis = 0; axis < source_shape.size(); ++axis) {
            base_source_index += source_coordinates[axis] * source_strides[axis];
        }

        for (int64_t reduction_index = 0; reduction_index < reduction_count; ++reduction_index) {
            int64_t reduction_remainder = reduction_index;
            int64_t source_index = base_source_index;
            for (std::size_t reverse = reduction_shape.size(); reverse > 0; --reverse) {
                const std::size_t reduction_axis = reverse - 1;
                const int64_t coordinate = reduction_remainder % reduction_shape[reduction_axis];
                reduction_remainder /= reduction_shape[reduction_axis];
                source_index += coordinate *
                                source_strides[static_cast<std::size_t>(reduction_axes[reduction_axis])];
            }

            const Scalar* source_values = reinterpret_cast<const Scalar*>(
                source + source_index * static_cast<int64_t>(sizeof(Scalar)) * (Complex ? 2 : 1));
            Scalar* destination_values = reinterpret_cast<Scalar*>(
                destination + output_index * static_cast<int64_t>(sizeof(Scalar)) * (Complex ? 2 : 1));
            if constexpr (Complex) {
                destination_values[0] += source_values[0];
                destination_values[1] += source_values[1];
            } else {
                destination_values[0] += source_values[0];
            }
        }
    }
}

/* 一元步骤执行（转置或归约）：
 *   1. `analyze_unary` 推导输出->输入轴映射与是否归约；同时校验输入实际形状；
 *   2. 为输出分配池缓冲（零元素时直接返回带标签的空槽）；
 *   3. 建立 `output_to_source`（输出轴 -> 输入轴）并校验源 extent 为等长或 1；
 *   4. 收集输出中不存在的输入轴作为归约轴；清零目的缓冲后按 dtype 分派
 *      `reduce_values<Real, Complex>` 的实数/复数实例；
 *   5. 结果写入 `SlotData`（owns_storage=true、labels/shape/has_labels）。
 * 该路径覆盖纯转置（归约轴为空，reduce_values 只拷贝每个输出元素一次）与
 * 归约；不做 OpenMP 并行。 */
bool execute_unary(const SlotData& slot, const TensorMeta& input, const TensorMeta& output,
                   const std::vector<int64_t>& sizes, int32_t dtype_id, SlotData* result) {
    UnaryPlan plan;
    if (!pyqcd_einsum::analyze_unary(input, output, sizes, &plan) ||
        !validate_actual_shape(input, sizes)) {
        return false;
    }

    int64_t source_count = 1;
    int64_t output_count = 1;
    if (!checked_product(input.shape, &source_count) ||
        !checked_product(output.shape, &output_count)) {
        return false;
    }

    Buffer destination;
    if (!allocate_buffer(&destination, output_count, dtype_id)) {
        return false;
    }
    if (output_count == 0) {
        result->owns_storage = true;
        result->storage = std::move(destination);
        result->labels = output.labels;
        result->shape = output.shape;
        result->has_labels = true;
        return true;
    }
    if (source_count != 0 && slot.data() == nullptr) {
        return false;
    }

    std::vector<int32_t> output_to_source(output.labels.size(), -1);
    for (std::size_t output_axis = 0; output_axis < output.labels.size(); ++output_axis) {
        const int64_t source_axis = label_position(input.labels, output.labels[output_axis]);
        if (source_axis < 0) {
            return false;
        }
        output_to_source[output_axis] = static_cast<int32_t>(source_axis);
        const int64_t source_extent = input.shape[static_cast<std::size_t>(source_axis)];
        const int64_t output_extent = output.shape[output_axis];
        if (source_extent != output_extent && source_extent != 1) {
            return false;
        }
    }

    std::vector<int32_t> reduction_axes;
    std::vector<int64_t> reduction_shape;
    for (std::size_t source_axis = 0; source_axis < input.labels.size(); ++source_axis) {
        if (!contains_label(output.labels, input.labels[source_axis])) {
            reduction_axes.push_back(static_cast<int32_t>(source_axis));
            reduction_shape.push_back(input.shape[source_axis]);
        }
    }
    int64_t reduction_count = 1;
    if (!checked_product(reduction_shape, &reduction_count)) {
        return false;
    }
    std::memset(destination.data(), 0,
                static_cast<std::size_t>(output_count) * element_size(dtype_id));
    if (reduction_count != 0) {
        switch (dtype_id) {
            case QCD_DTYPE_COMPLEX128:
                reduce_values<double, true>(slot.data(), destination.data(), input.shape,
                                            output_to_source, output.shape, reduction_axes,
                                            reduction_shape, output_count);
                break;
            case QCD_DTYPE_COMPLEX64:
                reduce_values<float, true>(slot.data(), destination.data(), input.shape,
                                           output_to_source, output.shape, reduction_axes,
                                           reduction_shape, output_count);
                break;
            case QCD_DTYPE_FLOAT64:
                reduce_values<double, false>(slot.data(), destination.data(), input.shape,
                                             output_to_source, output.shape, reduction_axes,
                                             reduction_shape, output_count);
                break;
            case QCD_DTYPE_FLOAT32:
                reduce_values<float, false>(slot.data(), destination.data(), input.shape,
                                            output_to_source, output.shape, reduction_axes,
                                            reduction_shape, output_count);
                break;
            default:
                return false;
        }
    }

    result->owns_storage = true;
    result->storage = std::move(destination);
    result->labels = output.labels;
    result->shape = output.shape;
    result->has_labels = true;
    return true;
}

/* 规范 batched GEMM：逐 batch 调用动态加载的 CBLAS：
 *   A 为 row-major [B,M,K]（NoTrans），B 为 [B,N,K]（Trans），C=[B,M,N]（NoTrans）；
 *   复数 alpha=(1,0)、beta=(0,0)，CBLAS 参数用 4 个 double/float 数组表示；
 *   指针按 batch 偏移 `m_k` / `n_k` / `m_n`（元素数），复数实际按 2× 实部宽度
 *   偏移（`2*batch*m_k` 等）。若已绑定 ILP64 符号则走 `*gemm64`，否则走
 *   32 位 `*gemm`；`plan.m/n/k` 必须 <= INT_MAX 且 api.complete() 为真。
 *   返回 false 表示符号缺失/尺寸越界/未知 dtype（调用方映射为 INVALID）。
 *   注意本函数不校验 `plan.batches` 与数组实际长度（由 execute_pair 负责）。 */
bool batched_gemm(int32_t dtype_id, const PairPlan& plan, const uint8_t* left,
                  const uint8_t* right, Buffer* output) {
    const CblasApi& api = cblas_api();
    if (!api.complete() || plan.m > std::numeric_limits<int>::max() ||
        plan.n > std::numeric_limits<int>::max() || plan.k > std::numeric_limits<int>::max()) {
        return false;
    }

    int64_t m_k = 1;
    int64_t n_k = 1;
    int64_t m_n = 1;
    if (!checked_mul(plan.m, plan.k, &m_k) || !checked_mul(plan.n, plan.k, &n_k) ||
        !checked_mul(plan.m, plan.n, &m_n)) {
        return false;
    }

    const int m = static_cast<int>(plan.m);
    const int n = static_cast<int>(plan.n);
    const int k = static_cast<int>(plan.k);
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128: {
            const double alpha[2] = {1.0, 0.0};
            const double beta[2] = {0.0, 0.0};
            const double* a = reinterpret_cast<const double*>(left);
            const double* b = reinterpret_cast<const double*>(right);
            double* c = reinterpret_cast<double*>(output->data());
            for (int64_t batch = 0; batch < plan.batches; ++batch) {
                if (api.ilp64) {
                    api.zgemm64(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                                a + 2 * batch * m_k, k, b + 2 * batch * n_k, k, beta,
                                c + 2 * batch * m_n, n);
                } else {
                    api.zgemm(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                              a + 2 * batch * m_k, k, b + 2 * batch * n_k, k, beta,
                              c + 2 * batch * m_n, n);
                }
            }
            return true;
        }
        case QCD_DTYPE_COMPLEX64: {
            const float alpha[2] = {1.0F, 0.0F};
            const float beta[2] = {0.0F, 0.0F};
            const float* a = reinterpret_cast<const float*>(left);
            const float* b = reinterpret_cast<const float*>(right);
            float* c = reinterpret_cast<float*>(output->data());
            for (int64_t batch = 0; batch < plan.batches; ++batch) {
                if (api.ilp64) {
                    api.cgemm64(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                                a + 2 * batch * m_k, k, b + 2 * batch * n_k, k, beta,
                                c + 2 * batch * m_n, n);
                } else {
                    api.cgemm(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                              a + 2 * batch * m_k, k, b + 2 * batch * n_k, k, beta,
                              c + 2 * batch * m_n, n);
                }
            }
            return true;
        }
        case QCD_DTYPE_FLOAT64: {
            const double alpha = 1.0;
            const double beta = 0.0;
            const double* a = reinterpret_cast<const double*>(left);
            const double* b = reinterpret_cast<const double*>(right);
            double* c = reinterpret_cast<double*>(output->data());
            for (int64_t batch = 0; batch < plan.batches; ++batch) {
                if (api.ilp64) {
                    api.dgemm64(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                                a + batch * m_k, k, b + batch * n_k, k, beta,
                                c + batch * m_n, n);
                } else {
                    api.dgemm(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                              a + batch * m_k, k, b + batch * n_k, k, beta,
                              c + batch * m_n, n);
                }
            }
            return true;
        }
        case QCD_DTYPE_FLOAT32: {
            const float alpha = 1.0F;
            const float beta = 0.0F;
            const float* a = reinterpret_cast<const float*>(left);
            const float* b = reinterpret_cast<const float*>(right);
            float* c = reinterpret_cast<float*>(output->data());
            for (int64_t batch = 0; batch < plan.batches; ++batch) {
                if (api.ilp64) {
                    api.sgemm64(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                                a + batch * m_k, k, b + batch * n_k, k, beta,
                                c + batch * m_n, n);
                } else {
                    api.sgemm(kCblasRowMajor, kCblasNoTrans, kCblasTrans, m, n, k, alpha,
                              a + batch * m_k, k, b + batch * n_k, k, beta,
                              c + batch * m_n, n);
                }
            }
            return true;
        }
        default:
            return false;
    }
}

/* M=N=1 的 batch-dot 快路径（对应大批量内积/单个收缩轴）：
 *   - 只接受 canonical 已 packed 的形状（left_perm/right_perm 给出 batch 与
 *     sum 轴的源步长）；对每个 batch 遍历 `plan.k` 个归约元素，手工计算
 *     复数乘法（实部 ac-bd、虚部 ad+bc）或实数乘积，累加到 real/imag；
 *   - 输出连续写为 `[batch][channels]`；不分配 pack、不调用 1×1 GEMM；
 *   - 不并行、不升精度累加（T=float 时按 float 累加，与旧实现一致）。
 * 调用方需保证 k>0 与目录/形状合法（k==0 由 execute_pair 直接清零）。 */
template <typename Real, bool Complex>
void batched_dot_values(const Real* left, const std::vector<int64_t>& left_shape,
                        const std::vector<int32_t>& left_perm,
                        const Real* right, const std::vector<int64_t>& right_shape,
                        const std::vector<int32_t>& right_perm, const PairPlan& plan,
                        Real* output) {
    const int64_t channels = Complex ? 2 : 1;
    const std::size_t batch_rank = plan.batch_labels.size();
    const std::size_t sum_rank = plan.sum_labels.size();
    const std::size_t left_free_rank = left_perm.size() - batch_rank - sum_rank;
    const std::size_t right_free_rank = right_perm.size() - batch_rank - sum_rank;
    const std::size_t left_sum_start = batch_rank + left_free_rank;
    const std::size_t right_sum_start = batch_rank + right_free_rank;
    const auto strides = [](const std::vector<int64_t>& shape) {
        std::vector<int64_t> result(shape.size(), 1);
        for (std::size_t index = shape.size(); index > 1; --index) {
            result[index - 2] = result[index - 1] * shape[index - 1];
        }
        return result;
    };
    const std::vector<int64_t> left_strides = strides(left_shape);
    const std::vector<int64_t> right_strides = strides(right_shape);
    std::vector<int64_t> sum_coordinates(sum_rank, 0);

    for (int64_t batch = 0; batch < plan.batches; ++batch) {
        int64_t batch_remainder = batch;
        int64_t left_base = 0;
        int64_t right_base = 0;
        for (std::size_t reverse = batch_rank; reverse > 0; --reverse) {
            const std::size_t axis = reverse - 1;
            const int64_t extent = plan.left_packed_shape[axis];
            const int64_t coordinate = batch_remainder % extent;
            batch_remainder /= extent;
            left_base += coordinate * left_strides[
                static_cast<std::size_t>(left_perm[axis])];
            right_base += coordinate * right_strides[
                static_cast<std::size_t>(right_perm[axis])];
        }
        std::fill(sum_coordinates.begin(), sum_coordinates.end(), 0);
        int64_t left_sum_index = 0;
        int64_t right_sum_index = 0;
        Real real = Real(0);
        Real imag = Real(0);
        for (int64_t index = 0; index < plan.k; ++index) {
            const int64_t left_offset = (left_base + left_sum_index) * channels;
            const int64_t right_offset = (right_base + right_sum_index) * channels;
            if constexpr (Complex) {
                const Real lr = left[left_offset];
                const Real li = left[left_offset + 1];
                const Real rr = right[right_offset];
                const Real ri = right[right_offset + 1];
                real += lr * rr - li * ri;
                imag += lr * ri + li * rr;
            } else {
                real += left[left_offset] * right[right_offset];
            }
            if (index + 1 == plan.k) {
                break;
            }
            for (std::size_t reverse = sum_rank; reverse > 0; --reverse) {
                const std::size_t axis = reverse - 1;
                const int64_t extent = plan.left_packed_shape[left_sum_start + axis];
                if (++sum_coordinates[axis] < extent) {
                    left_sum_index += left_strides[
                        static_cast<std::size_t>(left_perm[left_sum_start + axis])];
                    right_sum_index += right_strides[
                        static_cast<std::size_t>(right_perm[right_sum_start + axis])];
                    break;
                }
                sum_coordinates[axis] = 0;
                left_sum_index -= left_strides[
                    static_cast<std::size_t>(left_perm[left_sum_start + axis])] * (extent - 1);
                right_sum_index -= right_strides[
                    static_cast<std::size_t>(right_perm[right_sum_start + axis])] * (extent - 1);
            }
        }
        output[batch * channels] = real;
        if constexpr (Complex) {
            output[batch * channels + 1] = imag;
        }
    }
}

/* 二元步骤执行（本 TU 数值核心）：
 *   1. 校验两侧实际形状；分别以 (left,right) 与 (right,left) 调用
 *      `analyze_pair`，在都可行时选 `pack_score`（需 pack 的侧数）更小者——
 *      交换只改变谁做 left/right，收缩语义等价；只在 direct 不可行时才用
 *      swapped；
 *   2. 计算 packed/output 元素数（要求 canonical 总数 == 输出总数）；
 *   3. 分配 canonical 输出缓冲；`k==0` 时直接清零；`m==n==1` 且 k!=0 时走
 *      `batched_dot_values`，跳过两侧 pack；
 *   4. 否则按 `left_is_packed`/`right_is_packed` 分配并 pack 输入，调用
 *      `batched_gemm`；trace 开启时打印 pack/GEMM 维度与耗时；
 *   5. 若 `output_is_packed`，再用 `transpose_copy` 把 canonical [B,M,N] 重排
 *      到实际输出轴序，否则直接接管 canonical Buffer；写回 `SlotData` 元数据。
 * 失败返回 false，不保证 result 已写。 */
bool execute_pair(const SlotData& left_slot, const SlotData& right_slot, const TensorMeta& left,
                  const TensorMeta& right, const TensorMeta& output,
                  const std::vector<int64_t>& sizes, int32_t dtype_id, SlotData* result) {
    PairPlan plan;
    const auto total_start = std::chrono::steady_clock::now();
    if (!validate_actual_shape(left, sizes) || !validate_actual_shape(right, sizes)) {
        return false;
    }

    const auto pack_score = [](const PairPlan& candidate) {
        return static_cast<int>(candidate.left_is_packed) +
               static_cast<int>(candidate.right_is_packed) +
               static_cast<int>(candidate.output_is_packed);
    };
    PairPlan direct_plan;
    const bool direct_ok = pyqcd_einsum::analyze_pair(left, right, output, sizes, &direct_plan);
    PairPlan swapped_plan;
    const bool swapped_ok = pyqcd_einsum::analyze_pair(right, left, output, sizes, &swapped_plan);
    bool swapped = false;
    if (direct_ok && swapped_ok) {
        swapped = pack_score(swapped_plan) < pack_score(direct_plan);
    } else if (!direct_ok && swapped_ok) {
        swapped = true;
    } else if (!direct_ok) {
        return false;
    }
    plan = swapped ? std::move(swapped_plan) : std::move(direct_plan);
    const SlotData& selected_left_slot = swapped ? right_slot : left_slot;
    const SlotData& selected_right_slot = swapped ? left_slot : right_slot;
    const TensorMeta& selected_left = swapped ? right : left;
    const TensorMeta& selected_right = swapped ? left : right;

    int64_t left_count = 1;
    int64_t right_count = 1;
    int64_t canonical_count = 1;
    int64_t output_count = 1;
    if (!checked_product(plan.left_packed_shape, &left_count) ||
        !checked_product(plan.right_packed_shape, &right_count) ||
        !checked_product(plan.output_packed_shape, &canonical_count) ||
        !checked_product(output.shape, &output_count) || canonical_count != output_count) {
        return false;
    }

    Buffer packed_left;
    Buffer packed_right;
    Buffer canonical;
    if (!allocate_buffer(&canonical, canonical_count, dtype_id)) {
        return false;
    }
    if (canonical_count != 0 && plan.k == 0) {
        std::memset(canonical.data(), 0,
                    static_cast<std::size_t>(canonical_count) * element_size(dtype_id));
    }
    const uint8_t* left_data = selected_left_slot.data();
    const uint8_t* right_data = selected_right_slot.data();
    if (plan.m == 1 && plan.n == 1) {
        if (canonical_count != 0 && plan.k != 0) {
            if (left_data == nullptr || right_data == nullptr) {
                return false;
            }
            switch (dtype_id) {
                case QCD_DTYPE_COMPLEX128:
                    batched_dot_values<double, true>(
                        reinterpret_cast<const double*>(left_data), selected_left.shape,
                        plan.left_perm, reinterpret_cast<const double*>(right_data),
                        selected_right.shape, plan.right_perm, plan,
                        reinterpret_cast<double*>(canonical.data()));
                    break;
                case QCD_DTYPE_COMPLEX64:
                    batched_dot_values<float, true>(
                        reinterpret_cast<const float*>(left_data), selected_left.shape,
                        plan.left_perm, reinterpret_cast<const float*>(right_data),
                        selected_right.shape, plan.right_perm, plan,
                        reinterpret_cast<float*>(canonical.data()));
                    break;
                case QCD_DTYPE_FLOAT64:
                    batched_dot_values<double, false>(
                        reinterpret_cast<const double*>(left_data), selected_left.shape,
                        plan.left_perm, reinterpret_cast<const double*>(right_data),
                        selected_right.shape, plan.right_perm, plan,
                        reinterpret_cast<double*>(canonical.data()));
                    break;
                case QCD_DTYPE_FLOAT32:
                    batched_dot_values<float, false>(
                        reinterpret_cast<const float*>(left_data), selected_left.shape,
                        plan.left_perm, reinterpret_cast<const float*>(right_data),
                        selected_right.shape, plan.right_perm, plan,
                        reinterpret_cast<float*>(canonical.data()));
                    break;
                default:
                    return false;
            }
        }
    } else {
        if (plan.left_is_packed) {
            if (!allocate_buffer(&packed_left, left_count, dtype_id) ||
                !pack_tensor(selected_left_slot.data(), selected_left.shape,
                             plan.left_packed_shape, plan.left_perm,
                             element_size(dtype_id), &packed_left)) {
                return false;
            }
            left_data = packed_left.data();
        }
        if (plan.right_is_packed) {
            if (!allocate_buffer(&packed_right, right_count, dtype_id) ||
                !pack_tensor(selected_right_slot.data(), selected_right.shape,
                             plan.right_packed_shape, plan.right_perm,
                             element_size(dtype_id), &packed_right)) {
                return false;
            }
            right_data = packed_right.data();
        }
        const auto pack_done = std::chrono::steady_clock::now();
        if (canonical_count != 0 && plan.k != 0) {
            if (left_data == nullptr || right_data == nullptr || canonical.data() == nullptr ||
                !batched_gemm(dtype_id, plan, left_data, right_data, &canonical)) {
                return false;
            }
        }
        const auto gemm_done = std::chrono::steady_clock::now();
        if (trace_enabled()) {
            std::fprintf(
                stderr,
                "PYQCD_EINSUM_KUPL_GEMM batch=%lld m=%lld n=%lld k=%lld "
                "pack_left=%d pack_right=%d pack_out=%d pack_ms=%.3f gemm_ms=%.3f\n",
                static_cast<long long>(plan.batches), static_cast<long long>(plan.m),
                static_cast<long long>(plan.n), static_cast<long long>(plan.k),
                plan.left_is_packed ? 1 : 0, plan.right_is_packed ? 1 : 0,
                plan.output_is_packed ? 1 : 0,
                std::chrono::duration<double, std::milli>(pack_done - total_start).count(),
                std::chrono::duration<double, std::milli>(gemm_done - pack_done).count());
        }
    }

    result->owns_storage = true;
    if (plan.output_is_packed) {
        Buffer destination;
        if (!transpose_copy(canonical.data(), plan.output_packed_shape, output.shape,
                            plan.output_perm, element_size(dtype_id), &destination)) {
            return false;
        }
        result->storage = std::move(destination);
    } else {
        result->storage = std::move(canonical);
    }
    result->labels = output.labels;
    result->shape = output.shape;
    result->has_labels = true;
    if (trace_enabled()) {
        std::fprintf(
            stderr,
            "PYQCD_EINSUM_KUPL_PAIR batch=%lld m=%lld n=%lld k=%lld "
            "pack_left=%d pack_right=%d pack_out=%d pack_ms=%.3f gemm_ms=%.3f total_ms=%.3f\n",
            static_cast<long long>(plan.batches), static_cast<long long>(plan.m),
            static_cast<long long>(plan.n), static_cast<long long>(plan.k),
            plan.left_is_packed ? 1 : 0, plan.right_is_packed ? 1 : 0,
            plan.output_is_packed ? 1 : 0,
            0.0, 0.0,
            elapsed_ms(total_start));
        std::fprintf(stderr, "  left_shape=");
        for (int64_t value : selected_left.shape) {
            std::fprintf(stderr, "%lld,", static_cast<long long>(value));
        }
        std::fprintf(stderr, " left_perm=");
        for (int32_t value : plan.left_perm) {
            std::fprintf(stderr, "%d,", value);
        }
        std::fprintf(stderr, " right_shape=");
        for (int64_t value : selected_right.shape) {
            std::fprintf(stderr, "%lld,", static_cast<long long>(value));
        }
        std::fprintf(stderr, " right_perm=");
        for (int32_t value : plan.right_perm) {
            std::fprintf(stderr, "%d,", value);
        }
        std::fprintf(stderr, " output_shape=");
        for (int64_t value : output.shape) {
            std::fprintf(stderr, "%lld,", static_cast<long long>(value));
        }
        std::fprintf(stderr, " output_perm=");
        for (int32_t value : plan.output_perm) {
            std::fprintf(stderr, "%d,", value);
        }
        std::fprintf(stderr, "\n");
    }
    return true;
}

/* 校验一个步骤的 `positions`：数量可为 1（一元）或 2（二元，由调用方按
 * positions.size() 分支）；位置必须在 `[0, active_count)` 且互不重复；
 * 输出 `*descending` 为降序排列的副本，供调用方按“先删大下标再删小下标”
 * 更新活表（与计划生成端/`runtime.cpp` 语义一致）。 */
bool valid_positions(const ExecutionStep& step, std::size_t active_count,
                     std::vector<int32_t>* descending) {
    *descending = step.positions;
    std::sort(descending->begin(), descending->end());
    if (std::adjacent_find(descending->begin(), descending->end()) != descending->end()) {
        return false;
    }
    for (int32_t position : *descending) {
        if (position < 0 || static_cast<std::size_t>(position) >= active_count) {
            return false;
        }
    }
    std::reverse(descending->begin(), descending->end());
    return true;
}

/* ------------------------------------------------------------------------- */
/* Gamma-sandwich fast path: ``ab,...bce,cd->...dae``                        */
/*                                                                           */
/* Two different contraction orders reach this shape in practice:            */
/*   * ``cd,...bce->...dbe`` first (the right matrix removes ``c``; this is    */
/*     what the ``dp`` planner used by the benchmark emits),                   */
/*   * ``ab,...bce->...cea`` first (the left matrix removes ``b``; the         */
/*     ``greedy`` planner emits this).                                        */
/* Both are algebraically the same two 4x4 matrix sandwiches, so the fused     */
/* kernel ignores the intermediate completely: it reads the propagation        */
/* tensor in its own layout ``[prefix][b][c][e]`` and writes the final         */
/* ``[prefix][d][a][e]`` output.  Matching therefore inspects operand roles    */
/* and the final output ordering only, mirroring the CUDA matcher.             */
/* ------------------------------------------------------------------------- */

struct SandwichGeometry {
    int32_t tensor_position = -1;
    /* gamma that contracts ``b`` and contributes ``a``. */
    int32_t left_matrix_position = -1;
    /* gamma that contracts ``c`` and contributes ``d``. */
    int32_t right_matrix_position = -1;
    std::vector<int64_t> tensor_shape;
    std::vector<int64_t> left_matrix_shape;
    std::vector<int64_t> right_matrix_shape;
    int64_t prefix = 1;
    int64_t left = 0;              /* |a| */
    int64_t contracted_left = 0;   /* |b| */
    int64_t contracted_right = 0;  /* |c| */
    int64_t right = 0;             /* |d| */
    int64_t lane = 0;              /* |e| */
};

bool same_label_set(const std::vector<int32_t>& left, const std::vector<int32_t>& right) {
    if (left.size() != right.size()) {
        return false;
    }
    for (int32_t label : left) {
        if (std::find(right.begin(), right.end(), label) == right.end()) {
            return false;
        }
    }
    return true;
}

bool sandwich_extent(const std::vector<int64_t>& sizes, int32_t label, int64_t* extent) {
    if (label < 0 || static_cast<std::size_t>(label) >= sizes.size()) {
        return false;
    }
    const int64_t value = sizes[static_cast<std::size_t>(label)];
    if (value <= 0) {
        return false;
    }
    *extent = value;
    return true;
}

/* 识别恰好 3 输入、2 步的 4×4 gamma sandwich 拓扑。无论先缩左 gamma（消去
 * b，先产 ...c e a）还是先缩右 gamma（消去 c，先产 ...b e d），只要最终输出
 * 严格为 `[prefix..., d, a, e]` 且两侧 gamma 分别为 (a,b)/(c,d) 两个 4×4
 * 标量张量，就把几何填入 `SandwichGeometry` 并返回 true。匹配不要求中间体
 * 实际被物化；任何广播、额外轴、轴序不符或非 4×4 都返回 false（回落通用）。 */
bool match_sandwich(const ExecutionPlan& execution, SandwichGeometry* geometry) {
    if (execution.num_inputs != 3 || execution.steps.size() != 2) {
        return false;
    }
    const ExecutionStep& first = execution.steps[0];
    const ExecutionStep& second = execution.steps[1];
    if (first.positions.size() != 2 || first.inputs.size() != 2 ||
        second.positions.size() != 2 || second.inputs.size() != 2) {
        return false;
    }

    for (int tensor_operand = 0; tensor_operand < 2; ++tensor_operand) {
        const int matrix_operand = 1 - tensor_operand;
        const TensorMeta& tensor = first.inputs[static_cast<std::size_t>(tensor_operand)];
        const TensorMeta& first_matrix = first.inputs[static_cast<std::size_t>(matrix_operand)];
        if (tensor.labels.size() < 3 || first_matrix.labels.size() != 2) {
            continue;
        }
        const std::size_t prefix_rank = tensor.labels.size() - 3;
        const int32_t b = tensor.labels[prefix_rank];
        const int32_t c = tensor.labels[prefix_rank + 1];
        const int32_t e = tensor.labels[prefix_rank + 2];

        int32_t a = -1;
        int32_t d = -1;
        bool left_matrix_first = false;
        if (first_matrix.labels[1] == b) {
            a = first_matrix.labels[0];
            left_matrix_first = true;
        } else if (first_matrix.labels[0] == c) {
            d = first_matrix.labels[1];
            left_matrix_first = false;
        } else {
            continue;
        }

        /* The second step must consume the intermediate plus the other gamma. */
        int intermediate_operand = -1;
        int remaining_matrix_operand = -1;
        bool unique = true;
        for (int operand = 0; operand < 2; ++operand) {
            const bool is_intermediate =
                second.inputs[static_cast<std::size_t>(operand)].labels == first.output.labels;
            int* slot = is_intermediate ? &intermediate_operand : &remaining_matrix_operand;
            if (*slot >= 0) {
                unique = false;
                break;
            }
            *slot = operand;
        }
        if (!unique || intermediate_operand < 0 || remaining_matrix_operand < 0) {
            continue;
        }
        const TensorMeta& other_matrix = second.inputs[static_cast<std::size_t>(remaining_matrix_operand)];
        if (other_matrix.labels.size() != 2) {
            continue;
        }
        if (left_matrix_first) {
            if (other_matrix.labels[0] != c) {
                continue;
            }
            d = other_matrix.labels[1];
        } else {
            if (other_matrix.labels[1] != b) {
                continue;
            }
            a = other_matrix.labels[0];
        }

        /* The first step has to remove exactly ``b`` (left matrix first) or ``c``
         * and keep everything else; the check rejects matrices that contract a
         * prefix axis. */
        std::vector<int32_t> prefix_labels(tensor.labels.begin(),
                                           tensor.labels.begin() +
                                               static_cast<std::ptrdiff_t>(prefix_rank));
        std::vector<int32_t> expected_first_output = prefix_labels;
        if (left_matrix_first) {
            expected_first_output.push_back(c);
            expected_first_output.push_back(e);
            expected_first_output.push_back(a);
        } else {
            expected_first_output.push_back(d);
            expected_first_output.push_back(b);
            expected_first_output.push_back(e);
        }
        if (!same_label_set(first.output.labels, expected_first_output)) {
            continue;
        }

        /* The final output has to be exactly ``[prefix..., d, a, e]`` because the
         * fused kernel writes that layout directly. */
        std::vector<int32_t> expected_output = prefix_labels;
        expected_output.push_back(d);
        expected_output.push_back(a);
        expected_output.push_back(e);
        if (second.output.labels != expected_output ||
            execution.output_labels != expected_output) {
            continue;
        }
        std::vector<int32_t> roles = expected_output;
        roles.push_back(b);
        roles.push_back(c);
        std::sort(roles.begin(), roles.end());
        if (std::adjacent_find(roles.begin(), roles.end()) != roles.end()) {
            continue;
        }

        /* Live slots after the first step: the survivor keeps the lowest index and
         * the freshly produced intermediate is appended last. */
        if (second.positions[static_cast<std::size_t>(intermediate_operand)] != 1 ||
            second.positions[static_cast<std::size_t>(remaining_matrix_operand)] != 0) {
            continue;
        }
        const int32_t tensor_position = first.positions[static_cast<std::size_t>(tensor_operand)];
        const int32_t first_matrix_position =
            first.positions[static_cast<std::size_t>(matrix_operand)];
        if (tensor_position < 0 || tensor_position >= execution.num_inputs ||
            first_matrix_position < 0 || first_matrix_position >= execution.num_inputs ||
            tensor_position == first_matrix_position) {
            continue;
        }
        int32_t remaining_matrix_input = -1;
        bool remaining_unique = true;
        for (int32_t input = 0; input < execution.num_inputs; ++input) {
            if (input != tensor_position && input != first_matrix_position) {
                if (remaining_matrix_input >= 0) {
                    remaining_unique = false;
                    break;
                }
                remaining_matrix_input = input;
            }
        }
        if (!remaining_unique || remaining_matrix_input < 0) {
            continue;
        }

        SandwichGeometry candidate;
        candidate.tensor_position = tensor_position;
        candidate.left_matrix_position =
            left_matrix_first ? first_matrix_position : remaining_matrix_input;
        candidate.right_matrix_position =
            left_matrix_first ? remaining_matrix_input : first_matrix_position;
        candidate.tensor_shape = tensor.shape;
        candidate.left_matrix_shape = first_matrix.shape;
        candidate.right_matrix_shape = other_matrix.shape;
        if (!left_matrix_first) {
            std::swap(candidate.left_matrix_shape, candidate.right_matrix_shape);
        }
        if (!sandwich_extent(execution.sizes, a, &candidate.left) ||
            !sandwich_extent(execution.sizes, b, &candidate.contracted_left) ||
            !sandwich_extent(execution.sizes, c, &candidate.contracted_right) ||
            !sandwich_extent(execution.sizes, d, &candidate.right) ||
            !sandwich_extent(execution.sizes, e, &candidate.lane)) {
            continue;
        }
        bool ok = true;
        candidate.prefix = pyqcd_einsum::checked_product(
            std::vector<int64_t>(tensor.shape.begin(),
                                 tensor.shape.begin() + static_cast<std::ptrdiff_t>(prefix_rank)),
            &ok);
        if (!ok || candidate.prefix <= 0) {
            continue;
        }
        const std::vector<int64_t>& tensor_shape = candidate.tensor_shape;
        if (tensor_shape.size() != prefix_rank + 3 ||
            tensor_shape[prefix_rank] != candidate.contracted_left ||
            tensor_shape[prefix_rank + 1] != candidate.contracted_right ||
            tensor_shape[prefix_rank + 2] != candidate.lane) {
            continue;
        }
        if (candidate.left_matrix_shape.size() != 2 ||
            candidate.left_matrix_shape[0] != candidate.left ||
            candidate.left_matrix_shape[1] != candidate.contracted_left ||
            candidate.right_matrix_shape.size() != 2 ||
            candidate.right_matrix_shape[0] != candidate.contracted_right ||
            candidate.right_matrix_shape[1] != candidate.right) {
            continue;
        }
        /* Only the 4x4 gamma sandwich has a dedicated kernel. */
        if (candidate.left != 4 || candidate.contracted_left != 4 ||
            candidate.contracted_right != 4 || candidate.right != 4) {
            continue;
        }
        *geometry = std::move(candidate);
        return true;
    }
    return false;
}

constexpr int kSandwichSize = 4;
/* Complex lanes handled by one inner block: 8 complexes = 128 B per row. */
constexpr int kSandwichBlock = 8;
/* Prefix counts below this stay serial to avoid OpenMP start-up cost. */
constexpr int64_t kSandwichParallelPrefix = 16;

/* ``Complex`` means ``Real`` scalars interleaved as (real, imaginary) pairs.
 * 中文：4×4 sandwich 融合内核（数值路径）：
 *   输入 tensor 布局 [prefix][b][c][e]（b,c 各 4），左 gamma [a][b]，
 *   右 gamma [c][d]；输出直接写 [prefix][d][a][e]。
 *   - Stage 1：middle[b][d] = Σ_c tensor[b][c][e] * gamma2[c][d]；
 *   - Stage 2：out[d][a][e] = Σ_b gamma1[a][b] * middle[b][d][e]；
 * 外层按 prefix 维度并行（>=16 才开 OpenMP），内层每次处理 8 条 lane（e 轴）
 * 以复用 gamma 系数；复数按交错实虚对手工乘加，实数走简化路径。两个 gamma
 * 在进入 prefix 循环前已载入寄存器数组。 */
template <typename Real, bool Complex>
void sandwich4_values(const Real* __restrict__ tensor,
                      const Real* __restrict__ left_matrix,
                      const Real* __restrict__ right_matrix,
                      Real* __restrict__ output, const SandwichGeometry& geometry) {
    constexpr int kSize = kSandwichSize;
    constexpr int kBlock = kSandwichBlock;
    constexpr int kChannels = Complex ? 2 : 1;
    constexpr int kMatrixValues = kSize * kSize;
    constexpr int kBlockValues = kMatrixValues * kBlock;

    Real left_real[kMatrixValues];
    Real left_imag[kMatrixValues];
    Real right_real[kMatrixValues];
    Real right_imag[kMatrixValues];
    for (int index = 0; index < kMatrixValues; ++index) {
        left_real[index] = left_matrix[index * kChannels];
        right_real[index] = right_matrix[index * kChannels];
        if constexpr (Complex) {
            left_imag[index] = left_matrix[index * kChannels + 1];
            right_imag[index] = right_matrix[index * kChannels + 1];
        } else {
            left_imag[index] = Real(0);
            right_imag[index] = Real(0);
        }
    }

    const int64_t lane = geometry.lane;
    /* Distance between two adjacent (b, c) rows of one prefix block. */
    const int64_t row_stride = lane * kChannels;
    const int64_t prefix_stride = static_cast<int64_t>(kMatrixValues) * row_stride;
    const int64_t block_count = (lane + kBlock - 1) / kBlock;

#pragma omp parallel for schedule(static) if(geometry.prefix >= kSandwichParallelPrefix)
    for (int64_t prefix = 0; prefix < geometry.prefix; ++prefix) {
        /* ``middle[b * 4 + d]`` holds sum_c M[b][c] * gamma2[c][d] for one lane block. */
        Real middle_real[kBlockValues];
        Real middle_imag[kBlockValues];
        for (int64_t block = 0; block < block_count; ++block) {
            const int64_t lane_start = block * kBlock;
            const int lanes = static_cast<int>(std::min<int64_t>(kBlock, lane - lane_start));
            const Real* tensor_block = tensor + prefix * prefix_stride + lane_start * kChannels;
            Real* output_block = output + prefix * prefix_stride + lane_start * kChannels;

            /* Stage 1: middle[b][d] = sum_c M[b][c] * gamma2[c][d]. */
            for (int first = 0; first < kSize; ++first) {
                Real row_real[kSize][kBlock];
                Real row_imag[kSize][kBlock];
                for (int contracted = 0; contracted < kSize; ++contracted) {
                    const Real* source =
                        tensor_block + (first * kSize + contracted) * row_stride;
                    for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                        row_real[contracted][lane_index] = source[lane_index * kChannels];
                        if constexpr (Complex) {
                            row_imag[contracted][lane_index] =
                                source[lane_index * kChannels + 1];
                        }
                    }
                }
                for (int last = 0; last < kSize; ++last) {
                    Real* target_real = middle_real + (first * kSize + last) * kBlock;
                    Real* target_imag = middle_imag + (first * kSize + last) * kBlock;
                    for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                        target_real[lane_index] = Real(0);
                        target_imag[lane_index] = Real(0);
                    }
                    for (int contracted = 0; contracted < kSize; ++contracted) {
                        const Real scale_real = right_real[contracted * kSize + last];
                        const Real scale_imag = right_imag[contracted * kSize + last];
                        const Real* source_real = row_real[contracted];
                        const Real* source_imag = row_imag[contracted];
                        if constexpr (Complex) {
#pragma omp simd
                            for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                                target_real[lane_index] +=
                                    source_real[lane_index] * scale_real -
                                    source_imag[lane_index] * scale_imag;
                                target_imag[lane_index] +=
                                    source_real[lane_index] * scale_imag +
                                    source_imag[lane_index] * scale_real;
                            }
                        } else {
#pragma omp simd
                            for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                                target_real[lane_index] +=
                                    source_real[lane_index] * scale_real;
                            }
                        }
                    }
                }
            }

            /* Stage 2: out[d][a] = sum_b gamma1[a][b] * middle[b][d]. */
            for (int last = 0; last < kSize; ++last) {
                for (int first = 0; first < kSize; ++first) {
                    Real accumulator_real[kBlock];
                    Real accumulator_imag[kBlock];
                    for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                        accumulator_real[lane_index] = Real(0);
                        accumulator_imag[lane_index] = Real(0);
                    }
                    for (int middle = 0; middle < kSize; ++middle) {
                        const Real scale_real = left_real[first * kSize + middle];
                        const Real scale_imag = left_imag[first * kSize + middle];
                        const Real* source_real =
                            middle_real + (middle * kSize + last) * kBlock;
                        const Real* source_imag =
                            middle_imag + (middle * kSize + last) * kBlock;
                        if constexpr (Complex) {
#pragma omp simd
                            for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                                accumulator_real[lane_index] +=
                                    source_real[lane_index] * scale_real -
                                    source_imag[lane_index] * scale_imag;
                                accumulator_imag[lane_index] +=
                                    source_real[lane_index] * scale_imag +
                                    source_imag[lane_index] * scale_real;
                            }
                        } else {
#pragma omp simd
                            for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                                accumulator_real[lane_index] +=
                                    source_real[lane_index] * scale_real;
                            }
                        }
                    }
                    Real* destination = output_block + (last * kSize + first) * row_stride;
                    for (int lane_index = 0; lane_index < lanes; ++lane_index) {
                        destination[lane_index * kChannels] = accumulator_real[lane_index];
                        if constexpr (Complex) {
                            destination[lane_index * kChannels + 1] =
                                accumulator_imag[lane_index];
                        }
                    }
                }
            }
        }
    }
}

/* 快路径三态结果：not_matched（不满足匹配，继续通用执行）；success（已把
 * 最终结果直接写入 out）；failure（匹配成功但输入形状/空指针/dtype 非法，
 * 整个调用必须 fail closed 返回 INVALID）。 */
enum class FastPathResult { not_matched, success, failure };

// specialize=False 时由 Python 侧设置该变量，强制走通用多步路径以便 A/B 对照。
bool fused_paths_disabled() {
    // 不缓存：A/B 对照会在同一进程内反复切换该变量。
    return std::getenv("PYQCD_EINSUM_DISABLE_FUSED") != nullptr;
}

/* 尝试 sandwich 融合：先看 `PYQCD_EINSUM_DISABLE_FUSED`（每次现读，便于
 * 同进程 A/B），再 match_sandwich 匹配；从活表解引用 tensor/left/right 槽位，
 * 只接受尚未带标签、形状与匹配几何逐项相等、指针非空的原始操作数（广播或
 * 已物化操作数返回 not_matched 走通用路径）。按 dtype 实例化
 * `sandwich4_values<Real, Complex>` 的实数/复数版本直接写 `output`；trace
 * 开启时输出几何与耗时。 */
FastPathResult try_sandwich_fast_path(const ExecutionPlan& execution,
                                      const std::vector<SlotData>& active,
                                      uint8_t* output) {
    SandwichGeometry geometry;
    if (fused_paths_disabled() || !match_sandwich(execution, &geometry)) {
        return FastPathResult::not_matched;
    }
    const auto lookup = [&](int32_t position) -> const SlotData* {
        if (position < 0 || static_cast<std::size_t>(position) >= active.size()) {
            return nullptr;
        }
        return &active[static_cast<std::size_t>(position)];
    };
    const SlotData* tensor = lookup(geometry.tensor_position);
    const SlotData* left = lookup(geometry.left_matrix_position);
    const SlotData* right = lookup(geometry.right_matrix_position);
    if (tensor == nullptr || left == nullptr || right == nullptr || output == nullptr) {
        return FastPathResult::failure;
    }
    /* Only raw, exactly shaped operands use the fused kernel; broadcast (size-1)
     * or already materialised operands fall back to pack/GEMM. */
    if (tensor->has_labels || left->has_labels || right->has_labels ||
        tensor->data() == nullptr || left->data() == nullptr || right->data() == nullptr ||
        tensor->shape != geometry.tensor_shape || left->shape != geometry.left_matrix_shape ||
        right->shape != geometry.right_matrix_shape) {
        return FastPathResult::not_matched;
    }
    const auto start = std::chrono::steady_clock::now();
    switch (execution.dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            sandwich4_values<double, true>(reinterpret_cast<const double*>(tensor->data()),
                                           reinterpret_cast<const double*>(left->data()),
                                           reinterpret_cast<const double*>(right->data()),
                                           reinterpret_cast<double*>(output), geometry);
            break;
        case QCD_DTYPE_COMPLEX64:
            sandwich4_values<float, true>(reinterpret_cast<const float*>(tensor->data()),
                                          reinterpret_cast<const float*>(left->data()),
                                          reinterpret_cast<const float*>(right->data()),
                                          reinterpret_cast<float*>(output), geometry);
            break;
        case QCD_DTYPE_FLOAT64:
            sandwich4_values<double, false>(reinterpret_cast<const double*>(tensor->data()),
                                            reinterpret_cast<const double*>(left->data()),
                                            reinterpret_cast<const double*>(right->data()),
                                            reinterpret_cast<double*>(output), geometry);
            break;
        case QCD_DTYPE_FLOAT32:
            sandwich4_values<float, false>(reinterpret_cast<const float*>(tensor->data()),
                                           reinterpret_cast<const float*>(left->data()),
                                           reinterpret_cast<const float*>(right->data()),
                                           reinterpret_cast<float*>(output), geometry);
            break;
        default:
            return FastPathResult::failure;
    }
    if (trace_enabled()) {
        std::fprintf(stderr,
                     "PYQCD_EINSUM_KUPL_SANDWICH prefix=%lld left=%lld middle=%lld "
                     "right=%lld lane=%lld kernel=1 total_ms=%.3f\n",
                     static_cast<long long>(geometry.prefix),
                     static_cast<long long>(geometry.left),
                     static_cast<long long>(geometry.contracted_left),
                     static_cast<long long>(geometry.right),
                     static_cast<long long>(geometry.lane), elapsed_ms(start));
    }
    return FastPathResult::success;
}

}  // namespace

namespace pyqcd_einsum {

/* 执行一条已解析的 version-2 计划（内部核心，也被声明于 einsum_topology.h）：
 *   - 参数：`tensors_address` 指向 int64 地址数组（每项是主机操作数缓冲地址），
 *     `out_address` 指向 int64[1]（主机输出地址）；两个地址表都必须非空；
 *   - 初始化活表 `active`：输入槽 external 指向地址、shape 取自计划输入形状；
 *     负形状/乘积溢出/非零元素但空指针都判 INVALID；
 *   - 先尝试 sandwich 快路径；not_matched 才逐步执行；failure 直接 INVALID；
 *   - 每步校验 positions 与输出元数据，按 arity=1 调 `execute_unary`、arity=2
 *     调 `execute_pair`（先 resolve_input 解析实际槽位）；
 *   - 按降序位置从活表删除被消费槽并把结果压到表尾；
 *   - 结束时活表必须恰剩一个槽且标签严格等于 `execution.output_labels`，
 *     形状按 `sizes` 回填校验，最后 `memmove` 到最终输出（调用方提供输出
 *     缓冲；memmove 语义允许与输入缓冲重叠时仍正确）。
 * 返回 0 成功或 1/2/3 状态码。 */
int execute_parsed_contract(const ExecutionPlan& execution, long long tensors_address,
                            long long out_address) {
    const int64_t* tensor_addresses =
        as_const_pointer<int64_t>(static_cast<int64_t>(tensors_address));
    int64_t* output_addresses = as_pointer<int64_t>(static_cast<int64_t>(out_address));
    if (tensor_addresses == nullptr || output_addresses == nullptr) {
        return QCD_STATUS_INVALID;
    }
    if (execution.num_inputs <= 0 || execution.steps.empty() || scalar_size(execution.dtype_id) == 0) {
        return QCD_STATUS_INVALID;
    }

    std::vector<SlotData> active(static_cast<std::size_t>(execution.num_inputs));
    for (int32_t input_index = 0; input_index < execution.num_inputs; ++input_index) {
        const int64_t input_address = tensor_addresses[input_index];
        SlotData& slot = active[static_cast<std::size_t>(input_index)];
        slot.external = as_const_pointer<uint8_t>(input_address);
        slot.shape = execution.input_shapes[static_cast<std::size_t>(input_index)];
        if (!valid_shape(slot.shape)) {
            return QCD_STATUS_INVALID;
        }
        int64_t count = 1;
        if (!::checked_product(slot.shape, &count)) {
            return QCD_STATUS_INVALID;
        }
        if (count != 0 && slot.external == nullptr) {
            return QCD_STATUS_INVALID;
        }
    }

    uint8_t* final_destination = as_pointer<uint8_t>(output_addresses[0]);
    const FastPathResult fast_result =
        try_sandwich_fast_path(execution, active, final_destination);
    if (fast_result == FastPathResult::success) {
        return QCD_STATUS_OK;
    }
    if (fast_result == FastPathResult::failure) {
        return QCD_STATUS_INVALID;
    }

    for (std::size_t step_index = 0; step_index < execution.steps.size(); ++step_index) {
        const ExecutionStep& step = execution.steps[step_index];
        std::vector<int32_t> descending_positions;
        if (!valid_positions(step, active.size(), &descending_positions) ||
            !shape_matches_symbols(step.output, execution.sizes)) {
            return QCD_STATUS_INVALID;
        }

        TensorMeta actual_input;
        SlotData intermediate;
        if (step.positions.size() == 1) {
            const SlotData& source = active[static_cast<std::size_t>(step.positions[0])];
            if (!resolve_input(source, step.inputs[0], execution.sizes, &actual_input) ||
                !execute_unary(source, actual_input, step.output, execution.sizes,
                               execution.dtype_id, &intermediate)) {
                return QCD_STATUS_INVALID;
            }
        } else {
            const SlotData& left = active[static_cast<std::size_t>(step.positions[0])];
            const SlotData& right = active[static_cast<std::size_t>(step.positions[1])];
            TensorMeta actual_left;
            TensorMeta actual_right;
            if (!resolve_input(left, step.inputs[0], execution.sizes, &actual_left) ||
                !resolve_input(right, step.inputs[1], execution.sizes, &actual_right) ||
                !execute_pair(left, right, actual_left, actual_right, step.output,
                              execution.sizes, execution.dtype_id, &intermediate)) {
                return QCD_STATUS_INVALID;
            }
        }

        for (int32_t position : descending_positions) {
            active.erase(active.begin() + position);
        }
        active.push_back(std::move(intermediate));
    }

    if (active.size() != 1 || !active[0].has_labels ||
        !tensors_match(active[0].labels, execution.output_labels)) {
        return QCD_STATUS_INVALID;
    }

    TensorMeta final_output;
    final_output.labels = execution.output_labels;
    final_output.shape.resize(final_output.labels.size());
    for (std::size_t axis = 0; axis < final_output.labels.size(); ++axis) {
        final_output.shape[axis] =
            execution.sizes[static_cast<std::size_t>(final_output.labels[axis])];
    }
    if (!tensors_match(active[0].labels, final_output.labels) ||
        active[0].shape != final_output.shape) {
        return QCD_STATUS_INVALID;
    }

    int64_t final_count = 1;
    std::size_t final_bytes = 0;
    if (!::checked_product(final_output.shape, &final_count) ||
        !checked_bytes(final_count, element_size(execution.dtype_id), &final_bytes)) {
        return QCD_STATUS_INVALID;
    }
    uint8_t* destination = final_destination;
    if (final_bytes != 0 && (destination == nullptr || active[0].data() == nullptr)) {
        return QCD_STATUS_INVALID;
    }
    if (final_bytes != 0) {
        std::memmove(destination, active[0].data(), final_bytes);
    }
    return QCD_STATUS_OK;
}

}  // namespace pyqcd_einsum

namespace {

/* `applyContractQcd` 内部：校验 plan/params 地址非空、解析 version-2 计划，
 * 再交给 `execute_parsed_contract`。`params` 当前仅要求非空（保留 ABI 参数）。 */
int execute_contract(long long plan_address, long long tensors_address, long long out_address,
                     long long params_address) {
    const void* serialized = as_const_pointer<void>(static_cast<int64_t>(plan_address));
    const int32_t* params = as_const_pointer<int32_t>(static_cast<int64_t>(params_address));
    if (serialized == nullptr || params == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    ExecutionPlan execution;
    std::string error;
    if (!pyqcd_einsum::parse_execution_plan(serialized, &execution, &error)) {
        return QCD_STATUS_INVALID;
    }
    return execute_parsed_contract(execution, tensors_address, out_address);
}

/* compiled context：只缓存解析后的不可变 `ExecutionPlan`（不复用数值缓冲、
 * 不缓存输入指针；每次执行仍用局部 SlotData 与 BufferPool）。魔数
 * `0x5143454b55504c58`（"QCEKUPLX"）与 CUDA 的 context 魔数不同，防止跨后端
 * 误用。释放由 `applyDestroyQcd` 通过 `delete` 完成。 */
struct CompiledContext {
    uint64_t magic = 0x5143454b55504c58ULL;  // "QCEKUPLX", distinct from CUDA.
    ExecutionPlan execution;
};

/* 保护 context 生命周期：execute 取 shared_lock（允许多线程并发执行同一
 * 只读计划），destroy 取 unique_lock（等待所有执行退出后删除）。注意这不能
 * 防止调用方在 destroy 之后继续使用旧句柄——那是调用方生命周期责任。 */
std::shared_mutex context_lifecycle_mutex;

/* `applyCompileQcd` 内部：要求 plan/params/out_context 三个地址非空；
 * 解析计划并拒绝空输入/空步骤，把堆上分配的 `CompiledContext*` 作为 int64
 * 写入 `*out_context`。`params` 当前不消费（只要求非空）。分配失败抛出
 * bad_alloc，由 C ABI 包装层转状态码 2。 */
int compile_contract(long long plan_address, long long params_address, long long out_context) {
    const void* serialized = as_const_pointer<void>(static_cast<int64_t>(plan_address));
    const int32_t* params = as_const_pointer<int32_t>(static_cast<int64_t>(params_address));
    int64_t* destination = as_pointer<int64_t>(static_cast<int64_t>(out_context));
    if (serialized == nullptr || params == nullptr || destination == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    auto context = std::make_unique<CompiledContext>();
    std::string error;
    if (!pyqcd_einsum::parse_execution_plan(serialized, &context->execution, &error) ||
        context->execution.num_inputs <= 0 || context->execution.steps.empty()) {
        return QCD_STATUS_INVALID;
    }
    *destination = static_cast<int64_t>(reinterpret_cast<std::intptr_t>(context.release()));
    return QCD_STATUS_OK;
}

/* `applyCompiledQcd` 内部：共享锁下校验 context 魔数，再复用缓存的
 * `ExecutionPlan` 执行；`tensors_address`/`out_address` 的语义与
 * `execute_contract` 相同。`params` 只检查非空。 */
int execute_compiled(long long context_address, long long tensors_address, long long out_address,
                     long long params_address) {
    std::shared_lock<std::shared_mutex> lifecycle(context_lifecycle_mutex);
    auto* context = as_pointer<CompiledContext>(static_cast<int64_t>(context_address));
    const int32_t* params = as_const_pointer<int32_t>(static_cast<int64_t>(params_address));
    if (context == nullptr || context->magic != CompiledContext{}.magic || params == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    return execute_parsed_contract(context->execution, tensors_address, out_address);
}

/* `applyDestroyQcd` 内部：唯一锁下校验魔数、清零魔数并 `delete`；空句柄或
 * 错误魔数静默忽略（幂等）。 */
void destroy_compiled(long long context_address) {
    std::unique_lock<std::shared_mutex> lifecycle(context_lifecycle_mutex);
    auto* context = as_pointer<CompiledContext>(static_cast<int64_t>(context_address));
    if (context == nullptr || context->magic != CompiledContext{}.magic) {
        return;
    }
    context->magic = 0;
    delete context;
}

}  // namespace

/* 导出：`applyContractQcd(plan, tensors, out, params)`。
 * 地址表语义见文件头；异常边界把 bad_alloc/length_error 映射为 2，其它异常
 * 映射为 3。每次调用都会重新解析计划（需要复用解析结果时用 compiled 三入口）。 */
extern "C" QCD_EINSUM_API int applyContractQcd(long long plan, long long tensors, long long out,
                                                long long params) {
    try {
        return execute_contract(plan, tensors, out, params);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (const std::length_error&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出：编译计划为不透明上下文句柄，成功时 `*out_context` 为堆地址；
 * 失败不修改输出（`compile_contract` 仅在成功时写 destination）。 */
extern "C" QCD_EINSUM_API int applyCompileQcd(long long plan, long long params,
                                               long long out_context) {
    try {
        return compile_contract(plan, params, out_context);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出：用已编译上下文执行；上下文必须由本 KUPL 库产生且仍存活。 */
extern "C" QCD_EINSUM_API int applyCompiledQcd(long long context, long long tensors,
                                                long long out, long long params) {
    try {
        return execute_compiled(context, tensors, out, params);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (const std::length_error&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出：销毁上下文；返回 void，任何内部异常被吞掉（析构失败不影响调用方）。 */
extern "C" QCD_EINSUM_API void applyDestroyQcd(long long context) {
    try {
        destroy_compiled(context);
    } catch (...) {
    }
}
