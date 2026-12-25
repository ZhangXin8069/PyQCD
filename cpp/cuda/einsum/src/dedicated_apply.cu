/*
 * ============================================================================
 * dedicated_apply.cu — CUDA 库「固定步表执行器 + 四个设备 provider + 融合
 *                      QCD 收缩扩展 kernel」
 * ============================================================================
 *
 * 一、文件职责
 *   本 TU 是 CUDA 侧数值 kernel 的主要实现，包含四类入口：
 *     1. `qcd_cuda_dedicated_apply`：消费 KUPL 编码器生成的 v1 步表，逐步
 *        pack（含 mixed 逐元素窄化）-> cuBLAS batched GEMM -> unpack；支持
 *        float32/float64/complex64/complex128 及 mixed 伪 dtype 4/5；
 *     2. `qcd_cuda_dedicated_dtypes`：按运行期 cuBLAS 符号齐备程度返回
 *        dtype 能力 bit 掩码（供 Python 裁剪白名单）；
 *     3. `qcd_cuda_fused_c128_gemm` / `qcd_cuda_batched_basis_c128` /
 *        `qcd_cuda_inner_contract_c128`：生产 QCD 形状的融合扩展（首步
 *        c128->c64 窄化 GEMM、批处理色基收缩、重叠内积），不匹配返回非 0 由
 *        Python 回落；
 *     4. 四个内部 provider（`qcd_cuda_permute` / `qcd_cuda_hadamard` /
 *        `qcd_cuda_reduce` / `qcd_cuda_batched_gemm`，声明于 `einsum_cuda.h`，
 *        以 hidden visibility 导出）：既被固定步表执行器使用，也被
 *        `apply_contract.cu` 的 version-2/拓扑执行器调用。
 *
 * 二、在原生收缩栈中的位置与 Python 对应
 *   - 步表格式与 KUPL `cpp/kupl/einsum/include/dedicated_apply.h` 完全相同；
 *     编码端唯一为 `pyqcd/einsum/_kernel_kupl.py::_dedicated_plan`。
 *   - Python 调用：
 *       * `_kernel_cuda.py::try_dedicated`（ctypes 绑定 dedicated_apply）；
 *       * `_kernel_cuda.dedicated_dtypes` -> `qcd_cuda_dedicated_dtypes`；
 *       * `_mixed.py` -> `_kernel_cuda.fused_c128_to_c64_gemm` /
 *         `_fused_batched_basis_contract` / `_fused_inner_contract`（对应
 *         三个融合导出函数）；
 *       * `cuda/_program.py::TopologyBinding` / `cuda/einsum.pyx::contract_plan`
 *         经 `apply_contract.cu` 间接调用四个 provider。
 *   - 设备内存来自本 TU 的进程级 `DeviceBlockPool` + 调用级 `CallArena`；
 *     步步执行使用一个 cuBLAS handle（`HandleState` 互斥量串行化整次调用）。
 *
 * 三、数据布局 / ABI / 错误码 / 数值口径
 *   - 所有张量指针为**设备指针**，C 行主序连续；复数按交错实虚对
 *     `[re, im]` 存放（`cuFloatComplex` / `cuDoubleComplex`，与 numpy/cupy
 *     一致，编译期 static_assert 钉死）。dtype_id 0..3 语义同 einsum_define.h；
 *     4/5 为 mixed 伪 id：表头仍按计算精度 1/3 解析，`force_pack` 强制外部
 *     操作数走 pack 并在拷贝时窄化（`ConvertValue`）。
 *   - 返回码：0 成功；1 参数/格式/形状/轴表/对齐错误；2 显存不足；3 内部
 *     错误（含 provider 缺失）；4 `QCD_CUDA_DEDICATED_UNSUPPORTED`（dtype 无
 *     可用符号、complex128 单步超过 40G MAC 预算、表规模越界等，供上层
 *     fail-open 回落）。
 *   - GEMM 精度契约：float32 只进 `cublasSgemm*`、float64 只进 `cublasDgemm*`、
 *     complex 走 `cublasCgemm*`/`cublasZgemm*`（batch==1 用普通版本，batch>1
 *     用 `*StridedBatched`）；行主序通过把 A/B 对调映射为 cuBLAS 列主序
 *     （等价于两个 `CUBLAS_OP_T`）实现，详见 `GemmDispatch`。
 *   - 短路径：`k==1` 为存储精度缩放；`m==1` 或 `n==1` 为广播归约，手工累加
 *     使用**双精度（复数 cuDoubleComplex）累加器**再舍入回存储精度，与
 *     KUPL `Accumulator<T>` 口径对齐；小 M/K 大 N 走 `small_outer_kernel`。
 *   - 诊断：`PYQCD_EINSUM_DEDICATED_TRACE=1` 时打印解析/分配/每步耗时与
 *     池操作（debug 同步点，仅诊断）；`PYQCD_EINSUM_CUBLAS_LIB` 可指定
 *     cuBLAS 符号探测库；`PYQCD_EINSUM_CUDA_POOL_FRACTION`（0..0.95）控制
 *     设备块池占显存上限（默认 0.75，下限 2 GiB）。
 *
 * 四、端口兼容与注意事项（CUDA / ROCm-DCU）
 *   - 代码不使用 `__HIP__` 等条件编译分支，而通过运行时动态符号探测与
 *     标准 cuBLAS/HIP 接口兼容：`gemm_symbol_scope()` 默认 `RTLD_DEFAULT`，
 *     可指向显式 libcublas；缺少 cgemm/zgemm 或 StridedBatched 时返回
 *     UNSUPPORTED 而非崩溃。
 *   - 当 `cublas*StridedBatched` 返回 `CUBLAS_STATUS_NOT_SUPPORTED` 时，
 *     `qcd_cuda_batched_gemm` 尝试动态加载 `libcublasLt` 的 `cublasLtMatmul`
 *     回退；部分 ROCm/DCU 环境没有 cublasLt，此时回退失败并返回内部错误。
 *   - 复数细长归约的 TT（转置输出）优化、融合 kernel 在代码里只使用
 *     cuComplex / double2 / float2 等平凡布局与普通乘法，不依赖 CUDA 专属
 *     PTX；实测性能数据在 DCU/V100/P100 上分别记录于 C++ 注释与 AGENTS。
 *   - 线程模型：fixed-table 入口用 `HandleState::mutex` 串行化整次调用
 *     （arena/句柄共用）；公共 provider 本身无全局可变状态，可并发调用
 *     （除 `DeviceBlockPool` 内部互斥量）。所有入口在 C ABI 边界捕获异常。
 */

#include "einsum_dedicated.h"

#include <cuComplex.h>
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

#include "einsum_cuda.h"

/* numpy/cupy 的复数元素在内存里是交错的 [re, im] 对，与 cuComplex 布局一致。本 TU
 * 对复数只做指针算术（乘加交给 cuBLAS 的 Cgemm/Zgemm），按 cuFloatComplex /
 * cuDoubleComplex 取元素宽度即等价于按 numpy 的交错缓冲直传；布局前提编译期钉死。 */
static_assert(sizeof(cuFloatComplex) == 2 * sizeof(float),
              "cuFloatComplex must be an interleaved re/im pair");
static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(double),
              "cuDoubleComplex must be an interleaved re/im pair");

/* CUDA 侧的固定步表执行器：格式见 include/einsum_dedicated.h。
 *
 * 与 KUPL `src/dedicated_apply.cpp` 的分工完全相同——步表已展开到
 * 「槽位 + 轴序 + batch/M/N/K」，本 TU 只做 pack → GEMM → unpack：
 *
 *   * pack / unpack 复用 `qcd_cuda_permute`（通用 strided gather，
 *     `shape` 给目标连续形状、`src_stride` 给源步长），不重复写搬运 kernel；
 *   * GEMM 用 cuBLAS：batch == 1 走 `cublasSgemm` / `cublasDgemm`，batch > 1 走
 *     对应的 `*StridedBatched`（单精度只进 32F 计算，双精度只进 64F，绝不混用）；
 *   * 中间槽与 pack 缓冲来自本 TU 的进程级设备块池：一次调用只在开头 cudaMalloc
 *     一次（单块 arena 切分），步内不再分配。
 *
 * 解析与校验口径逐条对齐 KUPL 侧（同一份 v1 格式、同一组返回码），因此 Python
 * 生成端产出的任何一条合法步表在两个后端上的可行性判定一致。
 */

namespace {

/* `mixed` 内核（Python `pyqcd/einsum/_mixed.py`）在 CUDA 上的落地方式：源张量是
 * 双精度、步表与 GEMM 全是单精度。这个枚举只描述"源那一侧比计算类型宽一档"，
 * 与 KUPL `convert_gather.h` 的 `ConvertSource` 逐值同义。 */
enum class ConvertSource { kNone = -1, kFloat64 = 0, kComplex128 = 1 };

constexpr int kMaxRank = QCD_CUDA_DEDICATED_MAX_RANK;
constexpr int kMaxSlots = QCD_CUDA_DEDICATED_MAX_SLOTS;
constexpr int kMaxOperands = QCD_CUDA_DEDICATED_MAX_OPERANDS;
constexpr int kMaxSteps = QCD_CUDA_DEDICATED_MAX_STEPS;
constexpr std::uint64_t kMaxTableBytes = std::uint64_t(1) << 28;

/* 每个中间槽 / pack 缓冲在 arena 里的起点按 256 字节对齐：cuBLAS 的分块内核在
 * 16 字节对齐上性能最好，而 float32 的累计偏移只能保证 4 字节。 */
constexpr std::size_t kArenaAlignment = 256;
constexpr std::size_t kMinPooledBytes = std::size_t(1) << 20;   /* 1 MiB */
constexpr std::size_t kMinDevicePoolBytes = std::size_t(1) << 31; /* 2 GiB */
constexpr std::int64_t kMaxComplex128GemmMacs = 40000000000LL;

/* 设备显存块池的容量上限（字节）：按当前设备总显存 × 比例（默认 0.75，
 * 可由 `PYQCD_EINSUM_CUDA_POOL_FRACTION` 在 [0,0.95] 内覆盖）计算，下限
 * `kMinDevicePoolBytes`（2 GiB）。结果按线程/设备缓存（cudaGetDevice +
 * cudaGetDeviceProperties 只在设备变化后重查）；无卡/查询失败返回下限。
 * 注意这是 pool 的“可缓存字节预算”，不是单次 arena 上限。 */
std::size_t device_pool_limit() {
    static thread_local int cached_device = -1;
    static thread_local std::size_t cached_limit = kMinDevicePoolBytes;

    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        return cached_limit;
    }
    if (device == cached_device) {
        return cached_limit;
    }

    cudaDeviceProp properties{};
    std::size_t limit = kMinDevicePoolBytes;
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        double fraction = 0.75;
        if (const char* value = std::getenv("PYQCD_EINSUM_CUDA_POOL_FRACTION")) {
            char* end = nullptr;
            const double parsed = std::strtod(value, &end);
            if (end != value && parsed >= 0.0 && parsed <= 0.95) {
                fraction = parsed;
            }
        }
        const double budget =
            static_cast<double>(properties.totalGlobalMem) * fraction;
        if (budget >= static_cast<double>(kMinDevicePoolBytes)) {
            limit = static_cast<std::size_t>(budget);
        }
    }
    cached_device = device;
    cached_limit = limit;
    return cached_limit;
}

/* 诊断开关：`PYQCD_EINSUM_DEDICATED_TRACE` 非空且非 "0" 开启；进程内首次
 * 读取后缓存。开启时会插入 cudaDeviceSynchronize（仅调试，不代表生产耗时）。 */
bool trace_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("PYQCD_EINSUM_DEDICATED_TRACE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

using TraceClock = std::chrono::steady_clock;

double trace_ms(TraceClock::time_point begin, TraceClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

/* 向上对齐到 `alignment`（256 字节 arena 对齐用）：先检查加法溢出
 * (`value > SIZE_MAX - alignment + 1`)；alignment==0 也返回 false。 */
bool checked_align_up(std::size_t value, std::size_t alignment, std::size_t* result) {
    if (alignment == 0 || value > std::numeric_limits<std::size_t>::max() - alignment + 1) {
        return false;
    }
    *result = (value + alignment - 1) / alignment * alignment;
    return true;
}

/* ------------------------------------------------------------------ 读取器 */

/* 受限顺序读取器（v1 步表全部小端本机字节序、紧凑排列）：剩余长度不足即
 * 返回 false；`position()/bytes()` 用于尾随字节检查；不假设输入对齐。 */
class Reader {
  public:
    Reader(const void* data, std::size_t bytes)
        : base_(static_cast<const std::uint8_t*>(data)), bytes_(bytes) {}

    bool read_i32(std::int32_t* value) {
        if (position_ + sizeof(std::int32_t) > bytes_) {
            return false;
        }
        std::memcpy(value, base_ + position_, sizeof(std::int32_t));
        position_ += sizeof(std::int32_t);
        return true;
    }

    bool read_i64(std::int64_t* value) {
        if (position_ + sizeof(std::int64_t) > bytes_) {
            return false;
        }
        std::memcpy(value, base_ + position_, sizeof(std::int64_t));
        position_ += sizeof(std::int64_t);
        return true;
    }

    std::size_t position() const { return position_; }
    std::size_t bytes() const { return bytes_; }

  private:
    const std::uint8_t* base_;
    std::size_t bytes_;
    std::size_t position_ = 0;
};

/* ------------------------------------------------------------------ 基础 */

bool checked_mul(std::int64_t left, std::int64_t right, std::int64_t* result) {
    if (left < 0 || right < 0 ||
        (right != 0 && left > std::numeric_limits<std::int64_t>::max() / right)) {
        return false;
    }
    *result = left * right;
    return true;
}

bool checked_bytes(std::int64_t count, std::size_t element, std::size_t* bytes) {
    if (count < 0 || element == 0 ||
        static_cast<std::uint64_t>(count) >
            static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / element)) {
        return false;
    }
    *bytes = static_cast<std::size_t>(count) * element;
    return true;
}

/* ------------------------------------------------------------------ 表结构 */

/* v1 步表解析后的内存结构（与 KUPL dedicated_apply.cpp 的 Table/Step 同名
 * 字段语义一致）：
 *   - Shape：rank + 逐轴 extent（最多 32 阶）；
 *   - Step：槽位 a/b/dst、各侧 rank、batch/m/k rank、batch/m/n/k 乘积、
 *     是否 pack（a/b/c）、规范轴长/源步长/目的步长（元素单位）；
 *   - Table：操作数/中间槽/输出形状与步骤序列。
 * 轴表语义（同头文件）：a_axes/b_axes 是规范序 [batch,M,K]/[batch,K,N] 各轴
 * 在原张量中的物理轴号；c_axes[p] 是结果物理轴 p 在规范序 [batch,M,N] 中的
 * 位置；dst_slot=-1 仅允许最后一步。 */
struct Shape {
    int rank = 0;
    std::int64_t extents[kMaxRank] = {};
};

struct Step {
    int a_slot = 0;
    int b_slot = 0;
    int dst_slot = -1;
    int rank_a = 0;
    int rank_b = 0;
    int rank_c = 0;
    int batch_rank = 0;
    int m_rank = 0;
    int k_rank = 0;
    std::int64_t batch = 0;
    std::int64_t m = 0;
    std::int64_t n = 0;
    std::int64_t k = 0;
    bool pack_a = false;
    bool pack_b = false;
    bool pack_c = false;
    /* 规范序各轴长（按本操作数自己的规范序）。 */
    std::int64_t a_extent[kMaxRank] = {};
    std::int64_t b_extent[kMaxRank] = {};
    std::int64_t c_extent[kMaxRank] = {};
    /* pack：源张量按规范序的步长（元素）。 */
    std::int64_t a_source_steps[kMaxRank] = {};
    std::int64_t b_source_steps[kMaxRank] = {};
    /* unpack：目的物理轴 p 的源步长（紧凑规范序）。 */
    std::int64_t c_source_steps[kMaxRank] = {};
    /* unpack：目的物理轴 p 的轴长（与 c_extent 的索引口径不同）。 */
    std::int64_t c_destination_extents[kMaxRank] = {};
};

struct Table {
    int num_operands = 0;
    int num_slots = 0;
    int out_rank = 0;
    int dtype_id = 0;
    std::vector<Shape> operands;
    std::vector<Shape> slots;
    Shape output;
    std::vector<Step> steps;
};

bool read_shape(Reader* reader, Shape* shape) {
    std::int32_t rank = 0;
    if (!reader->read_i32(&rank) || rank < 0 || rank > kMaxRank) {
        return false;
    }
    shape->rank = rank;
    for (int axis = 0; axis < rank; ++axis) {
        if (!reader->read_i64(&shape->extents[axis]) || shape->extents[axis] < 0) {
            return false;
        }
    }
    return true;
}

bool is_permutation(const std::int32_t* axes, int rank) {
    bool seen[kMaxRank] = {};
    for (int axis = 0; axis < rank; ++axis) {
        if (axes[axis] < 0 || axes[axis] >= rank || seen[axes[axis]]) {
            return false;
        }
        seen[axes[axis]] = true;
    }
    return true;
}

bool product_range(const std::int64_t* values, int begin, int end, std::int64_t* result) {
    std::int64_t value = 1;
    for (int index = begin; index < end; ++index) {
        if (!checked_mul(value, values[index], &value)) {
            return false;
        }
    }
    *result = value;
    return true;
}

bool product_shape(const Shape& shape, std::int64_t* result) {
    return product_range(shape.extents, 0, shape.rank, result);
}

bool suffix_steps(const std::int64_t* extents, int rank, std::int64_t* steps) {
    std::int64_t running = 1;
    for (int axis = rank - 1; axis >= 0; --axis) {
        steps[axis] = running;
        if (!checked_mul(running, extents[axis], &running)) {
            return false;
        }
    }
    return true;
}

bool shape_strides(const Shape& shape, std::int64_t* strides) {
    return suffix_steps(shape.extents, shape.rank, strides);
}

/* Full-scene A100 measurements show that complex128 plans containing a single
 * GEMM above 40G MAC are 1.38-2.00x slower through this explicit
 * pack/unpack executor, while equivalent plans below the boundary remain
 * faster (0.95-0.97x). Returning UNSUPPORTED makes the existing fail-open
 * dispatcher use the generic cuBLAS path without changing results.
 * 中文：仅对 complex128 生效；任一步 batch*m*n*k 超过 4e10 MAC（或乘法溢出）
 * 即判定本执行器无收益，返回 UNSUPPORTED(4) 让上层走通用路径（只影响性能
 * 选路，不改数值结果）。 */
bool exceeds_complex128_gemm_budget(const Table& table) {
    if (table.dtype_id != QCD_DTYPE_COMPLEX128) {
        return false;
    }
    for (const Step& step : table.steps) {
        std::int64_t macs = 0;
        if (!checked_mul(step.batch, step.m, &macs) ||
            !checked_mul(macs, step.n, &macs) ||
            !checked_mul(macs, step.k, &macs)) {
            return true;
        }
        if (macs > kMaxComplex128GemmMacs) {
            return true;
        }
    }
    return false;
}

struct PackScratchLayout {
    std::size_t a_offset = 0;
    std::size_t b_offset = 0;
    std::size_t c_offset = 0;
    std::size_t t_offset = 0;
    std::size_t total_bytes = 0;
};

/* 细长归约（K 大、输出小）的复数 GEMM 走 TT 转置输出再转回：实测 DCU 上
 * b=3,m=1600,n=100,k=10000 由 9.35 ms 降到 6.16 ms，b=1 由 3.27 降到 2.10 ms。
 * 只在复数类型执行（实数档未验证，保持原路径）；scratch 只为这些小输出分配。 */
bool transposed_gemm_candidate(const Step& step) {
    if (step.batch <= 0 || step.m <= 1 || step.n <= 1 || step.k < 1024) {
        return false;
    }
    std::int64_t elements = 0;
    if (!checked_mul(step.batch, step.m, &elements) ||
        !checked_mul(elements, step.n, &elements)) {
        return false;
    }
    return elements <= 2000000;
}

/* 计算一步所需 scratch 的布局：按需为 pack_a / pack_b / pack_c 分配元素数
 * （batch*m*k / batch*k*n / batch*m*n）的空间，每段之间 256 字节对齐；若
 * `transposed_gemm_candidate(step)` 为真，再追加一份 `[B,N,M]` 的转置输出
 * 临时区 t_offset。返回总字节数（最后再对齐到 256）与各段偏移；任何乘法/
 * 字节数溢出返回 INVALID。注意该函数只算布局，不分配显存。 */
int pack_scratch_layout(const Step& step, std::size_t element, PackScratchLayout* layout) {
    if (layout == nullptr) {
        return QCD_STATUS_INVALID;
    }
    std::size_t used = 0;
    std::size_t bytes = 0;
    if (step.pack_a) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.m, &elements) ||
            !checked_mul(elements, step.k, &elements) ||
            !checked_bytes(elements, element, &bytes)) {
            return QCD_STATUS_INVALID;
        }
        layout->a_offset = used;
        if (bytes > std::numeric_limits<std::size_t>::max() - used) {
            return QCD_STATUS_INVALID;
        }
        used += bytes;
    }
    if (!checked_align_up(used, kArenaAlignment, &used)) {
        return QCD_STATUS_INVALID;
    }
    if (step.pack_b) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.k, &elements) ||
            !checked_mul(elements, step.n, &elements) ||
            !checked_bytes(elements, element, &bytes)) {
            return QCD_STATUS_INVALID;
        }
        layout->b_offset = used;
        if (bytes > std::numeric_limits<std::size_t>::max() - used) {
            return QCD_STATUS_INVALID;
        }
        used += bytes;
    }
    if (!checked_align_up(used, kArenaAlignment, &used)) {
        return QCD_STATUS_INVALID;
    }
    if (step.pack_c) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.m, &elements) ||
            !checked_mul(elements, step.n, &elements) ||
            !checked_bytes(elements, element, &bytes)) {
            return QCD_STATUS_INVALID;
        }
        layout->c_offset = used;
        if (bytes > std::numeric_limits<std::size_t>::max() - used) {
            return QCD_STATUS_INVALID;
        }
        used += bytes;
    }
    if (!checked_align_up(used, kArenaAlignment, &used)) {
        return QCD_STATUS_INVALID;
    }
    if (transposed_gemm_candidate(step)) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.m, &elements) ||
            !checked_mul(elements, step.n, &elements) ||
            !checked_bytes(elements, element, &bytes)) {
            return QCD_STATUS_INVALID;
        }
        layout->t_offset = used;
        if (bytes > std::numeric_limits<std::size_t>::max() - used) {
            return QCD_STATUS_INVALID;
        }
        used += bytes;
    }
    return checked_align_up(used, kArenaAlignment, &layout->total_bytes)
               ? QCD_STATUS_OK
               : QCD_STATUS_INVALID;
}

/* 单次调用的设备 arena 规划：slot_offsets/slot_bytes 是每个逻辑中间槽在
 * slot arena 中的偏移/字节数；`slot_arena_bytes` 是 slot 区大小；
 * `pack_scratch_bytes` 是所有步骤 pack scratch 的最大需求；`total_bytes` 是
 * 两者（256 字节对齐后）之和。 */
struct ArenaPlan {
    std::vector<std::size_t> slot_offsets;
    std::vector<std::size_t> slot_bytes;
    std::size_t slot_arena_bytes = 0;
    std::size_t pack_scratch_bytes = 0;
    std::size_t total_bytes = 0;
};

/* 区间着色中的物理区间：offset/capacity 和最后使用它的步骤下标。 */
struct PhysicalInterval {
    std::size_t offset = 0;
    std::size_t capacity = 0;
    int last_use = -1;
};

/* 逻辑中间槽按 birth/last-use 做区间着色。一个物理区间只有在旧槽的 last-use
 * 严格早于新槽 birth 时才能复用；这也保证当前步的目的槽绝不与当前步输入别名。
 * 中文算法：
 *   1. 扫描步骤记录每个中间槽的 birth（首次被写）与 last_use（最后一次作为
 *      输入被读）；birth<0 或 last_use<birth 判表非法；
 *   2. 各槽按 (birth, slot 下标) 排序，对每个槽寻找满足 `last_use < birth`
 *      且 `capacity >= bytes` 的物理区间（选最小 capacity 复用，即最佳适配），
 *      否则 256 字节对齐后新开区间；
 *   3. 对每个步骤调用 `pack_scratch_layout` 取最大 pack scratch；
 *   4. 返回总 arena 字节数（slot 区对齐 + pack scratch）。
 * 因执行顺序按 birth 递增，区间复用不会与仍存活输入重叠；runtime 中仍会
 * 再检查 `ranges_overlap` 作为防御。 */
int plan_arena(const Table& table, std::size_t element, ArenaPlan* plan) {
    if (plan == nullptr) {
        return QCD_STATUS_INVALID;
    }
    const std::size_t num_slots = static_cast<std::size_t>(table.num_slots);
    plan->slot_offsets.assign(num_slots, 0);
    plan->slot_bytes.assign(num_slots, 0);
    plan->slot_arena_bytes = 0;
    plan->pack_scratch_bytes = 0;
    plan->total_bytes = 0;

    std::vector<int> birth(num_slots, -1);
    std::vector<int> last_use(num_slots, -1);
    for (std::size_t index = 0; index < table.steps.size(); ++index) {
        const Step& step = table.steps[index];
        if (step.dst_slot >= 0) {
            birth[static_cast<std::size_t>(step.dst_slot)] = static_cast<int>(index);
        }
        if (step.a_slot >= table.num_operands) {
            last_use[static_cast<std::size_t>(step.a_slot - table.num_operands)] =
                static_cast<int>(index);
        }
        if (step.b_slot >= table.num_operands) {
            last_use[static_cast<std::size_t>(step.b_slot - table.num_operands)] =
                static_cast<int>(index);
        }
    }

    std::vector<int> order(num_slots, 0);
    for (std::size_t index = 0; index < num_slots; ++index) {
        order[index] = static_cast<int>(index);
        if (birth[index] < 0 || last_use[index] < birth[index]) {
            return QCD_STATUS_INVALID;
        }
        std::int64_t count = 0;
        if (!product_shape(table.slots[index], &count) ||
            !checked_bytes(count, element, &plan->slot_bytes[index])) {
            return QCD_STATUS_INVALID;
        }
    }
    std::sort(order.begin(), order.end(), [&birth](int left, int right) {
        if (birth[static_cast<std::size_t>(left)] !=
            birth[static_cast<std::size_t>(right)]) {
            return birth[static_cast<std::size_t>(left)] <
                   birth[static_cast<std::size_t>(right)];
        }
        return left < right;
    });

    std::vector<PhysicalInterval> intervals;
    std::size_t used = 0;
    for (int slot : order) {
        const std::size_t index = static_cast<std::size_t>(slot);
        const std::size_t bytes = plan->slot_bytes[index];
        std::size_t best = intervals.size();
        for (std::size_t candidate = 0; candidate < intervals.size(); ++candidate) {
            const PhysicalInterval& interval = intervals[candidate];
            if (interval.last_use >= birth[index] || interval.capacity < bytes) {
                continue;
            }
            if (best == intervals.size() ||
                interval.capacity < intervals[best].capacity) {
                best = candidate;
            }
        }
        if (best != intervals.size()) {
            plan->slot_offsets[index] = intervals[best].offset;
            intervals[best].last_use = last_use[index];
            continue;
        }
        if (!checked_align_up(used, kArenaAlignment, &used)) {
            return QCD_STATUS_INVALID;
        }
        plan->slot_offsets[index] = used;
        if (bytes > std::numeric_limits<std::size_t>::max() - used) {
            return QCD_STATUS_INVALID;
        }
        used += bytes;
        intervals.push_back(PhysicalInterval{plan->slot_offsets[index], bytes,
                                             last_use[index]});
    }
    plan->slot_arena_bytes = used;

    for (const Step& step : table.steps) {
        PackScratchLayout layout;
        const int status = pack_scratch_layout(step, element, &layout);
        if (status != QCD_STATUS_OK) {
            return status;
        }
        plan->pack_scratch_bytes =
            std::max(plan->pack_scratch_bytes, layout.total_bytes);
    }
    if (!checked_align_up(used, kArenaAlignment, &used) ||
        plan->pack_scratch_bytes > std::numeric_limits<std::size_t>::max() - used) {
        return QCD_STATUS_INVALID;
    }
    plan->total_bytes = used + plan->pack_scratch_bytes;
    return QCD_STATUS_OK;
}

const Shape& slot_shape(const Table& table, int slot) {
    if (slot < table.num_operands) {
        return table.operands[static_cast<std::size_t>(slot)];
    }
    return table.slots[static_cast<std::size_t>(slot - table.num_operands)];
}

/* 解析 + 全量校验：任何不合规都返回非 0，绝不半途执行。
 *
 * `force_pack` 是 `mixed` 的转换模式：**外部**操作数（a_slot/b_slot < num_operands）
 * 一律 pack。理由不是布局（恒等轴序本来可以直连 GEMM），而是这一刻必须产出一份
 * 单精度的已搬好布局的副本——pack 本来就要写一遍目标缓冲，把 dtype 转换折进去
 * 等于免掉 Python 侧那一次整块 cast 的读+写。中间槽已经是计算精度，不再 pack。
 *
 * 中文校验清单（与 KUPL 对应实现逐项同口径）：
 *   - 头 8×int32：magic/version/total_bytes==length/num_operands∈[1,4096]/
 *     num_slots∈[0,256]/num_steps∈[1,4096]/out_rank∈[0,32]/dtype 一致且属
 *     0..3（否则 UNSUPPORTED）；total_bytes <= 256 MiB；
 *   - 形状表：操作数、中间槽、输出依次解析，rank<=32、extent>=0；
 *   - 每步：槽位范围合法且 a!=b、dst 仅最后一步可 -1、同一中间槽不可写两次
 *     （返回 UNSUPPORTED）、各 rank 非负且满足
 *     batch_rank+m_rank+k_rank==rank_a、batch_rank+k_rank<=rank_b、
 *     batch_rank+m_rank+n_rank==rank_c；三张轴表必须是各自 [0,rank) 的排列；
 *   - 两侧 batch 轴长相等、K 轴长相等；batch/m/k/n 乘积必须与各轴长逐项
 *     一致；C 轴长由 A 的 batch/M 与 B 的 N 组成，目的形状必须与按 c_axes
 *     重排后的规范结果逐轴相等；
 *   - `pack_*` 仅比较轴序是否恒等（CUDA 侧 GEMM 始终接收连续规范布局，因此
 *     没有 KUPL 的 direct-trans 直通分支）；`force_pack` 强制外部操作数 pack；
 *   - 末尾必须消费完所有字节，否则 INVALID。
 */
int parse_table(const void* data, long long length, int dtype_id, bool force_pack,
                Table* table) {
    if (data == nullptr || table == nullptr || length <= 0 ||
        static_cast<std::uint64_t>(length) > kMaxTableBytes) {
        return QCD_STATUS_INVALID;
    }
    Reader reader(data, static_cast<std::size_t>(length));
    std::int32_t magic = 0;
    std::int32_t version = 0;
    std::int32_t total = 0;
    std::int32_t num_operands = 0;
    std::int32_t num_slots = 0;
    std::int32_t num_steps = 0;
    std::int32_t out_rank = 0;
    std::int32_t table_dtype = 0;
    if (!reader.read_i32(&magic) || !reader.read_i32(&version) || !reader.read_i32(&total) ||
        !reader.read_i32(&num_operands) || !reader.read_i32(&num_slots) ||
        !reader.read_i32(&num_steps) || !reader.read_i32(&out_rank) ||
        !reader.read_i32(&table_dtype)) {
        return QCD_STATUS_INVALID;
    }
    if (magic != QCD_CUDA_DEDICATED_MAGIC || version != QCD_CUDA_DEDICATED_VERSION ||
        total <= 0 || static_cast<std::uint64_t>(total) != static_cast<std::uint64_t>(length)) {
        return QCD_STATUS_INVALID;
    }
    if (table_dtype != dtype_id) {
        return QCD_STATUS_INVALID;
    }
    if (table_dtype != QCD_DTYPE_FLOAT32 && table_dtype != QCD_DTYPE_FLOAT64 &&
        table_dtype != QCD_DTYPE_COMPLEX64 && table_dtype != QCD_DTYPE_COMPLEX128) {
        /* 只有这四种 IEEE 精度有数值路径：其它 dtype 明确报「不支持」。 */
        return QCD_CUDA_DEDICATED_UNSUPPORTED;
    }
    if (num_operands < 1 || num_operands > kMaxOperands || num_slots < 0 ||
        num_slots > kMaxSlots || num_steps < 1 || num_steps > kMaxSteps || out_rank < 0 ||
        out_rank > kMaxRank) {
        return QCD_CUDA_DEDICATED_UNSUPPORTED;
    }

    table->num_operands = num_operands;
    table->num_slots = num_slots;
    table->out_rank = out_rank;
    table->dtype_id = table_dtype;
    table->operands.assign(static_cast<std::size_t>(num_operands), Shape{});
    table->slots.assign(static_cast<std::size_t>(num_slots), Shape{});
    table->output = Shape{};
    for (int index = 0; index < num_operands; ++index) {
        if (!read_shape(&reader, &table->operands[static_cast<std::size_t>(index)])) {
            return QCD_STATUS_INVALID;
        }
    }
    for (int index = 0; index < num_slots; ++index) {
        if (!read_shape(&reader, &table->slots[static_cast<std::size_t>(index)])) {
            return QCD_STATUS_INVALID;
        }
    }
    if (!read_shape(&reader, &table->output) || table->output.rank != out_rank) {
        return QCD_STATUS_INVALID;
    }

    table->steps.assign(static_cast<std::size_t>(num_steps), Step{});
    std::vector<char> written(static_cast<std::size_t>(num_slots), 0);
    const int total_slots = num_operands + num_slots;
    for (int index = 0; index < num_steps; ++index) {
        Step& step = table->steps[static_cast<std::size_t>(index)];
        std::int32_t a_slot = 0;
        std::int32_t b_slot = 0;
        std::int32_t dst_slot = 0;
        std::int32_t rank_a = 0;
        std::int32_t rank_b = 0;
        std::int32_t rank_c = 0;
        std::int32_t batch_rank = 0;
        std::int32_t m_rank = 0;
        std::int32_t k_rank = 0;
        if (!reader.read_i32(&a_slot) || !reader.read_i32(&b_slot) ||
            !reader.read_i32(&dst_slot) || !reader.read_i32(&rank_a) ||
            !reader.read_i32(&rank_b) || !reader.read_i32(&rank_c) ||
            !reader.read_i32(&batch_rank) || !reader.read_i32(&m_rank) ||
            !reader.read_i32(&k_rank)) {
            return QCD_STATUS_INVALID;
        }
        std::int64_t batch = 0;
        std::int64_t m = 0;
        std::int64_t n = 0;
        std::int64_t k = 0;
        if (!reader.read_i64(&batch) || !reader.read_i64(&m) || !reader.read_i64(&n) ||
            !reader.read_i64(&k)) {
            return QCD_STATUS_INVALID;
        }
        if (a_slot < 0 || a_slot >= total_slots || b_slot < 0 || b_slot >= total_slots ||
            a_slot == b_slot) {
            return QCD_STATUS_INVALID;
        }
        if (dst_slot < -1 || dst_slot >= num_slots) {
            return QCD_STATUS_INVALID;
        }
        if (dst_slot == -1 && index + 1 != num_steps) {
            /* 只有最后一步可以写最终输出。 */
            return QCD_STATUS_INVALID;
        }
        if (dst_slot >= 0 && written[static_cast<std::size_t>(dst_slot)] != 0) {
            return QCD_CUDA_DEDICATED_UNSUPPORTED;
        }
        if (rank_a < 0 || rank_a > kMaxRank || rank_b < 0 || rank_b > kMaxRank ||
            rank_c < 0 || rank_c > kMaxRank || batch_rank < 0 || m_rank < 0 || k_rank < 0) {
            return QCD_STATUS_INVALID;
        }
        if (batch_rank + m_rank + k_rank != rank_a || batch_rank + k_rank > rank_b) {
            return QCD_STATUS_INVALID;
        }
        const int n_rank = rank_b - batch_rank - k_rank;
        if (batch_rank + m_rank + n_rank != rank_c || batch < 0 || m < 0 || n < 0 || k < 0) {
            return QCD_STATUS_INVALID;
        }

        step.a_slot = a_slot;
        step.b_slot = b_slot;
        step.dst_slot = dst_slot;
        step.rank_a = rank_a;
        step.rank_b = rank_b;
        step.rank_c = rank_c;
        step.batch_rank = batch_rank;
        step.m_rank = m_rank;
        step.k_rank = k_rank;
        step.batch = batch;
        step.m = m;
        step.n = n;
        step.k = k;

        std::int32_t a_axes[kMaxRank] = {};
        std::int32_t b_axes[kMaxRank] = {};
        std::int32_t c_axes[kMaxRank] = {};
        for (int axis = 0; axis < rank_a; ++axis) {
            if (!reader.read_i32(&a_axes[axis])) {
                return QCD_STATUS_INVALID;
            }
        }
        for (int axis = 0; axis < rank_b; ++axis) {
            if (!reader.read_i32(&b_axes[axis])) {
                return QCD_STATUS_INVALID;
            }
        }
        for (int axis = 0; axis < rank_c; ++axis) {
            if (!reader.read_i32(&c_axes[axis])) {
                return QCD_STATUS_INVALID;
            }
        }
        if (!is_permutation(a_axes, rank_a) || !is_permutation(b_axes, rank_b) ||
            !is_permutation(c_axes, rank_c)) {
            return QCD_STATUS_INVALID;
        }

        const Shape& left = slot_shape(*table, a_slot);
        const Shape& right = slot_shape(*table, b_slot);
        if (left.rank != rank_a || right.rank != rank_b) {
            return QCD_STATUS_INVALID;
        }
        std::int64_t left_strides[kMaxRank] = {};
        std::int64_t right_strides[kMaxRank] = {};
        if (!shape_strides(left, left_strides) || !shape_strides(right, right_strides)) {
            return QCD_STATUS_INVALID;
        }

        /* 两侧规范序的轴长与源步长；batch/K 两组必须在 A、B 之间逐项相等。 */
        step.pack_a = false;
        step.pack_b = false;
        for (int axis = 0; axis < rank_a; ++axis) {
            step.a_extent[axis] = left.extents[a_axes[axis]];
            step.a_source_steps[axis] = left_strides[a_axes[axis]];
            if (a_axes[axis] != axis) {
                step.pack_a = true;
            }
        }
        for (int axis = 0; axis < rank_b; ++axis) {
            step.b_extent[axis] = right.extents[b_axes[axis]];
            step.b_source_steps[axis] = right_strides[b_axes[axis]];
            if (b_axes[axis] != axis) {
                step.pack_b = true;
            }
        }
        /* 转换模式下外部操作数必须过 pack（见 parse_table 的 force_pack 注释）；
         * 中间槽已按计算精度产出，恒等轴序照旧直连。 */
        if (force_pack) {
            if (a_slot < table->num_operands) {
                step.pack_a = true;
            }
            if (b_slot < table->num_operands) {
                step.pack_b = true;
            }
        }
        for (int axis = 0; axis < batch_rank; ++axis) {
            if (step.a_extent[axis] != step.b_extent[axis]) {
                return QCD_STATUS_INVALID;
            }
        }
        for (int axis = 0; axis < k_rank; ++axis) {
            if (step.a_extent[batch_rank + m_rank + axis] !=
                step.b_extent[batch_rank + axis]) {
                return QCD_STATUS_INVALID;
            }
        }
        std::int64_t product = 0;
        if (!product_range(step.a_extent, 0, batch_rank, &product) || product != batch ||
            !product_range(step.a_extent, batch_rank, batch_rank + m_rank, &product) ||
            product != m ||
            !product_range(step.a_extent, batch_rank + m_rank,
                           batch_rank + m_rank + k_rank, &product) ||
            product != k ||
            !product_range(step.b_extent, batch_rank + k_rank, rank_b, &product) ||
            product != n) {
            return QCD_STATUS_INVALID;
        }

        /* C 的规范序 = [batch..., M..., N...]；c_axes[p] 是结果物理轴 p 在其中的位置。 */
        for (int axis = 0; axis < batch_rank; ++axis) {
            step.c_extent[axis] = step.a_extent[axis];
        }
        for (int axis = 0; axis < m_rank; ++axis) {
            step.c_extent[batch_rank + axis] = step.a_extent[batch_rank + axis];
        }
        for (int axis = 0; axis < n_rank; ++axis) {
            step.c_extent[batch_rank + m_rank + axis] =
                step.b_extent[batch_rank + k_rank + axis];
        }
        std::int64_t canonical_steps[kMaxRank] = {};
        if (!suffix_steps(step.c_extent, rank_c, canonical_steps)) {
            return QCD_STATUS_INVALID;
        }
        const Shape& destination = dst_slot >= 0
                                       ? table->slots[static_cast<std::size_t>(dst_slot)]
                                       : table->output;
        if (destination.rank != rank_c) {
            return QCD_STATUS_INVALID;
        }
        step.pack_c = false;
        for (int axis = 0; axis < rank_c; ++axis) {
            const int position = c_axes[axis];
            if (step.c_extent[position] != destination.extents[axis]) {
                return QCD_STATUS_INVALID;
            }
            step.c_source_steps[axis] = canonical_steps[position];
            step.c_destination_extents[axis] = destination.extents[axis];
            if (position != axis) {
                step.pack_c = true;
            }
        }
        if (dst_slot >= 0) {
            written[static_cast<std::size_t>(dst_slot)] = 1;
        }
    }
    if (reader.position() != reader.bytes()) {
        /* 尾随字节：保守拒绝，避免格式版本错配被静默接受。 */
        return QCD_STATUS_INVALID;
    }
    return QCD_STATUS_OK;
}

/* ------------------------------------------------------------------ 设备块池 */

struct PoolBlock {
    void* data;
    std::size_t bytes;
};

/* 与 `apply_contract.cu` 的 CudaWorkspace / KUPL 侧 BlockPool 同策略：最佳适配、
 * 只在块大小落在 [bytes, 2*bytes] 时复用，小于 1 MiB 的块直接释放。 */
class DeviceBlockPool {
  public:
    DeviceBlockPool() = default;
    DeviceBlockPool(const DeviceBlockPool&) = delete;
    DeviceBlockPool& operator=(const DeviceBlockPool&) = delete;

    ~DeviceBlockPool() {
        std::lock_guard<std::mutex> guard(mutex_);
        for (const PoolBlock& block : blocks_) {
            cudaFree(block.data);
        }
        blocks_.clear();
        cached_ = 0;
    }

    int acquire(std::size_t bytes, void** data, std::size_t* capacity) {
        *data = nullptr;
        *capacity = bytes;
        if (bytes == 0) {
            return QCD_STATUS_OK;
        }
        {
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
                const PoolBlock block = blocks_[best];
                blocks_[best] = blocks_.back();
                blocks_.pop_back();
                cached_ -= block.bytes;
                if (trace_enabled()) {
                    std::fprintf(stderr,
                                 "[cuda-dedicated] pool acquire bytes=%zu action=reuse "
                                 "capacity=%zu cached=%zu\n",
                                 bytes, block.bytes, cached_);
                }
                *data = block.data;
                *capacity = block.bytes;
                return QCD_STATUS_OK;
            }
        }
        void* allocated = nullptr;
        const cudaError_t error = cudaMalloc(&allocated, bytes);
        if (error != cudaSuccess) {
            return error == cudaErrorMemoryAllocation ? QCD_STATUS_MEMORY
                                                      : QCD_STATUS_INTERNAL;
        }
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] pool acquire bytes=%zu action=alloc\n",
                         bytes);
        }
        *data = allocated;
        *capacity = bytes;
        return QCD_STATUS_OK;
    }

    void release(void* data, std::size_t bytes) noexcept {
        if (data == nullptr || bytes == 0) {
            return;
        }
        const std::size_t limit = device_pool_limit();
        std::lock_guard<std::mutex> guard(mutex_);
        if (bytes >= kMinPooledBytes && bytes <= limit && cached_ <= limit - bytes) {
            blocks_.push_back(PoolBlock{data, bytes});
            cached_ += bytes;
            if (trace_enabled()) {
                std::fprintf(stderr,
                             "[cuda-dedicated] pool release bytes=%zu action=cache "
                             "cached=%zu limit=%zu\n",
                             bytes, cached_, limit);
            }
            return;
        }
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] pool release bytes=%zu action=free "
                         "cached=%zu limit=%zu\n",
                         bytes, cached_, limit);
        }
        cudaFree(data);
    }

  private:
    std::mutex mutex_;
    std::vector<PoolBlock> blocks_;
    std::size_t cached_ = 0;
};

DeviceBlockPool& device_pool() {
    static DeviceBlockPool pool;
    return pool;
}

/* 一次调用独占一块 arena：中间槽与 pack 缓冲按 256 字节对齐切分，退出时整块归还
 * 池子（容量落在 [bytes, 2*bytes] 的下一次调用直接复用，不再 cudaMalloc）。 */
/* 调用级 arena 句柄：从 `device_pool()` 借整块显存，析构归还；提供
 * 基址+偏移的 `at()`。一次固定步表调用只构造一个，所有中间槽与 pack
 * scratch 都在其内部切分，步内不调用 cudaMalloc。 */
class CallArena {
  public:
    CallArena() = default;
    CallArena(const CallArena&) = delete;
    CallArena& operator=(const CallArena&) = delete;

    ~CallArena() { release(); }

    int allocate(std::size_t bytes) {
        release();
        if (bytes == 0) {
            return QCD_STATUS_OK;
        }
        return device_pool().acquire(bytes, &data_, &capacity_);
    }

    void* at(std::size_t offset) const {
        return static_cast<std::uint8_t*>(data_) + offset;
    }

  private:
    void release() noexcept {
        if (data_ != nullptr) {
            device_pool().release(data_, capacity_);
            data_ = nullptr;
            capacity_ = 0;
        }
    }

    void* data_ = nullptr;
    std::size_t capacity_ = 0;
};

/* ------------------------------------------------------------------ 归约分支 */

/* 归约分支的累加精度：与 KUPL 侧 `Accumulator<T>` 逐项同口径 —— 单精度升到双精度
 * （复数同档：cuFloatComplex → cuDoubleComplex），双精度保持原位。
 *
 * 为什么要升档：M/N/K 任一为 1 时该步是纯缩放/广播归约，cuBLAS 会绕开分块内核直接
 * 走 gemv。gemv 在 32F 计算下按 float 累加，长链（k 大）上新引入的舍入显著劣于
 * cublasSgemm 的分块累加；KUPL 侧实测同一现象为 2.97e-04 vs 3.95e-05（差 7.5 倍）。
 * 这里把累加器统一提到双精度再舍入回存储精度，两边口径一致。 */
template <typename T>
struct AccumTraits;

template <>
struct AccumTraits<float> {
    using accum = double;
};

template <>
struct AccumTraits<double> {
    using accum = double;
};

template <>
struct AccumTraits<cuFloatComplex> {
    using accum = cuDoubleComplex;
};

template <>
struct AccumTraits<cuDoubleComplex> {
    using accum = cuDoubleComplex;
};

__device__ inline double to_accum(float value) { return static_cast<double>(value); }
__device__ inline double to_accum(double value) { return value; }

__device__ inline cuDoubleComplex to_accum(cuFloatComplex value) {
    return make_cuDoubleComplex(static_cast<double>(value.x), static_cast<double>(value.y));
}

__device__ inline cuDoubleComplex to_accum(cuDoubleComplex value) { return value; }

__device__ inline double zero_accum(double) { return 0.0; }
__device__ inline cuDoubleComplex zero_accum(cuDoubleComplex) {
    return make_cuDoubleComplex(0.0, 0.0);
}

/* 归约累加：实数与复数各一个重载，避免依赖 cuComplex 的 + / * 运算符重载差异。 */
__device__ inline double accum_add(double left, double right) { return left + right; }
__device__ inline cuDoubleComplex accum_add(cuDoubleComplex left, cuDoubleComplex right) {
    return make_cuDoubleComplex(left.x + right.x, left.y + right.y);
}

__device__ inline double accum_mul(double left, double right) { return left * right; }
__device__ inline cuDoubleComplex accum_mul(cuDoubleComplex left, cuDoubleComplex right) {
    return make_cuDoubleComplex(left.x * right.x - left.y * right.y,
                               left.x * right.y + left.y * right.x);
}

__device__ inline void from_accum(double value, float* destination) {
    *destination = static_cast<float>(value);
}

__device__ inline void from_accum(double value, double* destination) { *destination = value; }

__device__ inline void from_accum(cuDoubleComplex value, cuFloatComplex* destination) {
    *destination = make_cuFloatComplex(static_cast<float>(value.x),
                                       static_cast<float>(value.y));
}

__device__ inline void from_accum(cuDoubleComplex value, cuDoubleComplex* destination) {
    *destination = value;
}

/* K == 1 的缩放**不升档**：该步没有归约链，按存储精度乘一次即可，与 KUPL 侧
 * `target[column] = scale * right[column]` 逐位同口径。 */
__device__ inline float type_mul(float left, float right) { return left * right; }
__device__ inline double type_mul(double left, double right) { return left * right; }
__device__ inline cuFloatComplex type_mul(cuFloatComplex left, cuFloatComplex right) {
    return make_cuFloatComplex(left.x * right.x - left.y * right.y,
                               left.x * right.y + left.y * right.x);
}
__device__ inline cuDoubleComplex type_mul(cuDoubleComplex left, cuDoubleComplex right) {
    return make_cuDoubleComplex(left.x * right.x - left.y * right.y,
                                left.x * right.y + left.y * right.x);
}

constexpr int kReduceThreads = 128;

/* 归约 kernel 的网格计算：每 block 128 线程，按元素数向上取整并对 gridDim.x
 * 截断到 65535（CUDA grid 上限），kernel 内部自行 grid-stride 处理剩余。 */
int reduce_blocks(std::int64_t elements) {
    const std::int64_t blocks = (elements + kReduceThreads - 1) / kReduceThreads;
    return static_cast<int>(std::min<std::int64_t>(blocks, 65535));
}

/* K == 1：纯缩放 C[b][m][n] = A[b][m] * B[b][n]（无归约，不进 BLAS）。
 * `plane` = m*n 由宿主侧算好传入，kernel 内不做可能溢出的乘法。 */
template <typename T>
__global__ void scale_k1_kernel(const T* a, const T* b, T* c, std::int64_t total,
                                std::int64_t m, std::int64_t n) {
    const std::int64_t plane = m * n;
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const std::int64_t group = index / plane;
        const std::int64_t rest = index - group * plane;
        const std::int64_t row = rest / n;
        const std::int64_t column = rest - row * n;
        c[index] = type_mul(a[group * m + row], b[group * n + column]);
    }
}

/* N == 1：C[b][m] = Σ_k A[b][m][k] · B[b][k]，**双精度累加**（见 AccumTraits）。 */
template <typename T>
__global__ void reduce_n1_kernel(const T* a, const T* b, T* c, std::int64_t total,
                                 std::int64_t m, std::int64_t k) {
    using Accum = typename AccumTraits<T>::accum;
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const std::int64_t group = index / m;
        const std::int64_t row = index - group * m;
        const T* left = a + (group * m + row) * k;
        const T* right = b + group * k;
        Accum total_value = zero_accum(Accum{});
        for (std::int64_t inner = 0; inner < k; ++inner) {
            total_value = accum_add(
                total_value,
                accum_mul(to_accum(left[inner]), to_accum(right[inner])));
        }
        from_accum(total_value, c + index);
    }
}

/* N == 1 的并行归约版：一个 block 负责一个输出（`elements` 个输出 → `elements` 个
 * block），block 内 256 线程把 k 维分段累加再共享内存树归约。旧版每输出只给 1 个
 * 线程串行扫 k：step 7（48 输出 × k=10000）实测 1.66 ms，纯粹是单线程延迟受限。 */
template <typename T>
__global__ void reduce_n1_block_kernel(const T* a, const T* b, T* c,
                                       std::int64_t m, std::int64_t k) {
    using Accum = typename AccumTraits<T>::accum;
    constexpr int kBlockThreads = 256;
    __shared__ Accum partial[kBlockThreads];
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x);
    const std::int64_t group = index / m;
    const std::int64_t row = index - group * m;
    const T* left = a + (group * m + row) * k;
    const T* right = b + group * k;
    Accum total = zero_accum(Accum{});
    for (std::int64_t inner = threadIdx.x; inner < k; inner += kBlockThreads) {
        total = accum_add(total,
                          accum_mul(to_accum(left[inner]), to_accum(right[inner])));
    }
    partial[threadIdx.x] = total;
    __syncthreads();
    for (int stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] =
                accum_add(partial[threadIdx.x], partial[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        from_accum(partial[0], c + index);
    }
}

/* M == 1：C[b][n] = Σ_k A[b][k] · B[b][k][n]，同样双精度累加。 */
template <typename T>
__global__ void reduce_m1_kernel(const T* a, const T* b, T* c, std::int64_t total,
                                 std::int64_t n, std::int64_t k) {
    using Accum = typename AccumTraits<T>::accum;
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total; index += stride) {
        const std::int64_t group = index / n;
        const std::int64_t column = index - group * n;
        const T* left = a + group * k;
        const T* right = b + group * k * n;
        Accum total_value = zero_accum(Accum{});
        for (std::int64_t inner = 0; inner < k; ++inner) {
            total_value = accum_add(
                total_value,
                accum_mul(to_accum(left[inner]),
                          to_accum(right[inner * n + column])));
        }
        from_accum(total_value, c + index);
    }
}

/* kernel launch 错误映射（`cudaGetLastError`）：成功 0、内存不足 2、其它 3。 */
int map_launch(cudaError_t error) {
    return error == cudaSuccess
               ? QCD_STATUS_OK
               : (error == cudaErrorMemoryAllocation ? QCD_STATUS_MEMORY
                                                     : QCD_STATUS_INTERNAL);
}

/* 小 M/K、大 N 的 GEMM 快路径：grid=(ceil(n/256), batch)，每线程负责一列
 * n 与 batch；把左侧 m×k 小块（m<=8,k<=8）读入局部累加，复用右侧列向量，
 * 避免 cuBLAS 对极小内维的 kernel 启动/调度开销。累加器提升到双精度
 * （AccumTraits），输出舍入回 T；要求 m<=8/k<=8/n>=128/batch<=65535。 */
template <typename T>
__global__ void small_outer_kernel(const T* left, const T* right, T* result,
                                   int m, int n, int k) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= n) {
        return;
    }
    const std::int64_t group = blockIdx.y;
    left += group * static_cast<std::int64_t>(m) * k;
    right += group * static_cast<std::int64_t>(k) * n;
    result += group * static_cast<std::int64_t>(m) * n;

    using Accum = typename AccumTraits<T>::accum;
    Accum totals[8];
    for (int row = 0; row < m; ++row) {
        totals[row] = zero_accum(Accum{});
    }
    for (int inner = 0; inner < k; ++inner) {
        const Accum scale = to_accum(right[inner * n + column]);
        for (int row = 0; row < m; ++row) {
            totals[row] = accum_add(
                totals[row],
                accum_mul(to_accum(left[row * k + inner]), scale));
        }
    }
    for (int row = 0; row < m; ++row) {
        from_accum(totals[row], &result[row * n + column]);
    }
}

/* ------------------------------------------------------------------ BLAS 能力 */

/* dtype 白名单必须与**运行期**的 cuBLAS 能力一致：精简版 BLAS（某些容器镜像只保留
 * Sgemm/Dgemm）上没有 Cgemm/Zgemm 时，本入口必须把对应 dtype 判为不可执行并返回
 * QCD_CUDA_DEDICATED_UNSUPPORTED，让上层回落通用路径（fail open），而不是在
 * GEMM 调用点炸掉、也不是把复数降成实数算。
 *
 * 探测用 dlsym(RTLD_DEFAULT)：本 TU 已硬链 -lcublas，正常部署一律命中；探测的价值
 * 在于把"符号是否齐备"变成**数据**，而不是让缺符号在第一次调用时才暴露。
 * 每个 dtype 都要求 base 与 StridedBatched 两种变体齐备 —— 执行器在 batch>1 时
 * 只走后者，缺它就等于该 dtype 的完整路径不存在。
 *
 * `PYQCD_EINSUM_CUBLAS_LIB` 指向一份显式库时，探测只看那**一个**句柄：与 KUPL 侧
 * `load_cblas` 的 `PYQCD_EINSUM_CBLAS_LIB` 是同一条约定、同一个用途 —— 真实 cuBLAS
 * 四个 dtype 全齐备，没有这个入口就无法构造"缺符号"的反例，回落路径只能靠读代码
 * 断言。取值为空或打不开时退回 RTLD_DEFAULT，正常部署行为不变。 */
void* gemm_symbol_scope() {
    static void* const scope = []() -> void* {
        const char* requested = std::getenv("PYQCD_EINSUM_CUBLAS_LIB");
        if (requested != nullptr && requested[0] != '\0') {
            if (void* handle = dlopen(requested, RTLD_NOW | RTLD_LOCAL)) {
                return handle;
            }
        }
        return RTLD_DEFAULT;
    }();
    return scope;
}

template <typename Function>
bool bind_gemm_symbol(const char* name, Function* function) {
    void* symbol = dlsym(gemm_symbol_scope(), name);
    if (symbol == nullptr) {
        *function = nullptr;
        return false;
    }
    static_assert(sizeof(Function) == sizeof(symbol), "function pointer size mismatch");
    std::memcpy(function, &symbol, sizeof(Function));
    return true;
}

struct GemmSymbols {
    bool float32 = false;
    bool float64 = false;
    bool complex64 = false;
    bool complex128 = false;
};

/* 探测只依赖符号表，不需要设备，因此可以安全地在无卡构建机上查询（全 false）。 */
/* 探测一次并缓存（C++11 局部静态）：每个 dtype 都要求其 `cublas*gemm` 与
 * `cublas*StridedBatched` 两个符号同时存在；否则该 dtype 不可执行。探测
 * 不调用 CUDA runtime、不创建设备上下文，因此无卡/无驱动环境也安全返回
 * 全 false（不会因缺符号让 `qcd_cuda_dedicated_dtypes` 崩溃）。 */
const GemmSymbols& gemm_symbols() {
    static const GemmSymbols symbols = [] {
        GemmSymbols found;
        decltype(&cublasSgemm) sgemm = nullptr;
        decltype(&cublasDgemm) dgemm = nullptr;
        decltype(&cublasCgemm) cgemm = nullptr;
        decltype(&cublasZgemm) zgemm = nullptr;
        decltype(&cublasSgemmStridedBatched) sgemm_batched = nullptr;
        decltype(&cublasDgemmStridedBatched) dgemm_batched = nullptr;
        decltype(&cublasCgemmStridedBatched) cgemm_batched = nullptr;
        decltype(&cublasZgemmStridedBatched) zgemm_batched = nullptr;
        found.float32 = bind_gemm_symbol("cublasSgemm", &sgemm) &&
                        bind_gemm_symbol("cublasSgemmStridedBatched", &sgemm_batched);
        found.float64 = bind_gemm_symbol("cublasDgemm", &dgemm) &&
                        bind_gemm_symbol("cublasDgemmStridedBatched", &dgemm_batched);
        found.complex64 = bind_gemm_symbol("cublasCgemm", &cgemm) &&
                          bind_gemm_symbol("cublasCgemmStridedBatched", &cgemm_batched);
        found.complex128 = bind_gemm_symbol("cublasZgemm", &zgemm) &&
                           bind_gemm_symbol("cublasZgemmStridedBatched", &zgemm_batched);
        return found;
    }();
    return symbols;
}

bool gemm_available(int dtype_id) {
    const GemmSymbols& symbols = gemm_symbols();
    switch (dtype_id) {
        case QCD_DTYPE_FLOAT32:
            return symbols.float32;
        case QCD_DTYPE_FLOAT64:
            return symbols.float64;
        case QCD_DTYPE_COMPLEX64:
            return symbols.complex64;
        case QCD_DTYPE_COMPLEX128:
            return symbols.complex128;
        default:
            return false;
    }
}

/* bit(dtype_id) 置位 = 该 dtype 有完整数值路径；Python 侧据此裁剪 dtype 白名单。 */
int dtype_mask() {
    int mask = 0;
    for (int dtype_id = 0; dtype_id <= 3; ++dtype_id) {
        if (gemm_available(dtype_id)) {
            mask |= 1 << dtype_id;
        }
    }
    return mask;
}

/* ------------------------------------------------------------------ cuBLAS */

int map_cublas(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return QCD_STATUS_OK;
    }
    return status == CUBLAS_STATUS_ALLOC_FAILED ? QCD_STATUS_MEMORY : QCD_STATUS_INTERNAL;
}

/* 固定步表调用共享的 cuBLAS 句柄与串行化互斥量：同一进程的 dedicated_apply
 * 调用在 `state.mutex` 下串行（arena 池本身另有互斥量）；句柄按当前设备缓存，
 * 设备变化时销毁重建；销毁在静态析构时发生。PointerMode 固定为 HOST
 * （alpha/beta 是主机标量）。 */
struct HandleState {
    std::mutex mutex;                 /* 串行化整次调用（arena/句柄共用） */
    cublasHandle_t handle = nullptr;
    int device = -1;

    ~HandleState() {
        if (handle != nullptr) {
            cublasDestroy(handle);
        }
    }
};

HandleState& handle_state() {
    static HandleState state;
    return state;
}

int ensure_handle(HandleState* state) {
    int device = -1;
    const cudaError_t device_error = cudaGetDevice(&device);
    if (device_error != cudaSuccess) {
        return device_error == cudaErrorMemoryAllocation ? QCD_STATUS_MEMORY
                                                         : QCD_STATUS_INTERNAL;
    }
    if (state->handle != nullptr && state->device == device) {
        return QCD_STATUS_OK;
    }
    if (state->handle != nullptr) {
        cublasDestroy(state->handle);
        state->handle = nullptr;
    }
    cublasStatus_t status = cublasCreate(&state->handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        state->handle = nullptr;
        state->device = -1;
        return map_cublas(status);
    }
    status = cublasSetPointerMode(state->handle, CUBLAS_POINTER_MODE_HOST);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cublasDestroy(state->handle);
        state->handle = nullptr;
        state->device = -1;
        return map_cublas(status);
    }
    state->device = device;
    return QCD_STATUS_OK;
}

/* 精度契约：float32 只进 cublasSgemm（32F 计算），float64 只进 cublasDgemm
 * （64F 计算），两条路径互不相通；batch > 1 用同名 *StridedBatched 变体。
 *
 * 行主序 → cuBLAS（列主序）的换法：与本文件的 `qcd_cuda_batched_gemm` 同一条恒等式
 *
 *     C_rm(m×n) = A_rm(m×k) · B_rm(k×n)
 *  ⇔  C^T_col(n×m) = B^T_col(n×k) · A^T_col(k×m)
 *
 * 即把两侧操作数**对调**、m/n 对调，三个缓冲都按同一个基地址直传。这样
 * leading dimension 恰好等于各矩阵的行数（B_rm 当 n×k 用 → lda = n；
 * A_rm 当 k×m 用 → ldb = k；C_rm 当 n×m 用 → ldc = n），全部满足 cuBLAS 的
 * 校验。直接按「A 当 m×k、ldb = n」下发在 n < k 时会被 cuBLAS 以
 * "parameter 10 had an illegal value"（ldb < k）拒绝，这是本文件最初的坑。 */
template <typename T>
struct GemmDispatch;

template <>
struct GemmDispatch<float> {
    static int run(cublasHandle_t handle, std::int64_t batch, std::int64_t m, std::int64_t n,
                   std::int64_t k, const float* a, const float* b, float* c) {
        const float alpha = 1.0F;
        const float beta = 0.0F;
        const int rows = static_cast<int>(n);
        const int cols = static_cast<int>(m);
        const int inner = static_cast<int>(k);
        const int leading_b = static_cast<int>(n);
        const int leading_a = static_cast<int>(k);
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] sgemm batch=%lld C^T=%dx%d k=%d "
                         "lda=%d ldb=%d ldc=%d A=%p B=%p C=%p\n",
                         static_cast<long long>(batch), rows, cols, inner, leading_b,
                         leading_a, leading_b, static_cast<const void*>(b),
                         static_cast<const void*>(a), static_cast<void*>(c));
        }
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b,
                                 leading_b, a, leading_a, &beta, c, leading_b);
        } else if (batch > 1) {
            const long long stride_a = static_cast<long long>(m) * k;
            const long long stride_b = static_cast<long long>(k) * n;
            const long long stride_c = static_cast<long long>(m) * n;
            status = cublasSgemmStridedBatched(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b, leading_b,
                stride_b, a, leading_a, stride_a, &beta, c, leading_b, stride_c,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
};

template <>
struct GemmDispatch<double> {
    static int run(cublasHandle_t handle, std::int64_t batch, std::int64_t m, std::int64_t n,
                   std::int64_t k, const double* a, const double* b, double* c) {
        const double alpha = 1.0;
        const double beta = 0.0;
        const int rows = static_cast<int>(n);
        const int cols = static_cast<int>(m);
        const int inner = static_cast<int>(k);
        const int leading_b = static_cast<int>(n);
        const int leading_a = static_cast<int>(k);
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b,
                                 leading_b, a, leading_a, &beta, c, leading_b);
        } else if (batch > 1) {
            const long long stride_a = static_cast<long long>(m) * k;
            const long long stride_b = static_cast<long long>(k) * n;
            const long long stride_c = static_cast<long long>(m) * n;
            status = cublasDgemmStridedBatched(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b, leading_b,
                stride_b, a, leading_a, stride_a, &beta, c, leading_b, stride_c,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
};

/* 复数两档：与实数版共用同一套「行主序 → 列主序」换法（两侧操作数对调、m/n
 * 对调、三个缓冲同基地址直传），alpha/beta 指向本精度的复常量。乘法是普通复数
 * 乘法（不做共轭）——einsum 的语义就是矩阵乘。 */
template <>
struct GemmDispatch<cuFloatComplex> {
    static int run(cublasHandle_t handle, std::int64_t batch, std::int64_t m, std::int64_t n,
                   std::int64_t k, const cuFloatComplex* a, const cuFloatComplex* b,
                   cuFloatComplex* c) {
        const cuFloatComplex alpha = make_cuFloatComplex(1.0F, 0.0F);
        const cuFloatComplex beta = make_cuFloatComplex(0.0F, 0.0F);
        const int rows = static_cast<int>(n);
        const int cols = static_cast<int>(m);
        const int inner = static_cast<int>(k);
        const int leading_b = static_cast<int>(n);
        const int leading_a = static_cast<int>(k);
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasCgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b,
                                 leading_b, a, leading_a, &beta, c, leading_b);
        } else if (batch > 1) {
            const long long stride_a = static_cast<long long>(m) * k;
            const long long stride_b = static_cast<long long>(k) * n;
            const long long stride_c = static_cast<long long>(m) * n;
            status = cublasCgemmStridedBatched(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b, leading_b,
                stride_b, a, leading_a, stride_a, &beta, c, leading_b, stride_c,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
    /* TT：row-major A[M,K]·B[K,N] 的转置输出（写入 temp，布局 [B,N,M]）。
     * 对细长归约（K 大、输出小）实测 rocBLAS 的 TT 内核比 N,N 快 ~1.5×
     * （9.35→6.16 ms），调用方随后用 transpose_cm_kernel 转回 [B,M,N]。 */
    static int run_transposed(cublasHandle_t handle, std::int64_t batch, std::int64_t m,
                              std::int64_t n, std::int64_t k, const cuFloatComplex* a,
                              const cuFloatComplex* b, cuFloatComplex* temp) {
        const cuFloatComplex alpha = make_cuFloatComplex(1.0F, 0.0F);
        const cuFloatComplex beta = make_cuFloatComplex(0.0F, 0.0F);
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasCgemm(
                handle, CUBLAS_OP_T, CUBLAS_OP_T, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), &alpha, a,
                static_cast<int>(k), b, static_cast<int>(n), &beta, temp,
                static_cast<int>(m));
        } else if (batch > 1) {
            status = cublasCgemmStridedBatched(
                handle, CUBLAS_OP_T, CUBLAS_OP_T, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), &alpha, a,
                static_cast<int>(k), static_cast<long long>(m) * k, b,
                static_cast<int>(n), static_cast<long long>(k) * n, &beta, temp,
                static_cast<int>(m), static_cast<long long>(m) * n,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
};

template <>
struct GemmDispatch<cuDoubleComplex> {
    static int run(cublasHandle_t handle, std::int64_t batch, std::int64_t m, std::int64_t n,
                   std::int64_t k, const cuDoubleComplex* a, const cuDoubleComplex* b,
                   cuDoubleComplex* c) {
        const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
        const int rows = static_cast<int>(n);
        const int cols = static_cast<int>(m);
        const int inner = static_cast<int>(k);
        const int leading_b = static_cast<int>(n);
        const int leading_a = static_cast<int>(k);
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b,
                                 leading_b, a, leading_a, &beta, c, leading_b);
        } else if (batch > 1) {
            const long long stride_a = static_cast<long long>(m) * k;
            const long long stride_b = static_cast<long long>(k) * n;
            const long long stride_c = static_cast<long long>(m) * n;
            status = cublasZgemmStridedBatched(
                handle, CUBLAS_OP_N, CUBLAS_OP_N, rows, cols, inner, &alpha, b, leading_b,
                stride_b, a, leading_a, stride_a, &beta, c, leading_b, stride_c,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
    /* TT：row-major A[M,K]·B[K,N] 的转置输出（写入 temp，布局 [B,N,M]）。
     * 对细长归约（K 大、输出小）实测 rocBLAS 的 TT 内核比 N,N 快 ~1.5×
     * （9.35→6.16 ms），调用方随后用 transpose_cm_kernel 转回 [B,M,N]。 */
    static int run_transposed(cublasHandle_t handle, std::int64_t batch, std::int64_t m,
                              std::int64_t n, std::int64_t k, const cuDoubleComplex* a,
                              const cuDoubleComplex* b, cuDoubleComplex* temp) {
        const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
        const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
        cublasStatus_t status = CUBLAS_STATUS_INVALID_VALUE;
        if (batch == 1) {
            status = cublasZgemm(
                handle, CUBLAS_OP_T, CUBLAS_OP_T, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), &alpha, a,
                static_cast<int>(k), b, static_cast<int>(n), &beta, temp,
                static_cast<int>(m));
        } else if (batch > 1) {
            status = cublasZgemmStridedBatched(
                handle, CUBLAS_OP_T, CUBLAS_OP_T, static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), &alpha, a,
                static_cast<int>(k), static_cast<long long>(m) * k, b,
                static_cast<int>(n), static_cast<long long>(k) * n, &beta, temp,
                static_cast<int>(m), static_cast<long long>(m) * n,
                static_cast<int>(batch));
        }
        return map_cublas(status);
    }
};

/* ------------------------------------------------------------------ 步执行 */

/* 复数 TT GEMM 的收尾转置：把 `[batch][n][m]` 的 temp 转成 `[batch][m][n]`
 * 的 result；grid-stride 线性遍历 `batch*m*n`，按坐标重算源偏移。只在
 * `run_complex_transposed_gemm` 路径下调用，元素类型为 cuFloat/ cuDoubleComplex
 * （字节拷贝即可，不涉及算术）。 */
template <typename T>
__global__ void transpose_cm_kernel(const T* src, T* dst, std::int64_t batch,
                                    std::int64_t m, std::int64_t n) {
    const std::int64_t total = batch * m * n;
    const std::int64_t step = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                             threadIdx.x;
         index < total; index += step) {
        const std::int64_t plane = m * n;
        const std::int64_t b = index / plane;
        const std::int64_t rem = index - b * plane;
        const std::int64_t mi = rem / n;
        const std::int64_t ni = rem - mi * n;
        dst[index] = src[(b * n + ni) * m + mi];
    }
}

/* 复数 TT 路径执行：先调 `GemmDispatch<T>::run_transposed` 把
 * A[B,M,K]·B[B,K,N] 以 `OP_T,OP_T` 写入 temp（布局 [B,N,M]），再启动
 * `transpose_cm_kernel` 转回 result（[B,M,N]）。元素数为 0 时提前成功。
 * 返回 cuBLAS 或 launch 错误映射。 */
template <typename T>
int run_complex_transposed_gemm(cublasHandle_t handle, const Step& step,
                                const T* left, const T* right, T* temp, T* result) {
    int status = GemmDispatch<T>::run_transposed(
        handle, step.batch, step.m, step.n, step.k, left, right, temp);
    if (status != QCD_STATUS_OK) {
        return status;
    }
    std::int64_t elements = 0;
    if (!checked_mul(step.batch, step.m, &elements) ||
        !checked_mul(elements, step.n, &elements)) {
        return QCD_STATUS_INVALID;
    }
    if (elements == 0) {
        return QCD_STATUS_OK;
    }
    std::int64_t blocks = (elements + 255) / 256;
    if (blocks > 65535) {
        blocks = 65535;
    }
    transpose_cm_kernel<T><<<static_cast<unsigned int>(blocks), 256>>>(
        temp, result, step.batch, step.m, step.n);
    return map_launch(cudaGetLastError());
}

/* 一步的数值执行：先走缩放/归约短路径，其余交给 cuBLAS。
 *
 * pack 之后两侧缓冲区一律是规范序 [batch,M,K] / [batch,K,N] 的连续块（未 pack 时
 * 只可能是恒等轴序，同样是连续规范序），所以这里不需要 KUPL 侧那套 trans 判定。
 * 三条短路径与 KUPL `gemm_block` 逐条对齐：k==1 是纯缩放（按存储精度乘一次），
 * m==1 / n==1 是广播归约（**双精度累加**，见 AccumTraits），其余才进 GEMM。 */
template <typename T>
int run_step_math(cublasHandle_t handle, const Step& step, const T* left, const T* right,
                  T* result, void* transposed_tmp = nullptr) {
    if (step.batch == 0) {
        return QCD_STATUS_OK;
    }
    if (step.k == 1) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.m, &elements) ||
            !checked_mul(elements, step.n, &elements)) {
            return QCD_STATUS_INVALID;
        }
        if (elements == 0) {
            return QCD_STATUS_OK;
        }
        if (trace_enabled()) {
            std::fprintf(stderr, "[cuda-dedicated] short path: scale (k==1) elements=%lld\n",
                         static_cast<long long>(elements));
        }
        scale_k1_kernel<T><<<reduce_blocks(elements), kReduceThreads>>>(
            left, right, result, elements, step.m, step.n);
        return map_launch(cudaGetLastError());
    }
    if (step.n == 1) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.m, &elements)) {
            return QCD_STATUS_INVALID;
        }
        if (elements == 0) {
            return QCD_STATUS_OK;
        }
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] short path: reduce n==1 elements=%lld k=%lld "
                         "(double accumulate)\n",
                         static_cast<long long>(elements),
                         static_cast<long long>(step.k));
        }
        if (elements <= 65535 && step.k >= 128) {
            reduce_n1_block_kernel<T><<<static_cast<unsigned int>(elements), 256>>>(
                left, right, result, step.m, step.k);
            return map_launch(cudaGetLastError());
        }
        reduce_n1_kernel<T><<<reduce_blocks(elements), kReduceThreads>>>(
            left, right, result, elements, step.m, step.k);
        return map_launch(cudaGetLastError());
    }
    if (step.m == 1) {
        std::int64_t elements = 0;
        if (!checked_mul(step.batch, step.n, &elements)) {
            return QCD_STATUS_INVALID;
        }
        if (elements == 0) {
            return QCD_STATUS_OK;
        }
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] short path: reduce m==1 elements=%lld k=%lld "
                         "(double accumulate)\n",
                         static_cast<long long>(elements),
                         static_cast<long long>(step.k));
        }
        reduce_m1_kernel<T><<<reduce_blocks(elements), kReduceThreads>>>(
            left, right, result, elements, step.n, step.k);
        return map_launch(cudaGetLastError());
    }
    /* left/right 已由调用方 pack 成 canonical [B,M,K] / [B,K,N]；不要再检查
     * 源布局的 pack_a/pack_b 标志，否则会漏掉“必须 pack 才 canonical”的收益步。 */
    const std::int64_t blocks = (step.n + 255) / 256;
    if (step.m <= 8 && step.k <= 8 && step.n >= 128 &&
        step.batch <= 65535 && blocks <= 65535) {
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[cuda-dedicated] short path: small outer canonical "
                         "batch=%lld m=%lld n=%lld k=%lld pack_a=%d pack_b=%d\n",
                         static_cast<long long>(step.batch),
                         static_cast<long long>(step.m),
                         static_cast<long long>(step.n),
                         static_cast<long long>(step.k), step.pack_a ? 1 : 0,
                         step.pack_b ? 1 : 0);
        }
        constexpr int threads = 256;
        const dim3 grid(static_cast<unsigned int>(blocks),
                        static_cast<unsigned int>(step.batch));
        small_outer_kernel<T><<<grid, threads>>>(
            left, right, result, static_cast<int>(step.m), static_cast<int>(step.n),
            static_cast<int>(step.k));
        return map_launch(cudaGetLastError());
    }
    if (transposed_tmp != nullptr) {
        if constexpr (std::is_same<T, cuFloatComplex>::value ||
                      std::is_same<T, cuDoubleComplex>::value) {
            return run_complex_transposed_gemm<T>(
                handle, step, left, right, static_cast<T*>(transposed_tmp), result);
        }
    }
    return GemmDispatch<T>::run(handle, step.batch, step.m, step.n, step.k, left, right,
                                result);
}

/* ------------------------------------------ 转换 pack（mixed 的 GPU 免 cast 路径）

`qcd_cuda_permute` 是**等宽**搬运：目标缓冲与源张量同一个 dtype。`mixed` 要的是
"读 complex128、写 complex64"，所以这里单独给一个逐元素转换的 gather。它只在
`ConvertSource != kNone` 时被 `run_typed` 调用，且只作用于外部操作数——中间槽本来就是
计算精度，走原 provider 不变。

几何与 `pack_kernel` 完全一致（同一个 `source_offset` 里程计、同一个 `qcd_cuda_copy_spec`），
唯一差别是目的元素存储类型。两个符号（`source_offset` / `grid_size`）定义在本文件
后段的 provider 区，故先声明。 */
__device__ __forceinline__ int64_t source_offset(
    int64_t linear, const int64_t* shape, const int64_t* stride, int32_t rank);
unsigned int grid_size(int64_t elements);

/* 逐元素窄化：`float64 -> float32` 与 `complex128 -> complex64`（实虚部各自窄化）。
 * 用萃取结构而不是重载函数：返回类型不参与重载解析，靠函数名分派容易选错。 */
template <typename Dst, typename Src>
struct ConvertValue {
    __device__ static Dst apply(Src value) { return static_cast<Dst>(value); }
};

template <>
struct ConvertValue<cuFloatComplex, cuDoubleComplex> {
    __device__ static cuFloatComplex apply(cuDoubleComplex value) {
        return make_cuFloatComplex(static_cast<float>(cuCreal(value)),
                                   static_cast<float>(cuCimag(value)));
    }
};

/* 快路径的最大秩：局部 odometer 数组定长（更高秩回落逐元素 ``source_offset`` 版本）。 */
constexpr int32_t kFastPackMaxRank = 16;

/* pack 专用网格上限：每个线程处理多段连续步（grid-stride），把"每线程一次"的
 * 初始坐标分解摊薄到整段；4096 块 × 256 线程 = 1.05e6 线程对内存受限 kernel 足够。 */
constexpr int64_t kPackGridBlocks = 4096;

unsigned int pack_grid_size(int64_t elements) {
    const int64_t blocks = (elements + 256 - 1) / 256;
    const int64_t clamped = blocks > kPackGridBlocks ? kPackGridBlocks : blocks;
    return static_cast<unsigned int>(clamped < 1 ? 1 : clamped);
}

/* 快路径 pack / 转换 gather：混合基数里程计按线程步长 ``step`` 预分解一次，
 * 之后逐次只做"加 + 进位"（无除法），目标写保持合并访问。
 * 旧实现每元素做 ``rank`` 次 64 位除法（DCU 上 4.8e7 元素的 unpack 实测 2.78 ms，
 * 约 17 ns/元素）。 */
template <typename Dst, typename Src, bool Convert>
__device__ __forceinline__ Dst pack_load(const Src* src, int64_t offset) {
    if constexpr (Convert) {
        return ConvertValue<Dst, Src>::apply(src[offset]);
    } else {
        return src[offset];
    }
}

template <typename Dst, typename Src, bool Convert>
__global__ void pack_fast_kernel(const Src* src, Dst* dst, qcd_cuda_copy_spec spec) {
    const int64_t total = spec.elements;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    const int32_t rank = spec.rank;
    int64_t coordinate[kFastPackMaxRank];
    int64_t offset = 0;
    int64_t remaining = index;
    for (int32_t axis = rank - 1; axis >= 0; --axis) {
        const int64_t extent = spec.shape[axis];
        const int64_t c = remaining % extent;
        remaining /= extent;
        coordinate[axis] = c;
        offset += c * spec.src_stride[axis];
    }
    int64_t step_digit[kFastPackMaxRank];
    const bool advance = step < total;
    if (advance) {
        int64_t r = step;
        for (int32_t axis = rank - 1; axis >= 0; --axis) {
            const int64_t extent = spec.shape[axis];
            step_digit[axis] = r % extent;
            r /= extent;
        }
    }
    for (;;) {
        dst[index] = pack_load<Dst, Src, Convert>(src, offset);
        if (!advance || index + step >= total) {
            break;
        }
        index += step;
        int64_t carry = 0;
        for (int32_t axis = rank - 1; axis >= 0; --axis) {
            const int64_t extent = spec.shape[axis];
            int64_t value = coordinate[axis] + step_digit[axis] + carry;
            if (value >= extent) {
                value -= extent;
                carry = 1;
            } else {
                carry = 0;
            }
            offset += (value - coordinate[axis]) * spec.src_stride[axis];
            coordinate[axis] = value;
        }
    }
}

/* —— 连续块（run）拷贝快路径 ——
 * 若尾部若干轴在源里的步长正好等于目标规范步长（源里这些轴本来就是连续的），
 * 把它们合成一段长度 run 的连续块；外层坐标只剩非连续轴。每个外层块一次
 * 混合基数分解（每轴一次除法），块内是纯连续拷贝（可合并访存）。这覆盖
 * "大张量末轴连续、外层轴置换"的 pack/unpack（step5/9 的 unpack run=10000、
 * step6 的 pack_a run=100 等），比逐元素 odometer 的通用 gather 高效得多。 */
struct RunLayout {
    int outer_rank = 0;
    std::int64_t run = 0;
    std::int64_t outer_count = 0;
};

/* 识别“末尾若干轴在源/目的都连续”的 run：从最后一轴向前累积
 * `dst_stride`，若 `spec.src_stride[axis]==dst_stride` 则并入 run；extent=1
 * 的轴跳过但计入 run_axes。要求 run>=2 且 outer_count*run==elements，
 * outer_rank>0 时 outer_count<=INT_MAX；否则返回 false 走逐元素路径。 */
bool detect_run_layout(const qcd_cuda_copy_spec& spec, RunLayout* layout) {
    if (spec.rank <= 0 || spec.elements <= 0 || layout == nullptr) {
        return false;
    }
    std::int64_t dst_stride = 1;
    std::int64_t run = 1;
    int run_axes = 0;
    for (int axis = spec.rank - 1; axis >= 0; --axis) {
        const std::int64_t extent = spec.shape[axis];
        if (extent == 1) {
            ++run_axes;
            continue;
        }
        if (spec.src_stride[axis] != dst_stride) {
            break;
        }
        run *= extent;
        dst_stride *= extent;
        ++run_axes;
    }
    if (run_axes == 0 || run < 2) {
        return false;
    }
    const int outer_rank = spec.rank - run_axes;
    std::int64_t outer_count = 1;
    for (int axis = 0; axis < outer_rank; ++axis) {
        if (!checked_mul(outer_count, spec.shape[axis], &outer_count)) {
            return false;
        }
    }
    if (outer_count <= 0 || outer_count * run != spec.elements) {
        return false;
    }
    if (outer_rank > 0 && outer_count > 0x7fffffffLL) {
        return false;
    }
    layout->outer_rank = outer_rank;
    layout->run = run;
    layout->outer_count = outer_count;
    return true;
}

__device__ __forceinline__ int64_t run_outer_offset(
    int64_t outer, const qcd_cuda_copy_spec& spec, int outer_rank) {
    int64_t remaining = outer;
    int64_t base = 0;
    for (int axis = outer_rank - 1; axis >= 0; --axis) {
        const int64_t extent = spec.shape[axis];
        const int64_t coordinate = remaining % extent;
        remaining /= extent;
        base += coordinate * spec.src_stride[axis];
    }
    return base;
}

template <typename Dst, typename Src, bool Convert>
__global__ void pack_run_flat_kernel(const Src* src, Dst* dst, int64_t run) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < run; index += step) {
        dst[index] = pack_load<Dst, Src, Convert>(src, index);
    }
}

template <typename Dst, typename Src, bool Convert>
__global__ void pack_run_block_kernel(const Src* src, Dst* dst,
                                      qcd_cuda_copy_spec spec,
                                      int outer_rank, int64_t run) {
    const int64_t outer = static_cast<int64_t>(blockIdx.x);
    const Src* source = src + run_outer_offset(outer, spec, outer_rank);
    Dst* target = dst + outer * run;
    for (int64_t index = threadIdx.x; index < run; index += blockDim.x) {
        target[index] = pack_load<Dst, Src, Convert>(source, index);
    }
}

template <typename Dst, typename Src, bool Convert>
__global__ void pack_run_warp_kernel(const Src* src, Dst* dst,
                                     qcd_cuda_copy_spec spec,
                                     int outer_rank, int64_t run,
                                     int64_t outer_count) {
    __shared__ int64_t warp_base[8];
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
    const int warps_per_block = static_cast<int>(blockDim.x >> 5);
    const int64_t outer = static_cast<int64_t>(blockIdx.x) * warps_per_block
                          + warp_in_block;
    if (lane == 0 && outer < outer_count) {
        warp_base[warp_in_block] = run_outer_offset(outer, spec, outer_rank);
    }
    __syncthreads();
    if (outer >= outer_count) {
        return;
    }
    const Src* source = src + warp_base[warp_in_block];
    Dst* target = dst + outer * run;
    for (int64_t index = lane; index < run; index += 32) {
        target[index] = pack_load<Dst, Src, Convert>(source, index);
    }
}

/* 按 RunLayout 选择 kernel 并下发：
 *   outer_count==1 -> `pack_run_flat_kernel`（纯连续 run，按元素 grid-stride）；
 *   run>=1024 -> 每 outer 一个 block 的 `pack_run_block_kernel`；
 *   否则 -> 每 warp 负责一个 outer 的 `pack_run_warp_kernel`（8 warps/block）。
 * Convert=true 时 pack_load 逐元素窄化（mixed）；否则纯拷贝。 */
template <typename Dst, typename Src, bool Convert>
int launch_pack_with_layout(const void* src, void* dst, qcd_cuda_copy_spec spec,
                            const RunLayout& layout, cudaStream_t stream) {
    const Src* source = static_cast<const Src*>(src);
    Dst* target = static_cast<Dst*>(dst);
    if (layout.outer_count == 1) {
        pack_run_flat_kernel<Dst, Src, Convert><<<pack_grid_size(layout.run), 256, 0,
                                                   stream>>>(source, target, layout.run);
    } else if (layout.run >= 1024) {
        pack_run_block_kernel<Dst, Src, Convert><<<
            static_cast<unsigned int>(layout.outer_count), 256, 0, stream>>>(
            source, target, spec, layout.outer_rank, layout.run);
    } else {
        const int64_t blocks = (layout.outer_count + 7) / 8;
        pack_run_warp_kernel<Dst, Src, Convert><<<static_cast<unsigned int>(blocks), 256, 0,
                                                   stream>>>(
            source, target, spec, layout.outer_rank, layout.run, layout.outer_count);
    }
    return map_launch(cudaGetLastError());
}

template <typename Dst, typename Src>
__global__ void convert_pack_kernel(const Src* src, Dst* dst, qcd_cuda_copy_spec spec) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < spec.elements; index += step) {
        const int64_t offset = source_offset(index, spec.shape, spec.src_stride, spec.rank);
        dst[index] = ConvertValue<Dst, Src>::apply(src[offset]);
    }
}

/* mixed 转换 gather 的下发：先尝试 run 快路径（`launch_pack_with_layout`），
 * 否则 rank<=16 走 `pack_fast_kernel`（无除法里程计），rank>16 走通用
 * `convert_pack_kernel`（source_offset 逐元素除法）。src==nullptr 或
 * dst==nullptr 且元素非零时返回 INVALID。 */
template <typename Dst, typename Src>
int launch_convert_pack(const void* src, void* dst, qcd_cuda_copy_spec spec,
                        cudaStream_t stream) {
    if (spec.elements == 0) {
        return QCD_STATUS_OK;
    }
    if (src == nullptr || dst == nullptr) {
        return QCD_STATUS_INVALID;
    }
    RunLayout layout;
    if (detect_run_layout(spec, &layout)) {
        return launch_pack_with_layout<Dst, Src, true>(src, dst, spec, layout, stream);
    }
    if (spec.rank <= kFastPackMaxRank) {
        pack_fast_kernel<Dst, Src, true><<<pack_grid_size(spec.elements), 256, 0, stream>>>(
            static_cast<const Src*>(src), static_cast<Dst*>(dst), spec);
    } else {
        convert_pack_kernel<Dst, Src><<<grid_size(spec.elements), 256, 0, stream>>>(
            static_cast<const Src*>(src), static_cast<Dst*>(dst), spec);
    }
    return map_launch(cudaGetLastError());
}

/* 只有两对合法：``float32 <- float64`` 与 ``complex64 <- complex128``。用 ``if
 * constexpr`` 把另一对**在编译期**排除 —— 否则 ``launch_convert_pack<T>`` 的
 * dispatch 分支会为每个 T 实例化全部组合，``static_cast<float>(double2)`` 直接编不过。 */
template <typename T>
int convert_pack_for(const void* src, void* dst, qcd_cuda_copy_spec spec,
                     ConvertSource source, cudaStream_t stream) {
    if constexpr (std::is_same<T, float>::value) {
        if (source != ConvertSource::kFloat64) {
            return QCD_STATUS_INVALID;
        }
        return launch_convert_pack<float, double>(src, dst, spec, stream);
    } else if constexpr (std::is_same<T, cuFloatComplex>::value) {
        if (source != ConvertSource::kComplex128) {
            return QCD_STATUS_INVALID;
        }
        return launch_convert_pack<cuFloatComplex, cuDoubleComplex>(src, dst, spec, stream);
    } else {
        return QCD_STATUS_INVALID;
    }
}

/* ------------------------------------------------------------------ 执行 */

/* 从步表解析好的轴长/源步长构造 provider 的 `qcd_cuda_copy_spec`：检查
 * rank<=QCD_CUDA_MAX_PACKED_RANK、extent/step 非负与 elements 非负；不重新
 * 计算 elements（由调用方已视为 batch*m*k 等并校验）。 */
bool make_copy_spec(const std::int64_t* extents, const std::int64_t* source_steps, int rank,
                    std::int64_t elements, qcd_cuda_copy_spec* spec) {
    if (rank < 0 || rank > QCD_CUDA_MAX_PACKED_RANK || elements < 0) {
        return false;
    }
    spec->rank = rank;
    spec->elements = elements;
    for (int axis = 0; axis < rank; ++axis) {
        if (extents[axis] < 0 || source_steps[axis] < 0) {
            return false;
        }
        spec->shape[axis] = extents[axis];
        spec->src_stride[axis] = source_steps[axis];
    }
    return true;
}

/* 用 `cudaMemsetAsync` 在默认流清零 `elements*element` 字节（K==0 的空归约
 * 结果置零）；elements==0 直接成功；返回 0/2/3 状态码。 */
int zero_block(void* destination, std::int64_t elements, std::size_t element) {
    if (elements == 0) {
        return QCD_STATUS_OK;
    }
    const cudaError_t error = cudaMemsetAsync(
        destination, 0, static_cast<std::size_t>(elements) * element, nullptr);
    return error == cudaSuccess
               ? QCD_STATUS_OK
               : (error == cudaErrorMemoryAllocation ? QCD_STATUS_MEMORY
                                                     : QCD_STATUS_INTERNAL);
}

/* 半开区间重叠判定（字节偏移/长度，任一长度为 0 视为不重叠）；用于检查
 * 步骤目的中间槽是否与当前输入槽在 arena 中别名（正常区间着色不会发生，
 * 此处作防御性校验）。 */
bool ranges_overlap(std::size_t left_offset, std::size_t left_bytes,
                    std::size_t right_offset, std::size_t right_bytes) {
    if (left_bytes == 0 || right_bytes == 0) {
        return false;
    }
    if (left_offset <= right_offset) {
        return right_offset - left_offset < left_bytes;
    }
    return left_offset - right_offset < right_bytes;
}

/* 转换只作用于**外部**操作数：中间槽由 GEMM 直接产出计算精度，再转一次是空转。 */
/* 仅外部操作数在 mixed 模式下需要转换；中间槽由 GEMM 直接以计算精度产出，
 * 不做二次转换。 */
bool needs_convert(ConvertSource convert, int slot, int num_operands) {
    return convert != ConvertSource::kNone && slot >= 0 && slot < num_operands;
}

/* 固定步表执行核心（按计算类型 T 实例化；由 `apply_dedicated` 在持锁且
 * 句柄就绪后调用）：
 *   1. 校验 arena 规划的 slot 表尺寸；从 `DeviceBlockPool` 借出 `CallArena`
 *      （plan.total_bytes），初始化 `slot_data`/`slot_live`：外部操作数指向
 *      operands[i] 并 live=1，中间槽指向 arena 偏移并 live=0；
 *   2. 逐步执行：输入槽必须 live；目的为 out（dst_slot==-1）或指定中间槽，
 *      后者必须未 live 且与此步输入中间槽的 arena 区间不重叠；校验
 *      m/n/k/batch<=INT_MAX 与非零形状空指针；
 *   3. 按 `pack_scratch_layout` 取本步 scratch 偏移：pack_a/pack_b 若需要，
 *      在 mixed 且输入为外部操作数时调 `convert_pack_for<T>`（逐元素窄化），
 *      否则调 `qcd_cuda_permute`（传入 table.dtype_id 的通用 gather）；写回
 *      packed_left/packed_right；
 *   4. 若 m*n*batch != 0：k==0 用 `zero_block` 清零；否则 `run_step_math<T>`
 *      （若 transposed_gemm_candidate 且 T 为复数则传 transposed_tmp）。然后
 *      若 pack_c，调用 `qcd_cuda_permute` 把结果从规范序解包到目的；
 *   5. 更新 liveness（消费掉的中间槽置 0，写入的中间槽置 1）；trace 模式
 *      每步同步并打印耗时/BMNK/pack 标志；
 *   6. 步骤循环结束返回 OK（parse_table 已保证最后一步 dst_slot=-1 且各槽
 *      数据依赖合法，因此 out 已被写入）。
 * 任何运行时校验/launch 失败立即返回对应状态码（fail-closed）。 */
template <typename T>
int run_typed(const Table& table, void* const* operands, void* out, cublasHandle_t handle,
              ConvertSource convert, const ArenaPlan& plan) {
    const std::size_t element = sizeof(T);
    const bool trace = trace_enabled();
    const int total_slots = table.num_operands + table.num_slots;
    if (plan.slot_offsets.size() != static_cast<std::size_t>(table.num_slots) ||
        plan.slot_bytes.size() != static_cast<std::size_t>(table.num_slots)) {
        return QCD_STATUS_INVALID;
    }
    std::size_t pack_scratch_offset = 0;
    if (!checked_align_up(plan.slot_arena_bytes, kArenaAlignment,
                          &pack_scratch_offset)) {
        return QCD_STATUS_INVALID;
    }

    const TraceClock::time_point allocation_begin =
        trace ? TraceClock::now() : TraceClock::time_point{};
    CallArena arena;
    int status = arena.allocate(plan.total_bytes);
    if (status != QCD_STATUS_OK) {
        return status;
    }

    std::vector<void*> slot_data(static_cast<std::size_t>(total_slots), nullptr);
    std::vector<char> slot_live(static_cast<std::size_t>(total_slots), 0);
    for (int index = 0; index < table.num_operands; ++index) {
        slot_data[static_cast<std::size_t>(index)] = operands[index];
        slot_live[static_cast<std::size_t>(index)] = 1;
    }
    for (int index = 0; index < table.num_slots; ++index) {
        const std::size_t slot = static_cast<std::size_t>(table.num_operands + index);
        slot_data[slot] = arena.at(plan.slot_offsets[static_cast<std::size_t>(index)]);
        slot_live[slot] = 0;
    }

    if (trace) {
        std::fprintf(stderr,
                     "[cuda-dedicated] alloc %.3f ms | slots=%d steps=%d element=%zu "
                     "bytes: arena=%zu slot_arena=%zu pack_scratch=%zu\n",
                     trace_ms(allocation_begin, TraceClock::now()), table.num_slots,
                     static_cast<int>(table.steps.size()), element, plan.total_bytes,
                     plan.slot_arena_bytes, plan.pack_scratch_bytes);
        for (int slot_index = 0; slot_index < table.num_slots; ++slot_index) {
            std::fprintf(stderr, "[cuda-dedicated] slot %d offset=%zu bytes=%zu\n",
                         slot_index,
                         plan.slot_offsets[static_cast<std::size_t>(slot_index)],
                         plan.slot_bytes[static_cast<std::size_t>(slot_index)]);
        }
    }

    for (std::size_t index = 0; index < table.steps.size(); ++index) {
        const Step& step = table.steps[index];
        const std::size_t left_index = static_cast<std::size_t>(step.a_slot);
        const std::size_t right_index = static_cast<std::size_t>(step.b_slot);
        if (slot_live[left_index] == 0 || slot_live[right_index] == 0) {
            return QCD_STATUS_INVALID;
        }
        void* destination = out;
        std::size_t destination_index = 0;
        if (step.dst_slot >= 0) {
            destination_index = static_cast<std::size_t>(table.num_operands + step.dst_slot);
            if (slot_live[destination_index] != 0) {
                return QCD_STATUS_INVALID;
            }
            const std::size_t destination_slot =
                static_cast<std::size_t>(step.dst_slot);
            const int input_slots[2] = {step.a_slot, step.b_slot};
            for (const int input_slot : input_slots) {
                if (input_slot < table.num_operands) {
                    continue;
                }
                const std::size_t source_slot =
                    static_cast<std::size_t>(input_slot - table.num_operands);
                if (ranges_overlap(plan.slot_offsets[source_slot],
                                   plan.slot_bytes[source_slot],
                                   plan.slot_offsets[destination_slot],
                                   plan.slot_bytes[destination_slot])) {
                    return QCD_STATUS_INVALID;
                }
            }
            destination = slot_data[destination_index];
        }
        if (step.m > std::numeric_limits<int>::max() ||
            step.n > std::numeric_limits<int>::max() ||
            step.k > std::numeric_limits<int>::max() ||
            step.batch > std::numeric_limits<int>::max()) {
            return QCD_STATUS_INVALID;
        }

        const T* left = static_cast<const T*>(slot_data[left_index]);
        const T* right = static_cast<const T*>(slot_data[right_index]);
        if ((step.m != 0 && step.n != 0 && step.k != 0) &&
            (left == nullptr || right == nullptr)) {
            return QCD_STATUS_INVALID;
        }

        const TraceClock::time_point step_begin =
            trace ? TraceClock::now() : TraceClock::time_point{};
        PackScratchLayout scratch;
        status = pack_scratch_layout(step, element, &scratch);
        if (status != QCD_STATUS_OK) {
            return status;
        }
        void* const pack_a =
            step.pack_a ? arena.at(pack_scratch_offset + scratch.a_offset) : nullptr;
        void* const pack_b =
            step.pack_b ? arena.at(pack_scratch_offset + scratch.b_offset) : nullptr;
        void* const pack_c =
            step.pack_c ? arena.at(pack_scratch_offset + scratch.c_offset) : nullptr;
        void* const transposed_tmp =
            (transposed_gemm_candidate(step) &&
             (std::is_same<T, cuFloatComplex>::value ||
              std::is_same<T, cuDoubleComplex>::value))
                ? arena.at(pack_scratch_offset + scratch.t_offset)
                : nullptr;
        /* pack/unpack 的 dtype id 与步表同值：qcd_cuda_permute 对 QCD_DTYPE_* 四种
         * 精度都实例化了搬运 kernel（含复数按交错实虚对逐元素拷贝）。 */
        const int native_dtype = table.dtype_id;
        const T* packed_left = left;
        if (step.pack_a) {
            std::int64_t elements = 0;
            qcd_cuda_copy_spec spec{};
            if (!checked_mul(step.batch, step.m, &elements) ||
                !checked_mul(elements, step.k, &elements) ||
                !make_copy_spec(step.a_extent, step.a_source_steps, step.rank_a, elements,
                                &spec)) {
                return QCD_STATUS_INVALID;
            }
            if (needs_convert(convert, step.a_slot, table.num_operands)) {
                status = convert_pack_for<T>(left, pack_a, spec, convert, nullptr);
            } else {
                status = qcd_cuda_permute(native_dtype, left, pack_a, spec, nullptr);
            }
            if (status != QCD_STATUS_OK) {
                return status;
            }
            packed_left = static_cast<const T*>(pack_a);
        }
        const T* packed_right = right;
        if (step.pack_b) {
            std::int64_t elements = 0;
            qcd_cuda_copy_spec spec{};
            if (!checked_mul(step.batch, step.k, &elements) ||
                !checked_mul(elements, step.n, &elements) ||
                !make_copy_spec(step.b_extent, step.b_source_steps, step.rank_b, elements,
                                &spec)) {
                return QCD_STATUS_INVALID;
            }
            if (needs_convert(convert, step.b_slot, table.num_operands)) {
                status = convert_pack_for<T>(right, pack_b, spec, convert, nullptr);
            } else {
                status = qcd_cuda_permute(native_dtype, right, pack_b, spec, nullptr);
            }
            if (status != QCD_STATUS_OK) {
                return status;
            }
            packed_right = static_cast<const T*>(pack_b);
        }
        if (trace) {
            cudaDeviceSynchronize();
        }
        const TraceClock::time_point packed =
            trace ? TraceClock::now() : TraceClock::time_point{};

        T* result = step.pack_c ? static_cast<T*>(pack_c) : static_cast<T*>(destination);
        if (step.m != 0 && step.n != 0 && step.batch != 0) {
            if (step.k == 0) {
                std::int64_t elements = 0;
                if (!checked_mul(step.batch, step.m, &elements) ||
                    !checked_mul(elements, step.n, &elements)) {
                    return QCD_STATUS_INVALID;
                }
                status = zero_block(result, elements, element);
                if (status != QCD_STATUS_OK) {
                    return status;
                }
            } else {
                status = run_step_math<T>(handle, step, packed_left, packed_right, result,
                                          transposed_tmp);
                if (status != QCD_STATUS_OK) {
                    return status;
                }
            }
        }
        if (trace) {
            cudaDeviceSynchronize();
        }
        const TraceClock::time_point multiplied =
            trace ? TraceClock::now() : TraceClock::time_point{};

        if (step.pack_c) {
            qcd_cuda_copy_spec spec{};
            std::int64_t elements = 0;
            if (!checked_mul(step.batch, step.m, &elements) ||
                !checked_mul(elements, step.n, &elements) ||
                !make_copy_spec(step.c_destination_extents, step.c_source_steps, step.rank_c,
                                elements, &spec)) {
                return QCD_STATUS_INVALID;
            }
            status = qcd_cuda_permute(native_dtype, result, destination, spec, nullptr);
            if (status != QCD_STATUS_OK) {
                return status;
            }
        }
        if (trace) {
            cudaDeviceSynchronize();
            const TraceClock::time_point finished = TraceClock::now();
            std::fprintf(stderr,
                         "[cuda-dedicated] step %zu slots=%d,%d->%d "
                         "bmnk=%lld,%lld,%lld,%lld pack_a=%d pack_b=%d pack_c=%d | "
                         "pack %.3f ms gemm %.3f ms unpack %.3f ms total %.3f ms\n",
                         index, step.a_slot, step.b_slot, step.dst_slot,
                         static_cast<long long>(step.batch), static_cast<long long>(step.m),
                         static_cast<long long>(step.n), static_cast<long long>(step.k),
                         step.pack_a ? 1 : 0, step.pack_b ? 1 : 0, step.pack_c ? 1 : 0,
                         trace_ms(step_begin, packed), trace_ms(packed, multiplied),
                         trace_ms(multiplied, finished), trace_ms(step_begin, finished));
        }

        /* 中间体在收缩树里只被消费一次：读完即标记死亡。 */
        if (step.a_slot >= table.num_operands) {
            slot_live[left_index] = 0;
        }
        if (step.b_slot >= table.num_operands) {
            slot_live[right_index] = 0;
        }
        if (step.dst_slot >= 0) {
            slot_live[destination_index] = 1;
        }
    }
    return QCD_STATUS_OK;
}

/* ------------------------------------------------------------------ 入口 */

/* 计算 dtype 的元素字节数（仅 0..3；mixed 伪 id 已由调用方归一为计算 dtype）。 */
std::size_t dtype_element_size(int dtype_id) {
    switch (dtype_id) {
        case QCD_DTYPE_FLOAT32:
            return sizeof(float);
        case QCD_DTYPE_FLOAT64:
            return sizeof(double);
        case QCD_DTYPE_COMPLEX64:
            return sizeof(cuFloatComplex);
        case QCD_DTYPE_COMPLEX128:
            return sizeof(cuDoubleComplex);
        default:
            return 0;
    }
}

/* `qcd_cuda_dedicated_apply` 的内部实现（ABI 见 einsum_dedicated.h）：
 *   - 指针/steps 长度/stream 预检（stream 必须 nullptr）；mixed 伪 dtype 4/5
 *     映射为计算 dtype 1/3 + ConvertSource，其余原样；
 *   - `parse_table` 全量解析校验（表头 dtype 必须为计算 dtype；失败返回
 *     1 或 4）；校验 n_operands == table.num_operands；trace 时计算一次
 *     arena 规划并打印；
 *   - fail-open 选路门：complex128 超过 40G MAC/步返回 4；运行期
 *     `gemm_available(compute_dtype)` 为 false（缺符号）返回 4；
 *   - 计算 arena 规划、校验外部操作数指针非空、检查 `qcd_cuda_permute`
 *     符号存在（缺实现返回 3）；
 *   - 取 `HandleState` 互斥锁并 `ensure_handle`（cuBLAS handle 按设备缓存），
 *     按 compute_dtype 分派 `run_typed<float/double/cuFloatComplex/
 *     cuDoubleComplex>`；未知 dtype 返回 4。
 * 注意本入口不缓存解析结果或 workspace（每次调用重新 parse/借还 arena）；
 * 需要复用请用 topology/compiled 入口。返回值 0/1/2/3/4 语义见头文件。 */
int apply_dedicated(const void* steps, long long steps_len, void* const* operands,
                    int n_operands, void* out, int dtype_id, void* stream) {
    if (steps == nullptr || operands == nullptr || out == nullptr || stream != nullptr) {
        return QCD_STATUS_INVALID;
    }
    Table table;
    const bool trace = trace_enabled();
    const TraceClock::time_point parse_begin =
        trace ? TraceClock::now() : TraceClock::time_point{};
    /* ``mixed``：源 dtype 比计算 dtype 宽一档。表按**计算** dtype 解析（计划按单精度
     * 记账，字节数、arena、GEMM 形状都用它），执行期在 pack 时逐元素窄化。 */
    int compute_dtype = dtype_id;
    ConvertSource convert = ConvertSource::kNone;
    if (dtype_id == QCD_DTYPE_COMPLEX128_TO_COMPLEX64) {
        compute_dtype = QCD_DTYPE_COMPLEX64;
        convert = ConvertSource::kComplex128;
    } else if (dtype_id == QCD_DTYPE_FLOAT64_TO_FLOAT32) {
        compute_dtype = QCD_DTYPE_FLOAT32;
        convert = ConvertSource::kFloat64;
    }
    const bool force_pack = convert != ConvertSource::kNone;
    const int parsed = parse_table(steps, steps_len, compute_dtype, force_pack, &table);
    if (parsed != QCD_STATUS_OK) {
        return parsed;
    }
    if (trace) {
        std::fprintf(stderr, "[cuda-dedicated] parse %.3f ms\n",
                     trace_ms(parse_begin, TraceClock::now()));
    }
    if (n_operands != table.num_operands) {
        return QCD_STATUS_INVALID;
    }
    ArenaPlan arena_plan;
    bool arena_planned = false;
    if (trace) {
        const std::size_t element = dtype_element_size(compute_dtype);
        if (element == 0) {
            return QCD_CUDA_DEDICATED_UNSUPPORTED;
        }
        const int plan_status = plan_arena(table, element, &arena_plan);
        if (plan_status != QCD_STATUS_OK) {
            return plan_status;
        }
        arena_planned = true;
        std::fprintf(stderr,
                     "[cuda-dedicated] planned workspace dtype=%d slots=%d "
                     "slot_arena=%zu pack_scratch=%zu arena=%zu\n",
                     compute_dtype, table.num_slots, arena_plan.slot_arena_bytes,
                     arena_plan.pack_scratch_bytes, arena_plan.total_bytes);
    }
    if (exceeds_complex128_gemm_budget(table)) {
        return QCD_CUDA_DEDICATED_UNSUPPORTED;
    }
    /* dtype 白名单与运行期 cuBLAS 能力必须一致：缺符号即判 UNSUPPORTED（fail open），
     * 由上层回落通用路径，绝不在 GEMM 调用点失败、也绝不降精度。 */
    if (!gemm_available(compute_dtype)) {
        return QCD_CUDA_DEDICATED_UNSUPPORTED;
    }
    if (!arena_planned) {
        const std::size_t element = dtype_element_size(compute_dtype);
        const int plan_status = plan_arena(table, element, &arena_plan);
        if (plan_status != QCD_STATUS_OK) {
            return plan_status;
        }
    }
    for (int index = 0; index < n_operands; ++index) {
        if (operands[index] == nullptr) {
            return QCD_STATUS_INVALID;
        }
    }
    /* pack / unpack 复用本文件的 qcd_cuda_permute 实现；缺实现时明确失败，不伪造成功。 */
    if (qcd_cuda_permute == nullptr) {
        return QCD_STATUS_INTERNAL;
    }
    HandleState& state = handle_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    const int handle_status = ensure_handle(&state);
    if (handle_status != QCD_STATUS_OK) {
        return handle_status;
    }
    switch (compute_dtype) {
        case QCD_DTYPE_FLOAT32:
            return run_typed<float>(table, operands, out, state.handle, convert, arena_plan);
        case QCD_DTYPE_FLOAT64:
            return run_typed<double>(table, operands, out, state.handle, convert, arena_plan);
        case QCD_DTYPE_COMPLEX64:
            return run_typed<cuFloatComplex>(table, operands, out, state.handle, convert,
                                             arena_plan);
        case QCD_DTYPE_COMPLEX128:
            return run_typed<cuDoubleComplex>(table, operands, out, state.handle, convert,
                                              arena_plan);
        default:
            return QCD_CUDA_DEDICATED_UNSUPPORTED;
    }
}


/* ------------------------------------------ 搬运 / 归约 / GEMM provider 辅助
 * 与下方 provider 入口同源：它们是这四个入口的 device kernel 与校验逻辑，
 * 只在本 TU 内可见（匿名 namespace），不影响其它翻译单元。 */
constexpr int kPackThreads = 256;
constexpr int64_t kMaxGridBlocks = 65535;
constexpr int kTransposeTile = 32;

struct TransposeAxes {
    int32_t inner = -1;
    int32_t outer = -1;
};

/* 设备端标量算术 traits（float/double/cuFloatComplex/cuDoubleComplex）：
 * 提供 zero/mul/add 的 `__device__` 内联实现，供 hadamard/reduce kernel 使用；
 * 复数用 cuCmul/cuCadd（不做共轭），实数直接用运算符。 */
template <typename Type>
struct ScalarTraits;

template <>
struct ScalarTraits<float> {
    __device__ static __forceinline__ float zero() { return 0.0f; }
    __device__ static __forceinline__ float mul(float left, float right) { return left * right; }
    __device__ static __forceinline__ float add(float left, float right) { return left + right; }
};

template <>
struct ScalarTraits<double> {
    __device__ static __forceinline__ double zero() { return 0.0; }
    __device__ static __forceinline__ double mul(double left, double right) { return left * right; }
    __device__ static __forceinline__ double add(double left, double right) { return left + right; }
};

template <>
struct ScalarTraits<cuFloatComplex> {
    __device__ static __forceinline__ cuFloatComplex zero() { return make_cuFloatComplex(0.0f, 0.0f); }
    __device__ static __forceinline__ cuFloatComplex mul(cuFloatComplex left, cuFloatComplex right) {
        return cuCmulf(left, right);
    }
    __device__ static __forceinline__ cuFloatComplex add(cuFloatComplex left, cuFloatComplex right) {
        return cuCaddf(left, right);
    }
};

template <>
struct ScalarTraits<cuDoubleComplex> {
    __device__ static __forceinline__ cuDoubleComplex zero() {
        return make_cuDoubleComplex(0.0, 0.0);
    }
    __device__ static __forceinline__ cuDoubleComplex mul(cuDoubleComplex left, cuDoubleComplex right) {
        return cuCmul(left, right);
    }
    __device__ static __forceinline__ cuDoubleComplex add(cuDoubleComplex left, cuDoubleComplex right) {
        return cuCadd(left, right);
    }
};

__device__ __forceinline__ int64_t source_offset(
    int64_t linear, const int64_t* shape, const int64_t* stride, int32_t rank) {
    int64_t offset = 0;
    for (int32_t axis = rank - 1; axis >= 0; --axis) {
        const int64_t extent = shape[axis];
        const int64_t coordinate = linear % extent;
        linear /= extent;
        offset += coordinate * stride[axis];
    }
    return offset;
}

/* 以下为 `apply_contract.cu` 使用的设备 provider 实现（同 TU 内 `extern "C"
 * QCD_CUDA_LOCAL` 定义，不导出动态符号）：
 *   - `source_offset`：通用 strided 坐标解码（每轴一次除法）；
 *   - `pack_slow_kernel`：逐元素 gather（rank>16 的回落路径）；
 *   - `transpose_pack_kernel`：对两个连续轴做 32×32 shared tile 转置
 *     （避免非合并读写），要求 rank 中正好找出一对 (inner stride=1, outer)；
 *   - `hadamard_kernel` / `reduce_kernel`：逐元素乘与任意轴归约；
 *   - `launch_pack` 优先级：transpose tile -> run layout -> fast odometer
 *     (rank<=16) -> slow kernel；各 provider 先校验 spec（形状乘积、非负
 *     stride、rank/元素数范围），再检查非空指针与 dtype，最后启动 kernel。
 *   - `qcd_cuda_batched_gemm` 用 cuBLAS StridedBatched 完成行主序
 *     `C[b,m,n]=A[b,m,k]·B[b,k,n]`：把 A/B 对调并用 `OP_T/OP_N` 映射（详见
 *     函数内注释）；`CUBLAS_STATUS_NOT_SUPPORTED` 时尝试 cublasLt 回退
 *     （`cublas_lt_batched_gemm`，在缺少 libcublasLt 的 ROCm/DCU 上可能返回
 *     NOT_SUPPORTED）。 */
template <typename Type>
__global__ void pack_slow_kernel(
    const Type* src, Type* dst, qcd_cuda_copy_spec spec) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < spec.elements; index += step) {
        dst[index] = src[source_offset(index, spec.shape, spec.src_stride, spec.rank)];
    }
}

/* 两轴分块转置 pack：`axes.inner` 是源中连续（stride==1）轴，`axes.outer`
 * 是另一需要转置的轴；block=(32, 8)，grid=(ceil(inner/32), ceil(outer/32),
 * batches)，每 block 用 `tile[32][33]`（+1 防 bank conflict）完成 32×32 tile
 * 转置。其余轴通过循环压缩为 batch_index，源/目的基址分别按各轴步长/连续
 * 步长累加。要求 matrix_elements>1、batches>1 且 grid 各维不超 65535。 */
template <typename Type>
__global__ void transpose_pack_kernel(
    const Type* src,
    Type* dst,
    qcd_cuda_copy_spec spec,
    TransposeAxes axes) {
    __shared__ Type tile[kTransposeTile][kTransposeTile + 1];

    int64_t inner_stride = 1;
    int64_t outer_stride = 1;
    for (int32_t axis = axes.inner + 1; axis < spec.rank; ++axis) {
        inner_stride *= spec.shape[axis];
    }
    for (int32_t axis = axes.outer + 1; axis < spec.rank; ++axis) {
        outer_stride *= spec.shape[axis];
    }

    int64_t batch_index = blockIdx.z;
    int64_t source_base = 0;
    int64_t destination_base = 0;
    int64_t destination_stride = 1;
    for (int32_t axis = spec.rank - 1; axis >= 0; --axis) {
        if (axis == axes.inner || axis == axes.outer) {
            destination_stride *= spec.shape[axis];
            continue;
        }
        const int64_t coordinate = batch_index % spec.shape[axis];
        batch_index /= spec.shape[axis];
        source_base += coordinate * spec.src_stride[axis];
        destination_base += coordinate * destination_stride;
        destination_stride *= spec.shape[axis];
    }

    const int64_t source_inner = static_cast<int64_t>(blockIdx.x) * kTransposeTile +
                                 threadIdx.x;
    for (int32_t local_outer = threadIdx.y; local_outer < kTransposeTile;
         local_outer += blockDim.y) {
        const int64_t source_outer =
            static_cast<int64_t>(blockIdx.y) * kTransposeTile + local_outer;
        if (source_inner < spec.shape[axes.inner] &&
            source_outer < spec.shape[axes.outer]) {
            const int64_t offset = source_base +
                                   source_inner * spec.src_stride[axes.inner] +
                                   source_outer * spec.src_stride[axes.outer];
            tile[local_outer][threadIdx.x] = src[offset];
        }
    }
    __syncthreads();

    const int64_t destination_outer = static_cast<int64_t>(blockIdx.y) *
                                      kTransposeTile + threadIdx.x;
    for (int32_t local_inner = threadIdx.y; local_inner < kTransposeTile;
         local_inner += blockDim.y) {
        const int64_t destination_inner =
            static_cast<int64_t>(blockIdx.x) * kTransposeTile + local_inner;
        if (destination_inner < spec.shape[axes.inner] &&
            destination_outer < spec.shape[axes.outer]) {
            const int64_t offset = destination_base +
                                   destination_inner * inner_stride +
                                   destination_outer * outer_stride;
            dst[offset] = tile[threadIdx.x][local_inner];
        }
    }
}

/* 逐元素乘：grid-stride 遍历输出元素，坐标解码后分别按左右 stride 取源；
 * 复数用 ScalarTraits<cuComplex>::mul（cuCmul/cuCcmul 普通乘法，不共轭）。 */
template <typename Type>
__global__ void hadamard_kernel(
    const Type* left, const Type* right, Type* dst, qcd_cuda_hadamard_spec spec) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < spec.elements; index += step) {
        int64_t linear = index;
        int64_t left_offset = 0;
        int64_t right_offset = 0;
        for (int32_t axis = spec.rank - 1; axis >= 0; --axis) {
            const int64_t coordinate = linear % spec.shape[axis];
            linear /= spec.shape[axis];
            left_offset += coordinate * spec.left_stride[axis];
            right_offset += coordinate * spec.right_stride[axis];
        }
        dst[index] = ScalarTraits<Type>::mul(left[left_offset], right[right_offset]);
    }
}

/* 任意轴归约：每线程一个输出元素（grid-stride），先解码输出坐标求源基址，
 * 再线性遍历 `reduction_elements` 的归约坐标累加 `ScalarTraits<Type>::add`。
 * 每归约元素仍做一次 rank 级除法（非性能主路径；version-2 一元归约走这里）。 */
template <typename Type>
__global__ void reduce_kernel(
    const Type* src, Type* dst, qcd_cuda_reduce_spec spec) {
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t output_index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         output_index < spec.output_elements; output_index += step) {
        int64_t linear = output_index;
        int64_t base = 0;
        for (int32_t axis = spec.output_rank - 1; axis >= 0; --axis) {
            const int64_t coordinate = linear % spec.output_shape[axis];
            linear /= spec.output_shape[axis];
            base += coordinate * spec.output_src_stride[axis];
        }

        Type sum = ScalarTraits<Type>::zero();
        for (int64_t reduction_index = 0; reduction_index < spec.reduction_elements;
             ++reduction_index) {
            int64_t reduction_linear = reduction_index;
            int64_t offset = base;
            for (int32_t axis = spec.reduction_rank - 1; axis >= 0; --axis) {
                const int64_t coordinate = reduction_linear % spec.reduction_extent[axis];
                reduction_linear /= spec.reduction_extent[axis];
                offset += coordinate * spec.reduction_src_stride[axis];
            }
            sum = ScalarTraits<Type>::add(sum, src[offset]);
        }
        dst[output_index] = sum;
    }
}

bool checked_product(const int64_t* values, int32_t count, int64_t* product) {
    int64_t total = 1;
    for (int32_t index = 0; index < count; ++index) {
        if (values[index] < 0 || (values[index] != 0 &&
                                  total > std::numeric_limits<int64_t>::max() / values[index])) {
            return false;
        }
        total *= values[index];
    }
    *product = total;
    return true;
}

/* provider 描述符校验器：校验 rank 范围、elements 非负、shape 乘积与
 * elements 相等、stride 非负；`valid_reduce_spec` 还校验 rank 与元素数乘积。 */
bool valid_copy_spec(const qcd_cuda_copy_spec& spec) {
    if (spec.rank < 0 || spec.rank > QCD_CUDA_MAX_PACKED_RANK || spec.elements < 0) {
        return false;
    }
    int64_t product = 0;
    if (!checked_product(spec.shape, spec.rank, &product) || product != spec.elements) {
        return false;
    }
    for (int32_t index = 0; index < spec.rank; ++index) {
        if (spec.src_stride[index] < 0) {
            return false;
        }
    }
    return true;
}

bool valid_hadamard_spec(const qcd_cuda_hadamard_spec& spec) {
    if (spec.rank < 0 || spec.rank > QCD_CUDA_MAX_RANK || spec.elements < 0) {
        return false;
    }
    int64_t product = 0;
    if (!checked_product(spec.shape, spec.rank, &product) || product != spec.elements) {
        return false;
    }
    for (int32_t index = 0; index < spec.rank; ++index) {
        if (spec.left_stride[index] < 0 || spec.right_stride[index] < 0) {
            return false;
        }
    }
    return true;
}

bool valid_reduce_spec(const qcd_cuda_reduce_spec& spec) {
    if (spec.output_rank < 0 || spec.output_rank > QCD_CUDA_MAX_RANK ||
        spec.reduction_rank < 0 || spec.reduction_rank > QCD_CUDA_MAX_RANK ||
        spec.output_elements < 0 || spec.reduction_elements < 0) {
        return false;
    }
    int64_t product = 0;
    if (!checked_product(spec.output_shape, spec.output_rank, &product) ||
        product != spec.output_elements ||
        !checked_product(spec.reduction_extent, spec.reduction_rank, &product) ||
        product != spec.reduction_elements) {
        return false;
    }
    for (int32_t index = 0; index < spec.output_rank; ++index) {
        if (spec.output_src_stride[index] < 0) {
            return false;
        }
    }
    for (int32_t index = 0; index < spec.reduction_rank; ++index) {
        if (spec.reduction_src_stride[index] < 0) {
            return false;
        }
    }
    return true;
}

/* 通用 grid 计算：ceil(elements/256)，截断到 65535 blocks；kernel 内
 * grid-stride 处理剩余元素。 */
unsigned int grid_size(int64_t elements) {
    const int64_t blocks = (elements + kPackThreads - 1) / kPackThreads;
    return static_cast<unsigned int>(blocks > kMaxGridBlocks ? kMaxGridBlocks : blocks);
}

/* 为 copy spec 寻找可做 32×32 tile 转置的一对轴：inner 是源步长 1 且
 * extent>1 的第一个轴；outer 在其后找 extent>1 且 stride>inner_stride 的
 * 最小 stride 轴。找不到返回 false（走普通 run/fast/slow 路径）。 */
bool find_transpose_axes(const qcd_cuda_copy_spec& spec, TransposeAxes* axes) {
    int32_t inner = -1;
    int64_t inner_stride = 1;
    for (int32_t axis = 0; axis < spec.rank; ++axis) {
        if (spec.shape[axis] > 1 && spec.src_stride[axis] == 1) {
            inner = axis;
            inner_stride = spec.src_stride[axis];
            break;
        }
    }
    if (inner < 0) {
        return false;
    }

    int32_t outer = -1;
    int64_t best_stride = 0;
    for (int32_t axis = inner + 1; axis < spec.rank; ++axis) {
        const int64_t stride = spec.src_stride[axis];
        if (spec.shape[axis] <= 1 || stride <= inner_stride) {
            continue;
        }
        if (outer < 0 || stride < best_stride) {
            outer = axis;
            best_stride = stride;
        }
    }
    if (outer < 0) {
        return false;
    }
    axes->inner = inner;
    axes->outer = outer;
    return true;
}

int cuda_status(cudaError_t error) {
    return error == cudaSuccess ? QCD_STATUS_OK : QCD_STATUS_INTERNAL;
}

/* pack 调度器（同宽）：elements==0 直接成功；若 `find_transpose_axes` 命中
 * 且 grid 合法则启动 `transpose_pack_kernel`；否则若 `detect_run_layout` 命中
 * 走 run 快路径；否则 rank<=16 用 `pack_fast_kernel`，更高 rank 用
 * `pack_slow_kernel`。所有路径返回 launch 状态。 */
template <typename Type>
int launch_pack(
    const void* src, void* dst, qcd_cuda_copy_spec spec, cudaStream_t stream) {
    if (spec.elements == 0) {
        return QCD_STATUS_OK;
    }
    TransposeAxes axes;
    if (find_transpose_axes(spec, &axes)) {
        const int64_t inner_extent = spec.shape[axes.inner];
        const int64_t outer_extent = spec.shape[axes.outer];
        const int64_t matrix_elements = inner_extent * outer_extent;
        const int64_t batches = spec.elements / matrix_elements;
        const unsigned int tiles_inner = static_cast<unsigned int>(
            (inner_extent + kTransposeTile - 1) / kTransposeTile);
        const unsigned int tiles_outer = static_cast<unsigned int>(
            (outer_extent + kTransposeTile - 1) / kTransposeTile);
        if (matrix_elements > 1 && batches > 1 && batches <= kMaxGridBlocks &&
            tiles_inner <= kMaxGridBlocks && tiles_outer <= kMaxGridBlocks) {
            const dim3 threads(kTransposeTile, kTransposeTile / 4);
            const dim3 blocks(tiles_inner, tiles_outer, static_cast<unsigned int>(batches));
            transpose_pack_kernel<Type><<<blocks, threads, 0, stream>>>(
                static_cast<const Type*>(src), static_cast<Type*>(dst), spec, axes);
            return cuda_status(cudaGetLastError());
        }
    }
    RunLayout layout;
    if (detect_run_layout(spec, &layout)) {
        return launch_pack_with_layout<Type, Type, false>(src, dst, spec, layout, stream);
    }
    if (spec.rank <= kFastPackMaxRank) {
        pack_fast_kernel<Type, Type, false><<<pack_grid_size(spec.elements), kPackThreads, 0,
                                             stream>>>(
            static_cast<const Type*>(src), static_cast<Type*>(dst), spec);
    } else {
        pack_slow_kernel<Type><<<grid_size(spec.elements), kPackThreads, 0, stream>>>(
            static_cast<const Type*>(src), static_cast<Type*>(dst), spec);
    }
    return cuda_status(cudaGetLastError());
}

template <typename Type>
int launch_hadamard(
    const void* left, const void* right, void* dst, qcd_cuda_hadamard_spec spec,
    cudaStream_t stream) {
    if (spec.elements == 0) {
        return QCD_STATUS_OK;
    }
    hadamard_kernel<Type><<<grid_size(spec.elements), kPackThreads, 0, stream>>>(
        static_cast<const Type*>(left), static_cast<const Type*>(right), static_cast<Type*>(dst), spec);
    return cuda_status(cudaGetLastError());
}

template <typename Type>
int launch_reduce(
    const void* src, void* dst, qcd_cuda_reduce_spec spec, cudaStream_t stream) {
    if (spec.output_elements == 0) {
        return QCD_STATUS_OK;
    }
    reduce_kernel<Type><<<grid_size(spec.output_elements), kPackThreads, 0, stream>>>(
        static_cast<const Type*>(src), static_cast<Type*>(dst), spec);
    return cuda_status(cudaGetLastError());
}

int map_cuda_error(cudaError_t error) {
    if (error == cudaSuccess) {
        return QCD_STATUS_OK;
    }
    return error == cudaErrorMemoryAllocation ? QCD_STATUS_MEMORY : QCD_STATUS_INTERNAL;
}

int map_cublas_status(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return QCD_STATUS_OK;
    }
    return status == CUBLAS_STATUS_ALLOC_FAILED ? QCD_STATUS_MEMORY : QCD_STATUS_INTERNAL;
}

template <typename Function>
bool bind_lt_symbol(void* library, const char* name, Function* function) {
    void* symbol = dlsym(library, name);
    if (symbol == nullptr) {
        return false;
    }
    static_assert(sizeof(Function) == sizeof(symbol), "function pointer size mismatch");
    std::memcpy(function, &symbol, sizeof(Function));
    return true;
}

struct LtApi {
    void* library = nullptr;
    decltype(&cublasLtCreate) create = nullptr;
    decltype(&cublasLtDestroy) destroy = nullptr;
    decltype(&cublasLtMatmulDescCreate) create_operation = nullptr;
    decltype(&cublasLtMatmulDescDestroy) destroy_operation = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) set_operation_attribute = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) create_layout = nullptr;
    decltype(&cublasLtMatrixLayoutDestroy) destroy_layout = nullptr;
    decltype(&cublasLtMatrixLayoutSetAttribute) set_layout_attribute = nullptr;
    decltype(&cublasLtMatmul) matmul = nullptr;

    bool available() const {
        return create != nullptr && destroy != nullptr && create_operation != nullptr &&
               destroy_operation != nullptr && set_operation_attribute != nullptr &&
               create_layout != nullptr &&
               destroy_layout != nullptr && set_layout_attribute != nullptr && matmul != nullptr;
    }
};

/* 按需动态加载 `libcublasLt.so.12` / `libcublasLt.so`，绑定 9 个
 * `cublasLt*` 符号；任一符号缺失或库不存在则 `available()==false`。结果
 * 缓存为静态局部（首次调用探测）。这种 dlopen 方式允许同一 .so 在只有
 * 旧版/裁剪版 cuBLAS 的环境（含部分 ROCm/DCU 镜像）上运行而不在加载期失败。 */
const LtApi& lt_api() {
    static const LtApi api = [] {
        LtApi loaded;
        loaded.library = dlopen("libcublasLt.so.12", RTLD_NOW | RTLD_LOCAL);
        if (loaded.library == nullptr) {
            loaded.library = dlopen("libcublasLt.so", RTLD_NOW | RTLD_LOCAL);
        }
        if (loaded.library == nullptr) {
            return loaded;
        }
        bind_lt_symbol(loaded.library, "cublasLtCreate", &loaded.create);
        bind_lt_symbol(loaded.library, "cublasLtDestroy", &loaded.destroy);
        bind_lt_symbol(loaded.library, "cublasLtMatmulDescCreate", &loaded.create_operation);
        bind_lt_symbol(loaded.library, "cublasLtMatmulDescDestroy", &loaded.destroy_operation);
        bind_lt_symbol(loaded.library, "cublasLtMatmulDescSetAttribute",
                       &loaded.set_operation_attribute);
        bind_lt_symbol(loaded.library, "cublasLtMatrixLayoutCreate", &loaded.create_layout);
        bind_lt_symbol(loaded.library, "cublasLtMatrixLayoutDestroy", &loaded.destroy_layout);
        bind_lt_symbol(loaded.library, "cublasLtMatrixLayoutSetAttribute",
                       &loaded.set_layout_attribute);
        bind_lt_symbol(loaded.library, "cublasLtMatmul", &loaded.matmul);
        return loaded;
    }();
    return api;
}

cublasStatus_t set_batch_layout(
    const LtApi& api,
    cublasLtMatrixLayout_t layout,
    int32_t batch_count,
    int64_t stride) {
    cublasStatus_t status = api.set_layout_attribute(
        layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count));
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    return api.set_layout_attribute(
        layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride, sizeof(stride));
}

/* cuBLASLt 回退的 batched GEMM：计算相同行主序语义
 * `C[b,m,n] = A[b,m,k] * B[b,k,n]`（内部通过把 right 作为 A、left 作为 B，
 * 统一用 `CUBLAS_OP_T`/`CUBLAS_OP_N` 映射为列主序）：
 *   - data_type/compute_type 按四类 dtype 精确匹配（{f32,f64,c32,c64}），
 *     不做降精度；
 *   - 创建 MatmulDesc 与三个 MatrixLayout（right: k×n、left: k×m、out: n×m），
 *     设置 batch_count 与各 batch byte stride；
 *   - 调用 `cublasLtMatmul`（alpha=1、beta=0，stream 透传）；
 *   - 无论成功失败都销毁 layout/desc/handle；任一资源缺失/API 不可用返回
 *     `CUBLAS_STATUS_NOT_SUPPORTED`（由上层映射为内部错误）。
 * 注意 `lt_api` 缺符号时不 crash，仅返回不支持。 */
cublasStatus_t cublas_lt_batched_gemm(
    int dtype_id,
    const void* left,
    const void* right,
    void* dst,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t batch,
    int64_t stride_left,
    int64_t stride_right,
    int64_t stride_dst,
    cudaStream_t stream) {
    const LtApi& api = lt_api();
    if (!api.available()) {
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    cudaDataType_t data_type = CUDA_R_32F;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            data_type = CUDA_C_64F;
            compute_type = CUBLAS_COMPUTE_64F;
            break;
        case QCD_DTYPE_COMPLEX64:
            data_type = CUDA_C_32F;
            compute_type = CUBLAS_COMPUTE_32F;
            break;
        case QCD_DTYPE_FLOAT64:
            data_type = CUDA_R_64F;
            compute_type = CUBLAS_COMPUTE_64F;
            break;
        case QCD_DTYPE_FLOAT32:
            data_type = CUDA_R_32F;
            compute_type = CUBLAS_COMPUTE_32F;
            break;
        default:
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t right_layout = nullptr;
    cublasLtMatrixLayout_t left_layout = nullptr;
    cublasLtMatrixLayout_t output_layout = nullptr;
    cublasStatus_t status = api.create(&handle);
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.create_operation(&operation, compute_type, data_type);
    }
    const cublasOperation_t transpose = CUBLAS_OP_T;
    const cublasOperation_t no_transpose = CUBLAS_OP_N;
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.set_operation_attribute(
            operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.set_operation_attribute(
            operation, CUBLASLT_MATMUL_DESC_TRANSB, &no_transpose, sizeof(no_transpose));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.create_layout(
            &right_layout, data_type, static_cast<uint64_t>(k), static_cast<uint64_t>(n),
            static_cast<int64_t>(k));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.create_layout(
            &left_layout, data_type, static_cast<uint64_t>(k), static_cast<uint64_t>(m),
            static_cast<int64_t>(k));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = api.create_layout(
            &output_layout, data_type, static_cast<uint64_t>(n), static_cast<uint64_t>(m),
            static_cast<int64_t>(n));
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch_layout(api, right_layout, static_cast<int32_t>(batch), stride_right);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch_layout(api, left_layout, static_cast<int32_t>(batch), stride_left);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = set_batch_layout(api, output_layout, static_cast<int32_t>(batch), stride_dst);
    }

    if (status == CUBLAS_STATUS_SUCCESS) {
        if (dtype_id == QCD_DTYPE_COMPLEX128) {
            const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
            const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
            status = api.matmul(
                handle, operation, &alpha, right, right_layout, left, left_layout, &beta,
                dst, output_layout, dst, output_layout, nullptr, nullptr, 0, stream);
        } else if (dtype_id == QCD_DTYPE_COMPLEX64) {
            const cuFloatComplex alpha = make_cuFloatComplex(1.0f, 0.0f);
            const cuFloatComplex beta = make_cuFloatComplex(0.0f, 0.0f);
            status = api.matmul(
                handle, operation, &alpha, right, right_layout, left, left_layout, &beta,
                dst, output_layout, dst, output_layout, nullptr, nullptr, 0, stream);
        } else if (dtype_id == QCD_DTYPE_FLOAT64) {
            const double alpha = 1.0;
            const double beta = 0.0;
            status = api.matmul(
                handle, operation, &alpha, right, right_layout, left, left_layout, &beta,
                dst, output_layout, dst, output_layout, nullptr, nullptr, 0, stream);
        } else {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            status = api.matmul(
                handle, operation, &alpha, right, right_layout, left, left_layout, &beta,
                dst, output_layout, dst, output_layout, nullptr, nullptr, 0, stream);
        }
    }

    if (output_layout != nullptr) {
        api.destroy_layout(output_layout);
    }
    if (left_layout != nullptr) {
        api.destroy_layout(left_layout);
    }
    if (right_layout != nullptr) {
        api.destroy_layout(right_layout);
    }
    if (operation != nullptr) {
        api.destroy_operation(operation);
    }
    if (handle != nullptr) {
        api.destroy(handle);
    }
    return status;
}

bool multiply_checked(int64_t left, int64_t right, int64_t* product) {
    if (left < 0 || right < 0 ||
        (left != 0 && right > std::numeric_limits<int64_t>::max() / left)) {
        return false;
    }
    *product = left * right;
    return true;
}

/* K==0 时的输出清零（`cudaMemsetAsync`）：按 dtype 选元素宽度、校验
 * m*n*batch 乘法溢出、matrices==0 成功；返回 map_cuda_error。 */
int zero_output(
    int dtype_id, void* dst, int64_t m, int64_t n, int64_t batch,
    cudaStream_t stream) {
    int64_t elements = 0;
    int64_t matrices = 0;
    if (!multiply_checked(m, n, &elements) || !multiply_checked(elements, batch, &matrices)) {
        return QCD_STATUS_INVALID;
    }
    std::size_t element_size = 0;
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            element_size = sizeof(cuDoubleComplex);
            break;
        case QCD_DTYPE_COMPLEX64:
            element_size = sizeof(cuFloatComplex);
            break;
        case QCD_DTYPE_FLOAT64:
            element_size = sizeof(double);
            break;
        case QCD_DTYPE_FLOAT32:
            element_size = sizeof(float);
            break;
        default:
            return QCD_STATUS_INVALID;
    }
    if (matrices == 0) {
        return QCD_STATUS_OK;
    }
    if (static_cast<uint64_t>(matrices) > std::numeric_limits<std::size_t>::max() / element_size) {
        return QCD_STATUS_INVALID;
    }
    return map_cuda_error(cudaMemsetAsync(
        dst, 0, static_cast<std::size_t>(matrices) * element_size, stream));
}

/* ---- fused c128 -> c64 small-M transposed-B GEMM（输入主导混合精度首步） ----
 * 计算 C[M,N] (c64 row-major) = A[M,K] (c128 row-major) * B[N,K]^T (c128 row-major)。
 * 专为生产 "hjl,ekfl->hjekf" 这类形状：巨大右张量 B 读一次并同时在 shared 里窄化，
 * 不再产生整份 c64 副本（避免 4.1GB 读 + 2.05GB 写 + 2.05GB 读的 cast 流量）。
 * M 很小（<=16）时每线程负责一列，M 个复数累加器驻留寄存器。 */
constexpr int kFusedTileN = 256;
constexpr int kFusedTileK = 8;
constexpr int kFusedMaxM = 16;

template <int M>
__global__ void fused_c128_gemm_c64_kernel(const double2* __restrict__ a,
                                          const double2* __restrict__ b,
                                          float2* __restrict__ c,
                                          int64_t n, int64_t k) {
    __shared__ float2 b_tile[kFusedTileN][kFusedTileK + 1];
    __shared__ float2 a_tile[M][kFusedTileK];
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kFusedTileN;
    float acc_r[M];
    float acc_i[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc_r[m] = 0.0f;
        acc_i[m] = 0.0f;
    }
    const int64_t K = k;
    for (int64_t k0 = 0; k0 < K; k0 += kFusedTileK) {
        const int kt = static_cast<int>(K - k0 < kFusedTileK ? K - k0 : kFusedTileK);
        if (tid < M * kFusedTileK) {
            const int m = tid / kFusedTileK;
            const int kl = tid % kFusedTileK;
            if (kl < kt) {
                const double2 v = a[static_cast<int64_t>(m) * K + k0 + kl];
                a_tile[m][kl] = make_float2(static_cast<float>(v.x),
                                            static_cast<float>(v.y));
            }
        }
        for (int idx = tid; idx < kFusedTileN * kFusedTileK; idx += 256) {
            const int nl = idx / kFusedTileK;
            const int kl = idx % kFusedTileK;
            const int64_t col = n0 + nl;
            if (col < n && kl < kt) {
                const double2 v = b[col * K + k0 + kl];
                b_tile[nl][kl] = make_float2(static_cast<float>(v.x),
                                             static_cast<float>(v.y));
            }
        }
        __syncthreads();
        const int64_t col = n0 + tid;
        if (col < n) {
            for (int kl = 0; kl < kt; ++kl) {
                const float2 bv = b_tile[tid][kl];
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float2 av = a_tile[m][kl];
                    acc_r[m] += av.x * bv.x - av.y * bv.y;
                    acc_i[m] += av.x * bv.y + av.y * bv.x;
                }
            }
        }
        __syncthreads();
    }
    const int64_t col = n0 + tid;
    if (col < n) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            c[static_cast<int64_t>(m) * n + col] =
                make_float2(acc_r[m], acc_i[m]);
        }
    }
}

/* 融合首步 GEMM 启动器：grid=ceil(n/256)，每 block 256 线程；M 是模板参数
 * （1..16），使编译器把 M 个复数累加器完全放入寄存器并展开共享内存循环。
 * 参数网格不合法返回 INVALID，否则返回 launch 状态。 */
template <int M>
int launch_fused_c128_gemm(const double2* a, const double2* b, float2* c,
                           int64_t n, int64_t k, cudaStream_t stream) {
    const int64_t blocks = (n + kFusedTileN - 1) / kFusedTileN;
    if (blocks <= 0 || blocks > 2147483647LL) {
        return QCD_STATUS_INVALID;
    }
    fused_c128_gemm_c64_kernel<M><<<static_cast<unsigned int>(blocks),
                                    kFusedTileN, 0, stream>>>(a, b, c, n, k);
    return map_launch(cudaGetLastError());
}

/* 按 M=1..16 分派融合 kernel；M 不在范围返回 INVALID（外层已先检查 <=16，
 * 这里二次兜底）。 */
int dispatch_fused_c128_gemm(int m, const double2* a, const double2* b,
                             float2* c, int64_t n, int64_t k,
                             cudaStream_t stream) {
    switch (m) {
        case 1: return launch_fused_c128_gemm<1>(a, b, c, n, k, stream);
        case 2: return launch_fused_c128_gemm<2>(a, b, c, n, k, stream);
        case 3: return launch_fused_c128_gemm<3>(a, b, c, n, k, stream);
        case 4: return launch_fused_c128_gemm<4>(a, b, c, n, k, stream);
        case 5: return launch_fused_c128_gemm<5>(a, b, c, n, k, stream);
        case 6: return launch_fused_c128_gemm<6>(a, b, c, n, k, stream);
        case 7: return launch_fused_c128_gemm<7>(a, b, c, n, k, stream);
        case 8: return launch_fused_c128_gemm<8>(a, b, c, n, k, stream);
        case 9: return launch_fused_c128_gemm<9>(a, b, c, n, k, stream);
        case 10: return launch_fused_c128_gemm<10>(a, b, c, n, k, stream);
        case 11: return launch_fused_c128_gemm<11>(a, b, c, n, k, stream);
        case 12: return launch_fused_c128_gemm<12>(a, b, c, n, k, stream);
        case 13: return launch_fused_c128_gemm<13>(a, b, c, n, k, stream);
        case 14: return launch_fused_c128_gemm<14>(a, b, c, n, k, stream);
        case 15: return launch_fused_c128_gemm<15>(a, b, c, n, k, stream);
        case 16: return launch_fused_c128_gemm<16>(a, b, c, n, k, stream);
        default: return QCD_STATUS_INVALID;
    }
}

/* ---- batched color-basis contraction (double, GPU 融合) ----
 * C[N,batch,M] = A[batch,M,K] @ B[N,batch,K]^T，全部 c128 row-major。
 * 对应 ``zyxcd,nzyxd->nzyxc``（batch=zyx 格点，M=c，N=n，K=d）这类色基顶点收缩：
 * 每个线程处理固定 batch 下 kBasisRowsPerThread 个 N 行，A 的小块只读一次并在寄存器
 * 中跨 N 复用（减少 A 的 L2/指令流量），再逐行算 M 个输出。 */
constexpr int kBasisThreads = 256;
constexpr int kBasisRowsPerThread = 8;

template <int M, int K>
__global__ void batched_basis_c128_kernel(const double2* __restrict__ a,
                                          const double2* __restrict__ b,
                                          double2* __restrict__ c,
                                          int64_t batch, int64_t n) {
    const int64_t col = static_cast<int64_t>(blockIdx.x) * kBasisThreads + threadIdx.x;
    if (col >= batch) {
        return;
    }
    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kBasisRowsPerThread;
    const double2* ap = a + col * static_cast<int64_t>(M * K);
    double2 av[M * K];
#pragma unroll
    for (int i = 0; i < M * K; ++i) {
        av[i] = ap[i];
    }
#pragma unroll
    for (int r = 0; r < kBasisRowsPerThread; ++r) {
        const int64_t row = row0 + r;
        if (row >= n) {
            break;
        }
        const int64_t pair = row * batch + col;
        const double2* bp = b + pair * static_cast<int64_t>(K);
        double2* cp = c + pair * static_cast<int64_t>(M);
        double2 bv[K];
#pragma unroll
        for (int k = 0; k < K; ++k) {
            bv[k] = bp[k];
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            double re = 0.0;
            double im = 0.0;
#pragma unroll
            for (int k = 0; k < K; ++k) {
                const double2 x = av[m * K + k];
                const double2 y = bv[k];
                re += x.x * y.x - x.y * y.y;
                im += x.x * y.y + x.y * y.x;
            }
            cp[m] = make_double2(re, im);
        }
    }
}

/* 色基融合 kernel 启动器：grid=(ceil(batch/256), ceil(n/8))；每个线程固定
 * batch 列、循环 8 个 N 行复用寄存器中的 M×K 个 A 元素。检查 grid x/y 范围
 * （y<=65535）；x/ n 非法返回 INVALID。 */
template <int M, int K>
int launch_basis_c128(const double2* a, const double2* b, double2* c,
                      int64_t batch, int64_t n, cudaStream_t stream) {
    const int64_t blocks_x = (batch + kBasisThreads - 1) / kBasisThreads;
    const int64_t blocks_y =
        (n + kBasisRowsPerThread - 1) / kBasisRowsPerThread;
    if (blocks_x <= 0 || blocks_x > 2147483647LL || n <= 0 ||
        blocks_y <= 0 || blocks_y > 65535) {
        return QCD_STATUS_INVALID;
    }
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(blocks_y));
    batched_basis_c128_kernel<M, K><<<grid, kBasisThreads, 0, stream>>>(
        a, b, c, batch, n);
    return map_launch(cudaGetLastError());
}

/* 二级分派：固定 M 后按 K=1..4 选择模板实例（色基 K=d<=4）。 */
template <int M>
int launch_basis_c128_k(const double2* a, const double2* b, double2* c,
                        int64_t batch, int64_t n, int k, cudaStream_t stream) {
    switch (k) {
        case 1: return launch_basis_c128<M, 1>(a, b, c, batch, n, stream);
        case 2: return launch_basis_c128<M, 2>(a, b, c, batch, n, stream);
        case 3: return launch_basis_c128<M, 3>(a, b, c, batch, n, stream);
        case 4: return launch_basis_c128<M, 4>(a, b, c, batch, n, stream);
        default: return QCD_STATUS_INVALID;
    }
}

/* 按 M=1..4 分派（K 在 `launch_basis_c128_k` 再分派）；越界返回 INVALID。 */
int dispatch_basis_c128(int m, int k, const double2* a, const double2* b,
                        double2* c, int64_t batch, int64_t n,
                        cudaStream_t stream) {
    switch (m) {
        case 1: return launch_basis_c128_k<1>(a, b, c, batch, n, k, stream);
        case 2: return launch_basis_c128_k<2>(a, b, c, batch, n, k, stream);
        case 3: return launch_basis_c128_k<3>(a, b, c, batch, n, k, stream);
        case 4: return launch_basis_c128_k<4>(a, b, c, batch, n, k, stream);
        default: return QCD_STATUS_INVALID;
    }
}

}  // namespace

/* 导出扩展（`_mixed.py` 首步融合转换）：计算
 *   C[M,N] (c64 row-major) = A[M,K] (c128 row-major) * B[N,K]^T (c128 row-major)
 * 要求 M<=16、N/K>0、M/N/K 可由 long long 传入（kernel 内部按 int64 索引）；
 * A/B/C 分别要求 16/16/8 字节对齐，否则返回 1；成功返回 0。此入口不走
 * cuBLAS，直接在 shared 中把 c128 窄化到 c64 并做 M 路寄存器累加，避免整份
 * c64 副本流量。异常边界捕获返回 3。 */
extern "C" QCD_CUDA_DEDICATED_API int qcd_cuda_fused_c128_gemm(
    const void* a,
    const void* b,
    void* c,
    long long m,
    long long n,
    long long k,
    void* stream) {
    try {
        if (a == nullptr || b == nullptr || c == nullptr || m <= 0 || n <= 0 ||
            k <= 0 || m > kFusedMaxM) {
            return QCD_STATUS_INVALID;
        }
        const std::uintptr_t bits_a = reinterpret_cast<std::uintptr_t>(a);
        const std::uintptr_t bits_b = reinterpret_cast<std::uintptr_t>(b);
        const std::uintptr_t bits_c = reinterpret_cast<std::uintptr_t>(c);
        if ((bits_a % 16u) != 0 || (bits_b % 16u) != 0 || (bits_c % 8u) != 0) {
            return QCD_STATUS_INVALID;
        }
        return dispatch_fused_c128_gemm(
            static_cast<int>(m), reinterpret_cast<const double2*>(a),
            reinterpret_cast<const double2*>(b), reinterpret_cast<float2*>(c), n, k,
            reinterpret_cast<cudaStream_t>(stream));
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出扩展（`_mixed.py` declined 批处理色基收缩）：计算
 *   C[N,batch,M] = A[batch,M,K] @ B[N,batch,K]^T（均 c128 row-major）
 * 要求 batch>0、m/k∈[1,4]、0<n<=65535；A/B/C 16 字节对齐；校验所有
 * batch/m/n/k 乘积不溢出 int64。成功返回 0，参数/对齐错误 1，launch 错误
 * 2/3。注意此布局中 C 的物理序为 [N][batch][M]，与通用 GEMM 的归一化
 * 输出不同；由 Python 侧仅在该模式匹配时下发。 */
extern "C" QCD_CUDA_DEDICATED_API int qcd_cuda_batched_basis_c128(
    const void* a,
    const void* b,
    void* c,
    long long batch,
    long long m,
    long long n,
    long long k,
    void* stream) {
    try {
        if (a == nullptr || b == nullptr || c == nullptr || batch <= 0 || m <= 0 ||
            n <= 0 || n > 65535 || k <= 0 || m > 4 || k > 4) {
            return QCD_STATUS_INVALID;
        }
        const std::uintptr_t bits_a = reinterpret_cast<std::uintptr_t>(a);
        const std::uintptr_t bits_b = reinterpret_cast<std::uintptr_t>(b);
        const std::uintptr_t bits_c = reinterpret_cast<std::uintptr_t>(c);
        if ((bits_a % 16u) != 0 || (bits_b % 16u) != 0 || (bits_c % 16u) != 0) {
            return QCD_STATUS_INVALID;
        }
        const int64_t max_i64 = std::numeric_limits<int64_t>::max();
        const int64_t m64 = static_cast<int64_t>(m);
        const int64_t n64 = static_cast<int64_t>(n);
        const int64_t k64 = static_cast<int64_t>(k);
        const int64_t b64 = static_cast<int64_t>(batch);
        if (b64 > max_i64 / (m64 * k64) || n64 > max_i64 / b64 ||
            b64 > max_i64 / n64 || n64 * b64 > max_i64 / k64 ||
            n64 * b64 > max_i64 / m64) {
            return QCD_STATUS_INVALID;
        }
        return dispatch_basis_c128(
            static_cast<int>(m), static_cast<int>(k),
            reinterpret_cast<const double2*>(a),
            reinterpret_cast<const double2*>(b),
            reinterpret_cast<double2*>(c), b64, n64,
            reinterpret_cast<cudaStream_t>(stream));
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* ---- inner-product contraction (double, GPU 融合) ----
 * C[rows_a,rows_b] = A[rows_a,k] @ B[rows_b,k]^T，全部 c128 row-major。
 * 对应 ``nzyxc,mzyxc->nm`` 这类模式内积：8×8 输出块、K_TILE=64、每输出 4 路
 * K 线程分组（256 线程/block，64 blocks 填满 DCU），shared 分 real/imag 避免
 * bank conflict，barriers 从 384 降到 ~98。 */
constexpr int kInnerTile = 8;
constexpr int kInnerK = 64;
constexpr int kInnerParts = 4;
constexpr int kInnerThreads = kInnerTile * kInnerTile * kInnerParts;

__global__ void inner_contract_c128_kernel(const double2* __restrict__ a,
                                           const double2* __restrict__ b,
                                           double2* __restrict__ c,
                                           int64_t rows_a, int64_t rows_b,
                                           int64_t k) {
    __shared__ double a_re[kInnerTile][kInnerK + 1];
    __shared__ double a_im[kInnerTile][kInnerK + 1];
    __shared__ double b_re[kInnerTile][kInnerK + 1];
    __shared__ double b_im[kInnerTile][kInnerK + 1];
    __shared__ double red_re[kInnerParts][kInnerTile * kInnerTile];
    __shared__ double red_im[kInnerParts][kInnerTile * kInnerTile];
    const int tid = static_cast<int>(threadIdx.x);
    const int out = tid & (kInnerTile * kInnerTile - 1);
    const int part = tid / (kInnerTile * kInnerTile);
    const int tr = out / kInnerTile;
    const int tc = out % kInnerTile;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * kInnerTile + tr;
    const int64_t col = static_cast<int64_t>(blockIdx.x) * kInnerTile + tc;
    const bool valid = row < rows_a && col < rows_b;
    double re = 0.0;
    double im = 0.0;
    for (int64_t k0 = 0; k0 < k; k0 += kInnerK) {
        const int kt = static_cast<int>(k - k0 < kInnerK ? k - k0 : kInnerK);
        /* 8×64=512 元素，256 线程各装 2 个（A/B 同）。 */
        for (int idx = tid; idx < kInnerTile * kInnerK; idx += kInnerThreads) {
            const int t = idx / kInnerK;
            const int kk = idx % kInnerK;
            if (kk < kt) {
                const int64_t arow = static_cast<int64_t>(blockIdx.y) * kInnerTile + t;
                if (arow < rows_a) {
                    const double2 av = a[arow * k + k0 + kk];
                    a_re[t][kk] = av.x;
                    a_im[t][kk] = av.y;
                }
                const int64_t brow = static_cast<int64_t>(blockIdx.x) * kInnerTile + t;
                if (brow < rows_b) {
                    const double2 bv = b[brow * k + k0 + kk];
                    b_re[t][kk] = bv.x;
                    b_im[t][kk] = bv.y;
                }
            }
        }
        __syncthreads();
        if (valid) {
            for (int kk = part; kk < kt; kk += kInnerParts) {
                const double ar = a_re[tr][kk];
                const double ai = a_im[tr][kk];
                const double br = b_re[tc][kk];
                const double bi = b_im[tc][kk];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
        }
        __syncthreads();
    }
    red_re[part][out] = re;
    red_im[part][out] = im;
    __syncthreads();
    if (part == 0 && valid) {
        double sr = red_re[0][out];
        double si = red_im[0][out];
        for (int p = 1; p < kInnerParts; ++p) {
            sr += red_re[p][out];
            si += red_im[p][out];
        }
        c[row * rows_b + col] = make_double2(sr, si);
    }
}

/* 内积 kernel 启动器：grid=(ceil(rows_b/8), ceil(rows_a/8))，要求两维
 * <=65535；block 固定 256 线程（8*8*4）。越界返回 INVALID。 */
int dispatch_inner_contract_c128(const double2* a, const double2* b,
                                 double2* c, int64_t rows_a, int64_t rows_b,
                                 int64_t k, cudaStream_t stream) {
    const int64_t blocks_x = (rows_b + kInnerTile - 1) / kInnerTile;
    const int64_t blocks_y = (rows_a + kInnerTile - 1) / kInnerTile;
    if (blocks_x <= 0 || blocks_x > 65535 || blocks_y <= 0 || blocks_y > 65535) {
        return QCD_STATUS_INVALID;
    }
    dim3 grid(static_cast<unsigned int>(blocks_x), static_cast<unsigned int>(blocks_y));
    inner_contract_c128_kernel<<<grid, kInnerThreads, 0, stream>>>(
        a, b, c, rows_a, rows_b, k);
    return map_launch(cudaGetLastError());
}

/* 导出扩展（`_mixed.py` 小输出重叠内积）：计算
 *   C[rows_a,rows_b] = A[rows_a,k] @ B[rows_b,k]^T（均 c128 row-major）
 * 要求三指针 16 字节对齐、rows_a/rows_b/k>0 且乘积不溢出 int64；返回 0 成功，
 * 1 参数/对齐错误，2/3 为显存/内部错误。8×8 输出 tile + K_TILE=64 + 4 路 K
 * 分组（256 线程/block），shared 分行存实/虚部避免 bank conflict。 */
extern "C" QCD_CUDA_DEDICATED_API int qcd_cuda_inner_contract_c128(
    const void* a,
    const void* b,
    void* c,
    long long rows_a,
    long long rows_b,
    long long k,
    void* stream) {
    try {
        if (a == nullptr || b == nullptr || c == nullptr || rows_a <= 0 ||
            rows_b <= 0 || k <= 0) {
            return QCD_STATUS_INVALID;
        }
        const std::uintptr_t bits_a = reinterpret_cast<std::uintptr_t>(a);
        const std::uintptr_t bits_b = reinterpret_cast<std::uintptr_t>(b);
        const std::uintptr_t bits_c = reinterpret_cast<std::uintptr_t>(c);
        if ((bits_a % 16u) != 0 || (bits_b % 16u) != 0 || (bits_c % 16u) != 0) {
            return QCD_STATUS_INVALID;
        }
        const int64_t max_i64 = std::numeric_limits<int64_t>::max();
        if (rows_a > max_i64 / k || rows_b > max_i64 / k ||
            rows_a > max_i64 / rows_b) {
            return QCD_STATUS_INVALID;
        }
        return dispatch_inner_contract_c128(
            reinterpret_cast<const double2*>(a),
            reinterpret_cast<const double2*>(b),
            reinterpret_cast<double2*>(c),
            static_cast<int64_t>(rows_a), static_cast<int64_t>(rows_b),
            static_cast<int64_t>(k), reinterpret_cast<cudaStream_t>(stream));
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出固定步表入口（ABI 见 einsum_dedicated.h）：设备指针与 v1 字节流；
 * 当前 stream 必须为 nullptr。异常兜底 `bad_alloc` -> 2，其它 -> 3；其余
 * 返回值由 `apply_dedicated` 给出（0/1/2/3/4，4 表示上层可回落）。 */
extern "C" QCD_CUDA_DEDICATED_API int qcd_cuda_dedicated_apply(
    const void* steps,
    long long steps_len,
    void* const* operands,
    int n_operands,
    void* out,
    int dtype_id,
    void* stream) {
    try {
        return apply_dedicated(steps, steps_len, operands, n_operands, out, dtype_id, stream);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* 导出能力查询：返回 bit(dtype_id) 掩码（bit0 complex128、bit1 complex64、
 * bit2 float64、bit3 float32），仅当该 dtype 的 base 与 StridedBatched
 * cuBLAS 符号均可见时置位。只读符号表、不创建设备上下文，无卡返回 0；
 * 任何异常返回 0。Python `_kernel_cuda.dedicated_dtypes()` 用它裁剪白名单。 */
extern "C" QCD_CUDA_DEDICATED_API int qcd_cuda_dedicated_dtypes(void) {
    try {
        return dtype_mask();
    } catch (...) {
        return 0;
    }
}

/* ------------------------------------- 搬运 / 归约 / GEMM provider 入口
 * 本 TU 是这四个 provider 的唯一消费者（上方 run_typed 用 qcd_cuda_permute
 * 做 pack/unpack），实现与消费者同居一处；接口声明仍由
 * include/einsum_cuda.h 冻结，apply_contract.cu 跨 TU 调用不变。 */
/* provider 导出（hidden visibility，供 `apply_contract.cu` 与固定步表执行器
 * 调用，不进入动态符号表）：`qcd_cuda_permute` 按 spec 做同宽设备端 gather/
 * pack。先校验 spec（shape 乘积==elements、stride 非负、rank 上限），再要求
 * 非零元素时 src/dst 非空；按 dtype_id 分派到 `launch_pack<T>`（四类 IEEE
 * 精度，复数按 8/16 B 整元素搬运）。返回 0/1/2/3。 */
extern "C" QCD_CUDA_LOCAL int qcd_cuda_permute(
    int dtype_id, const void* src, void* dst, qcd_cuda_copy_spec spec,
    cudaStream_t stream) {
    if (!valid_copy_spec(spec)) {
        return QCD_STATUS_INVALID;
    }
    if (spec.elements > 0 && (src == nullptr || dst == nullptr)) {
        return QCD_STATUS_INVALID;
    }
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            return launch_pack<cuDoubleComplex>(src, dst, spec, stream);
        case QCD_DTYPE_COMPLEX64:
            return launch_pack<cuFloatComplex>(src, dst, spec, stream);
        case QCD_DTYPE_FLOAT64:
            return launch_pack<double>(src, dst, spec, stream);
        case QCD_DTYPE_FLOAT32:
            return launch_pack<float>(src, dst, spec, stream);
        default:
            return QCD_STATUS_INVALID;
    }
}

/* provider 导出：逐元素乘；校验 hadamard spec 与空指针后按 dtype 启动
 * `hadamard_kernel<T>`（grid-stride，每元素一次复数/实数乘法）。 */
extern "C" QCD_CUDA_LOCAL int qcd_cuda_hadamard(
    int dtype_id, const void* left, const void* right, void* dst,
    qcd_cuda_hadamard_spec spec, cudaStream_t stream) {
    if (!valid_hadamard_spec(spec)) {
        return QCD_STATUS_INVALID;
    }
    if (spec.elements > 0 && (left == nullptr || right == nullptr || dst == nullptr)) {
        return QCD_STATUS_INVALID;
    }
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            return launch_hadamard<cuDoubleComplex>(left, right, dst, spec, stream);
        case QCD_DTYPE_COMPLEX64:
            return launch_hadamard<cuFloatComplex>(left, right, dst, spec, stream);
        case QCD_DTYPE_FLOAT64:
            return launch_hadamard<double>(left, right, dst, spec, stream);
        case QCD_DTYPE_FLOAT32:
            return launch_hadamard<float>(left, right, dst, spec, stream);
        default:
            return QCD_STATUS_INVALID;
    }
}

/* provider 导出：任意轴归约；校验 reduce spec（输出/归约形状乘积与元素数
 * 一致、stride 非负）与空指针后按 dtype 启动 `reduce_kernel<T>`。 */
extern "C" QCD_CUDA_LOCAL int qcd_cuda_reduce(
    int dtype_id, const void* src, void* dst, qcd_cuda_reduce_spec spec,
    cudaStream_t stream) {
    if (!valid_reduce_spec(spec)) {
        return QCD_STATUS_INVALID;
    }
    if (spec.output_elements > 0 && (src == nullptr || dst == nullptr)) {
        return QCD_STATUS_INVALID;
    }
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            return launch_reduce<cuDoubleComplex>(src, dst, spec, stream);
        case QCD_DTYPE_COMPLEX64:
            return launch_reduce<cuFloatComplex>(src, dst, spec, stream);
        case QCD_DTYPE_FLOAT64:
            return launch_reduce<double>(src, dst, spec, stream);
        case QCD_DTYPE_FLOAT32:
            return launch_reduce<float>(src, dst, spec, stream);
        default:
            return QCD_STATUS_INVALID;
    }
}

/* provider 导出：行主序 batched GEMM（`C[b,m,n] = A[b,m,k] * B[b,k,n]`）。
 * 校验 handle、非负尺寸与 INT_MAX 上限；m/n/batch 任一为 0 直接成功；k==0
 * 走 `zero_output`（cudaMemsetAsync）清零；否则要求 A/B/C 非空，计算三个
 * 元素 stride（m*k / k*n / m*n）并设置 handle 的 stream 与 PointerMode=HOST。
 * 映射到 cuBLAS：等价于列主序
 *   `C^T(n×m) = B^T(n×k) · A^T(k×m)`
 * 因此调用 `cublasXgemmStridedBatched(OP_T, OP_N, n, m, k, ..., right,
 * lda=k, stride_right, left, ldb=k, stride_left, ..., dst, ldc=n, stride_dst,
 * batch)`。若返回 `CUBLAS_STATUS_NOT_SUPPORTED`，尝试
 * `cublas_lt_batched_gemm` 回退（动态加载 cuBLASLt）；结果经
 * `map_cublas_status` 映射（成功 0、分配失败 2、其它 3）。 */
extern "C" QCD_CUDA_LOCAL int qcd_cuda_batched_gemm(
    int dtype_id,
    cublasHandle_t handle,
    const void* left,
    const void* right,
    void* dst,
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t batch,
    cudaStream_t stream) {
    if (handle == nullptr || m < 0 || n < 0 || k < 0 || batch < 0 ||
        m > std::numeric_limits<int>::max() || n > std::numeric_limits<int>::max() ||
        k > std::numeric_limits<int>::max() || batch > std::numeric_limits<int>::max()) {
        return QCD_STATUS_INVALID;
    }
    if (m == 0 || n == 0 || batch == 0) {
        return QCD_STATUS_OK;
    }
    if (k == 0) {
        if (dst == nullptr) {
            return QCD_STATUS_INVALID;
        }
        return zero_output(dtype_id, dst, m, n, batch, stream);
    }
    if (left == nullptr || right == nullptr || dst == nullptr) {
        return QCD_STATUS_INVALID;
    }

    const int cublas_m = static_cast<int>(n);
    const int cublas_n = static_cast<int>(m);
    const int cublas_k = static_cast<int>(k);
    const int cublas_batch = static_cast<int>(batch);
    int64_t stride_left = 0;
    int64_t stride_right = 0;
    int64_t stride_dst = 0;
    if (!multiply_checked(m, k, &stride_left) ||
        !multiply_checked(k, n, &stride_right) ||
        !multiply_checked(m, n, &stride_dst)) {
        return QCD_STATUS_INVALID;
    }

    int status = map_cublas_status(cublasSetStream(handle, stream));
    if (status != QCD_STATUS_OK) {
        return status;
    }
    status = map_cublas_status(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    if (status != QCD_STATUS_OK) {
        return status;
    }

    cublasStatus_t result = CUBLAS_STATUS_NOT_INITIALIZED;
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128: {
            const cuDoubleComplex alpha = make_cuDoubleComplex(1.0, 0.0);
            const cuDoubleComplex beta = make_cuDoubleComplex(0.0, 0.0);
            result = cublasZgemmStridedBatched(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                cublas_m,
                cublas_n,
                cublas_k,
                &alpha,
                static_cast<const cuDoubleComplex*>(right),
                cublas_k,
                stride_right,
                static_cast<const cuDoubleComplex*>(left),
                cublas_k,
                stride_left,
                &beta,
                static_cast<cuDoubleComplex*>(dst),
                cublas_m,
                stride_dst,
                cublas_batch);
            break;
        }
        case QCD_DTYPE_COMPLEX64: {
            const cuFloatComplex alpha = make_cuFloatComplex(1.0f, 0.0f);
            const cuFloatComplex beta = make_cuFloatComplex(0.0f, 0.0f);
            result = cublasCgemmStridedBatched(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                cublas_m,
                cublas_n,
                cublas_k,
                &alpha,
                static_cast<const cuFloatComplex*>(right),
                cublas_k,
                stride_right,
                static_cast<const cuFloatComplex*>(left),
                cublas_k,
                stride_left,
                &beta,
                static_cast<cuFloatComplex*>(dst),
                cublas_m,
                stride_dst,
                cublas_batch);
            break;
        }
        case QCD_DTYPE_FLOAT64: {
            const double alpha = 1.0;
            const double beta = 0.0;
            result = cublasDgemmStridedBatched(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                cublas_m,
                cublas_n,
                cublas_k,
                &alpha,
                static_cast<const double*>(right),
                cublas_k,
                stride_right,
                static_cast<const double*>(left),
                cublas_k,
                stride_left,
                &beta,
                static_cast<double*>(dst),
                cublas_m,
                stride_dst,
                cublas_batch);
            break;
        }
        case QCD_DTYPE_FLOAT32: {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            result = cublasSgemmStridedBatched(
                handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                cublas_m,
                cublas_n,
                cublas_k,
                &alpha,
                static_cast<const float*>(right),
                cublas_k,
                stride_right,
                static_cast<const float*>(left),
                cublas_k,
                stride_left,
                &beta,
                static_cast<float*>(dst),
                cublas_m,
                stride_dst,
                cublas_batch);
            break;
        }
        default:
            return QCD_STATUS_INVALID;
    }
    if (result == CUBLAS_STATUS_NOT_SUPPORTED) {
        result = cublas_lt_batched_gemm(
            dtype_id, left, right, dst, m, n, k, batch,
            stride_left, stride_right, stride_dst, stream);
    }
    return map_cublas_status(result);
}
