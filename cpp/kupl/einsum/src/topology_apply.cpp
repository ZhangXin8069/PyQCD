/*
 * ============================================================================
 * topology_apply.cpp — KUPL 多操作数拓扑入口（编译期步表执行器）
 * ============================================================================
 *
 * 一、文件职责
 *   实现 `qcd_kupl_topology_apply`：接收一条 version-2 执行计划字节流或
 *   结构等价计划，解析后用**规范标签签名**查询编译期 per-拓扑步表
 *   （`topology_kernels.inc` / `topology_gemm.h`），命中的整条收缩一次性交给
 *   参数化 GEMM 执行器；未命中或任何不适配返回 `QCD_TOPOLOGY_UNSUPPORTED(4)`。
 *   本入口**没有**“回落通用 version-2 执行器”的第二条路线。
 *
 * 二、在原生收缩栈中的位置
 *   - 计划格式与解析：`einsum_runtime.h` + `src/runtime.cpp`
 *     （与 `applyContractQcd` 共用同一解析器）；本文件只做头部快速校验、
 *     规范签名重建与步表分派。
 *   - 步表：`topology_kernels.inc` 由 `pyqcd/testing/_topology_kernel_gen.py`
 *     生成（以 `.gz` 入库，`make.sh` 编译前解压）；若生成物缺失则
 *     `PYQCD_TOPO_STEP_TABLE=0`，整条入口 fail closed 返回 4。
 *   - 数值执行：`topology_gemm.h::run_v3`（由生成物 include 引入），内部使用
 *     `block_pool()` 复用中间缓冲并按 dtype 实例化 `{s,d,c,z}gemm`。
 *   - Python：`pyqcd/einsum/_kernel_kupl.py::try_topology_apply` 通过
 *     `kupl/einsum.py` 的 ctypes 表（`_SIGNATURES`）绑定并下发；计划字节由
 *     `_native_plan.py` 生成，offsets 用于免拷贝指向大张量切片。
 *
 * 三、输入/输出 / ABI / 错误码
 *   - 参数：plan/plan_len（字节流，必须与头部 total_bytes 相等且 <=1 GiB）、
 *     operands（主机地址数组，长度 n_operands==头部 num_inputs）、
 *     operand_offsets（可选字节偏移，NULL 表示全 0）、out（C 行主序连续
 *     输出缓冲，调用方分配）、dtype_id（必须与头部一致，不做隐式转换）。
 *   - 返回：0 成功；1 参数/头部/偏移溢出/地址非法；2 内存不足；3 内部错误；
 *     4 计划不由本入口服务（解析失败、arity>2、重复下标、无步骤、无步表、
 *        签名/摘要不匹配、缺复数 BLAS 符号等）。
 *   - 失败关闭：任何非 0 返回值都不得视为 out 已写。
 *
 * 四、关键实现点
 *   - `header_matches` 在进入完整解析前先校验 magic/version/total_bytes、
 *     num_inputs、dtype、reserved 与 num_symbols/output_ndim 范围；
 *   - `build_canonical_signature` 模拟活表 pop/append 语义（先降序删位置，
 *     再追加新槽），把每一步的输入标签映射回稳定输入槽号，最终生成
 *     “标签归一化 + `->` + 输出标签”的规范签名（最多 36 个 base36 字符）；
 *   - `run_specialized` 按 dtype 选 `elem_kind`，检查复数 BLAS 符号是否齐备
 *     （`complex_complete()`，KUPL 构建期已强制 BLAS 存在，此分支为防御性），
 *     用 FNV-1a 64 位哈希查 `topology_table::topo_find` 并核对签名文本与
 *     arity/out_rank/record version==3 及 sizes 范围，再调用 `run_v3`；
 *   - 失败/命中原因可通过 `PYQCD_EINSUM_TOPOLOGY_TRACE` 输出到 stderr。
 *
 * 五、注意事项
 *   - 入口自身无可变全局状态；`block_pool()` 与 CBLAS 句柄由各自互斥量 /
 *     `std::call_once` 保护；OpenMP 线程数由调用方/BLAS 控制。
 *   - `operand_offsets` 的溢出检查用 `int64` 地址加偏移的边界判断，
 *     防止回绕到非法地址。
 *   - 当前只支持四类 IEEE dtype；不支持混合精度伪 dtype、外部流、跨设备。
 */

#include "einsum_topology.h"

#include "einsum_runtime.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

/* per-拓扑 GEMM 步表（由 pyqcd/testing/_topology_kernel_gen.py 生成）。生成物自带
 * 执行器头，因此这里只需要在 parse 之后按"规范指纹"查表即可。
 *
 * 生成物以 ``topology_kernels.inc.gz`` 入库，``make.sh`` 在编译前解压，因此
 * 正常构建里这个头一定存在。真的缺了它时**整条 topology 入口不可用**（每次调用
 * 都返回 ``QCD_TOPOLOGY_UNSUPPORTED``）——不再有"交给 version-2 通用执行器"的
 * 回落，理由见 einsum_topology.h 的"只有一条执行路线"一节。
 * 生成命令：``python -m pyqcd.testing._topology_kernel_gen``。 */
#if defined(__has_include)
#if __has_include("topology_kernels.inc")
#include "topology_kernels.inc"
#define PYQCD_TOPO_STEP_TABLE 1
#endif
#endif
#ifndef PYQCD_TOPO_STEP_TABLE
#define PYQCD_TOPO_STEP_TABLE 0
#endif

namespace {

constexpr std::size_t kHeaderBytes = 9 * sizeof(int32_t);
constexpr uint64_t kMaxPlanBytes = uint64_t(1) << 30;
constexpr int32_t kMaxInputs = 1 << 16;

/* version-2 计划头（9 × int32）；`reserved` 必须为 0。用 memcpy 读取，避免
 * 调用方缓冲未对齐时触发 UB；`static_assert` 固定大小 36 字节。 */
struct PlanHeader {
    int32_t magic;
    int32_t version;
    int32_t total_bytes;
    int32_t num_inputs;
    int32_t num_steps;
    int32_t num_symbols;
    int32_t output_ndim;
    int32_t dtype_id;
    int32_t reserved;
};

static_assert(sizeof(PlanHeader) == kHeaderBytes, "version-2 header is nine int32 words");

bool read_header(const void* plan, std::size_t plan_len, PlanHeader* header) {
    if (plan == nullptr || header == nullptr || plan_len < kHeaderBytes) {
        return false;
    }
    std::memcpy(header, plan, kHeaderBytes);
    return true;
}

/* 头部是全量校验的第一道闸：长度、dtype 与操作数个数必须和实际入参逐项一致，
 * 否则连 parse_execution_plan 都不必进。 */
bool header_matches(const PlanHeader& header, long long plan_len, int n_operands,
                    int dtype_id) {
    if (header.magic != static_cast<int32_t>(pyqcd_einsum::kExecutionMagic)) {
        return false;
    }
    if (header.version != static_cast<int32_t>(pyqcd_einsum::kExecutionVersion)) {
        return false;
    }
    if (header.total_bytes <= 0 ||
        static_cast<uint64_t>(header.total_bytes) > kMaxPlanBytes ||
        static_cast<uint64_t>(header.total_bytes) != static_cast<uint64_t>(plan_len)) {
        return false;
    }
    if (header.num_inputs != n_operands) {
        return false;
    }
    /* 精度口径：dtype 由调用方显式给出，必须与计划头一致，绝不隐式转换。 */
    if (header.dtype_id != dtype_id) {
        return false;
    }
    if (header.reserved != 0 || header.num_symbols < 0 || header.output_ndim < 0) {
        return false;
    }
    return true;
}

/* 有符号 64 位地址加字节偏移，正负两个方向都检查溢出；成功写 `*result`。 */
bool add_offset(int64_t base, int64_t offset, int64_t* result) {
    if (offset > 0 && base > std::numeric_limits<int64_t>::max() - offset) {
        return false;
    }
    if (offset < 0 && base < std::numeric_limits<int64_t>::min() - offset) {
        return false;
    }
    *result = base + offset;
    return true;
}

/* ---------------------------------------------------------------- 特化派发
 *
 * 计划字节流里没有方程字面量，但**结构**是完整的：每个操作数的指标序列加上
 * 输出指标序列。把指标按"全式首次出现顺序"重新编号就得到与生成期一致的规范
 * 签名（``0123,4567,01,45,23,67->``），字母改名等价式因此自动命中；操作数顺序
 * 不同则签名不同，保守回落到通用路径。
 *
 * 只在"全部轴长相同（= dim）"时才走特化：步表把每根轴的步长写成 dim 的幂，
 * 广播（轴长 1）或不等长输入都不在这个前提内。
 */
/* 步表查询失败/执行失败的内部标记（注意不是对外状态码；调用方统一转
 * QCD_TOPOLOGY_UNSUPPORTED）。`kMaxSizes` 给 `execution.sizes` 的栈上拷贝
 * 固定上限（语料最多 27 个 label，留足余量；超过即 fail closed）。 */
constexpr int kSpecializedMiss = -1;
/* ``ExecutionPlan.sizes`` 的上限：语料实测最多 27 个 label，留足余量。 */
constexpr int kMaxSizes = 256;
#if PYQCD_TOPO_STEP_TABLE
constexpr char kSignatureDigits[] = "0123456789abcdefghijklmnopqrstuvwxyz";

/* FNV-1a 64 位字符串哈希，用于查 `topology_table::topo_find`；生成端使用
 * 同一常数与算法。哈希碰撞由调用方再比较 `signature` 原文兜底。 */
uint64_t signature_hash(const std::string& text) {
    uint64_t value = 0xCBF29CE484222325ULL;
    for (char ch : text) {
        value ^= static_cast<uint8_t>(ch);
        value *= 0x100000001B3ULL;
    }
    return value;
}


/* 从解析后的 ExecutionPlan 重建“字母无关”的规范签名：
 *   - 输入槽按其稳定编号（0..num_inputs-1）收集标签序列；计划里的 positions
 *     是动态活表下标，本函数模拟相同的降序 pop + append 规则把位置翻译回
 *     稳定槽号（<0 表示中间结果，不参与输入签名）；
 *   - 同一稳定槽在不同步骤中若出现必须标签一致；
 *   - 输出签名为 `labels0,labels1,...->output_labels`，标签数字 0..35 映射为
 *     `0-9a-z`（kSignatureDigits），任何 label>=36 视为不匹配。
 * 返回 false 表示结构不满足步表模型（缺输入、标签不一致、position 越界等），
 * 调用方按 UNSUPPORTED 处理。 */
bool build_canonical_signature(const pyqcd_einsum::ExecutionPlan& execution,
                               std::string* signature) {
    const std::size_t inputs = execution.input_shapes.size();
    std::vector<std::vector<int32_t>> labels(inputs);
    std::vector<char> seen(inputs, 0);
    /* 计划里的 positions 是**活表下标**：每一步先按降序弹掉被收缩的两个槽，再把
     * 结果压回表尾，所以同一个下标在不同步骤里指向不同张量。这里先按同样的
     * pop/append 序列把它们翻译回稳定的槽号（>= 0 是输入，< 0 是中间结果），
     * 否则第二步起就会把中间结果的指标当成某个输入项的指标。
     *
     * 输入项的指标序列必须逐位一致：plan 的 symbol 编号按"输入项首次出现顺序"
     * 分配，因此这个签名与生成期（pyqcd.testing._topology_kernel_gen）的规范签名
     * 逐字节相同，字母改名等价式也会命中同一条记录。 */
    std::vector<int32_t> live(inputs, 0);
    for (std::size_t index = 0; index < inputs; ++index) {
        live[index] = static_cast<int32_t>(index);
    }
    for (const pyqcd_einsum::ExecutionStep& step : execution.steps) {
        if (step.positions.size() != step.inputs.size()) {
            return false;
        }
        for (std::size_t index = 0; index < step.positions.size(); ++index) {
            const int32_t position = step.positions[index];
            if (position < 0 || static_cast<std::size_t>(position) >= live.size()) {
                return false;
            }
            const pyqcd_einsum::TensorMeta& meta = step.inputs[index];
            if (meta.labels.size() != meta.shape.size()) {
                return false;
            }
            const int32_t slot = live[static_cast<std::size_t>(position)];
            if (slot < 0) {
                continue; /* 中间结果不参与输入签名 */
            }
            const std::size_t stable = static_cast<std::size_t>(slot);
            if (seen[stable] != 0) {
                if (labels[stable] != meta.labels) {
                    return false;
                }
                continue;
            }
            labels[stable] = meta.labels;
            seen[stable] = 1;
        }
        std::vector<int32_t> order(step.positions.begin(), step.positions.end());
        std::sort(order.begin(), order.end(), std::greater<int32_t>());
        for (int32_t position : order) {
            live.erase(live.begin() + position);
        }
        live.push_back(-1);
    }
    for (std::size_t index = 0; index < inputs; ++index) {
        if (seen[index] == 0 || labels[index].size() != execution.input_shapes[index].size()) {
            return false;
        }
    }

    signature->clear();
    for (std::size_t index = 0; index < inputs; ++index) {
        if (index != 0) {
            signature->push_back(',');
        }
        for (int32_t label : labels[index]) {
            if (label < 0 || label >= static_cast<int32_t>(sizeof(kSignatureDigits) - 1)) {
                return false;
            }
            signature->push_back(kSignatureDigits[label]);
        }
    }
    signature->append("->");
    for (int32_t label : execution.output_labels) {
        if (label < 0 || label >= static_cast<int32_t>(sizeof(kSignatureDigits) - 1)) {
            return false;
        }
        signature->push_back(kSignatureDigits[label]);
    }
    return true;
}

bool trace_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("PYQCD_EINSUM_TOPOLOGY_TRACE");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}
#endif  /* PYQCD_TOPO_STEP_TABLE */

/* 命中步表就把整条收缩交给参数化 GEMM 执行器；任何不适配都返回 kSpecializedMiss，
 * 由调用方判成 ``QCD_TOPOLOGY_UNSUPPORTED``（fail closed，绝不猜测，也绝不改投
 * 别的执行器）。 */
/* 尝试把整条计划路由到编译期步表：
 *   1. 无步表（干净树）→ miss；
 *   2. 按 dtype 映射 elem_kind（0..3 -> kComplex128/kComplex64/kDouble/kFloat），
 *      复数需要 cblas_api().complex_complete()（缺 cgemm/zgemm 即 miss）；
 *   3. 重建规范签名 -> FNV 哈希 -> `topo_find`；必须命中且原文一致；
 *   4. 核对 record arity/out_rank/version==3、sizes 数量与每个轴长 >0；
 *   5. 把 `addresses` 还原成 const void* 数组，取 record 对应 `kTopoCode`
 *      片段调用 `run_v3`；仅当返回 0 才算命中，否则 miss。
 * 所有失败均可由 `PYQCD_EINSUM_TOPOLOGY_TRACE` 打印原因。 */
int run_specialized(const pyqcd_einsum::ExecutionPlan& execution,
                    const std::vector<int64_t>& addresses, void* out, int dtype_id) {
#if !PYQCD_TOPO_STEP_TABLE
    /* 干净树（没有生成的步表）：没有可执行的东西，整条入口 fail closed。 */
    (void)execution;
    (void)addresses;
    (void)out;
    (void)dtype_id;
    return kSpecializedMiss;
#else
    /* 四类 dtype 平权：``elem_kind`` 与 ``QCD_DTYPE_*`` 逐项同值，执行器按
     * ``{s,d,c,z}gemm`` 各自的符号分别实例化，缺哪一类的符号就只拒那一类。
     *
     * 复数还要额外过一道 ``complex_complete()``：cgemm/zgemm 在 ``bind_pair`` 里是
     * **可选**符号（只导出实数的 BLAS 仍服务 float/double），缺符号时在这里就判
     * 不匹配。注：KUPL 的构建期已强制要求 BLAS（make.sh 找不到 BLAS 直接失败），
     * 因此这条分支只是防御性的，正常构建里不会命中。 */
    int elem_kind = 0;
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            elem_kind = pyqcd_einsum::topology_gemm::kComplex128;
            break;
        case QCD_DTYPE_COMPLEX64:
            elem_kind = pyqcd_einsum::topology_gemm::kComplex64;
            break;
        case QCD_DTYPE_FLOAT64:
            elem_kind = pyqcd_einsum::topology_gemm::kDouble;
            break;
        case QCD_DTYPE_FLOAT32:
            elem_kind = pyqcd_einsum::topology_gemm::kFloat;
            break;
        default:
            return kSpecializedMiss;
    }
    if ((elem_kind == pyqcd_einsum::topology_gemm::kComplex128 ||
         elem_kind == pyqcd_einsum::topology_gemm::kComplex64) &&
        !pyqcd_einsum::topology_gemm::cblas_api().complex_complete()) {
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[pyqcd.einsum] topology-step-miss: dtype=%d needs cblas "
                         "cgemm/zgemm, which this BLAS does not export\n",
                         dtype_id);
        }
        return kSpecializedMiss;
    }

    std::string signature;
    if (!build_canonical_signature(execution, &signature)) {
        return kSpecializedMiss;
    }
    const pyqcd_einsum::topology_gemm::Record* record =
        pyqcd_einsum::topology_table::topo_find(signature_hash(signature));
    if (record == nullptr || signature != record->signature) {
        return kSpecializedMiss;
    }
    if (record->arity != execution.input_shapes.size() ||
        record->out_rank != execution.output_labels.size()) {
        return kSpecializedMiss;
    }
    /* 轴长来自 ``execution.sizes``（label→size）：步表按**真实轴长**实例化，
     * 不要求等长轴。生产 scene 的轴长是 `{4,5,40,50}` 混杂，任何"等长超立方体"
     * 前提都会把步表锁死在小型测试形状上。 */
    if (record->version != 3) {
        if (trace_enabled()) {
            std::fprintf(stderr,
                         "[pyqcd.einsum] topology-step-miss: record version %u is not v3\n",
                         static_cast<unsigned>(record->version));
        }
        return kSpecializedMiss;
    }
    if (execution.sizes.empty() ||
        execution.sizes.size() > static_cast<std::size_t>(kMaxSizes)) {
        return kSpecializedMiss;
    }
    int64_t label_sizes[kMaxSizes];
    for (std::size_t index = 0; index < execution.sizes.size(); ++index) {
        if (execution.sizes[index] <= 0) {
            return kSpecializedMiss;
        }
        label_sizes[index] = execution.sizes[index];
    }
    std::vector<const void*> operands(addresses.size(), nullptr);
    for (std::size_t index = 0; index < addresses.size(); ++index) {
        operands[index] = reinterpret_cast<const void*>(
            static_cast<std::intptr_t>(addresses[index]));
    }
    const uint8_t* code =
        reinterpret_cast<const uint8_t*>(pyqcd_einsum::topology_table::kTopoCode) +
        record->code_offset;
    const int status = pyqcd_einsum::topology_gemm::run_v3(
        *record, code, operands.data(), out, elem_kind, label_sizes,
        static_cast<int>(execution.sizes.size()));
    if (status != QCD_STATUS_OK) {
        return kSpecializedMiss;
    }
    if (trace_enabled()) {
        std::fprintf(stderr,
                     "[pyqcd.einsum] topology-specialized: %s dtype=%d steps=%d sizes=%zu\n",
                     record->signature, dtype_id, static_cast<int>(record->step_count),
                     execution.sizes.size());
    }
    return QCD_STATUS_OK;
#endif
}


/* 入口主流程：先做指针/长度/dtype 的快速校验，再比对计划头；空输入或空步骤
 * 直接 UNSUPPORTED；调用共享 `parse_execution_plan`（解析失败也归 4）；将
 * operands+offsets 逐项转成 int64 地址并检查溢出；最后只走
 * `run_specialized`，不保留通用回落。 */
int apply_topology(const void* plan, long long plan_len, void* const* operands, int n_operands,
                   const long long* operand_offsets, void* out, int dtype_id) {
    if (plan == nullptr || operands == nullptr || out == nullptr) {
        return QCD_STATUS_INVALID;
    }
    if (n_operands <= 0 || n_operands > kMaxInputs) {
        return QCD_STATUS_INVALID;
    }
    if (plan_len <= 0 || static_cast<uint64_t>(plan_len) > kMaxPlanBytes) {
        return QCD_STATUS_INVALID;
    }
    if (dtype_id < QCD_DTYPE_COMPLEX128 || dtype_id > QCD_DTYPE_FLOAT32) {
        return QCD_STATUS_INVALID;
    }

    PlanHeader header;
    if (!read_header(plan, static_cast<std::size_t>(plan_len), &header) ||
        !header_matches(header, plan_len, n_operands, dtype_id)) {
        return QCD_STATUS_INVALID;
    }
    /* 空输入/空步骤不需要执行器：明确归入"本入口不支持"，而不是让执行器在
     * 半途返回一个语义含糊的 1。 */
    if (header.num_inputs <= 0 || header.num_steps <= 0) {
        return QCD_TOPOLOGY_UNSUPPORTED;
    }

    pyqcd_einsum::ExecutionPlan execution;
    std::string error;
    if (!pyqcd_einsum::parse_execution_plan(plan, &execution, &error)) {
        /* 结构层面超出 version-2 的单步 arity ≤ 2 模型（arity > 2、同一操作数
         * 内重复下标、尾随字节等）都归入"本入口不支持"：fail closed，不猜测。 */
        return QCD_TOPOLOGY_UNSUPPORTED;
    }

    std::vector<int64_t> addresses(static_cast<std::size_t>(n_operands), 0);
    for (int index = 0; index < n_operands; ++index) {
        const int64_t base =
            static_cast<int64_t>(reinterpret_cast<std::intptr_t>(operands[index]));
        const int64_t offset = operand_offsets == nullptr ? 0 : operand_offsets[index];
        if (!add_offset(base, offset, &addresses[static_cast<std::size_t>(index)])) {
            return QCD_STATUS_INVALID;
        }
    }
    /* 编译期步表是**唯一**执行器：命中就在步表内跑完整条收缩，未命中一律判
     * "本入口不支持"。刻意不保留"交给 version-2 通用执行器"的回落：KUPL 的每次
     * GEMM 都走 cblas，``make.sh`` 找不到 BLAS 时构建期直接失败，所以缺 BLAS 的
     * 兜底在 KUPL 上不可达；留着只会让两条性能含义完全不同的路线共享返回码 0。 */
    if (run_specialized(execution, addresses, out, dtype_id) != QCD_STATUS_OK) {
        return QCD_TOPOLOGY_UNSUPPORTED;
    }
    return QCD_STATUS_OK;
}

}  // namespace

/* C ABI 导出：异常边界把 bad_alloc/length_error 映射为内存错误 2，其它异常
 * 映射为内部错误 3；不跨 ctypes 边界传播 C++ 异常。 */
extern "C" QCD_EINSUM_API int qcd_kupl_topology_apply(
    const void* plan, long long plan_len, void* const* operands, int n_operands,
    const long long* operand_offsets, void* out, int dtype_id) {
    try {
        return apply_topology(plan, plan_len, operands, n_operands, operand_offsets, out,
                              dtype_id);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (const std::length_error&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}
