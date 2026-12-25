/*
 * ============================================================================
 * apply_contract.cu — CUDA 库的 version-2 执行运行时、compiled context、
 *                     拓扑描述符/编译期步表入口与 stream/workspace 调度
 * ============================================================================
 *
 * 一、文件职责
 *   实现冻结 ABI 的数值/编译入口以及扩展拓扑入口：
 *     * `applyContractQcd`：解析 version-2 计划 -> 解析活表步骤 -> 准备执行
 *       计划 -> 分派到设备 provider 执行；
 *     * `applyCompileQcd` / `applyCompiledQcd` / `applyDestroyQcd`：解析一次
 *       计划并缓存 `ExecutionPlan`/`PreparedStep`/workspace；
 *     * `qcd_cuda_topology_apply`：接受 version-2 计划或**拓扑描述符**
 *       （魔数 0x51435444），后者按拓扑摘要与 FNV 指纹查询
 *       `topology_steps.h` 的编译期步表展开成步骤序列（不做 path 搜索）；
 *     * `applyContractMpiQcd`：显式 fail-closed stub（返回 1，尚未实现 MPI）；
 *   数值搬运/归约/GEMM kernel 本身由 `dedicated_apply.cu` 提供的四个内部
 *   provider 完成（`qcd_cuda_permute/hadamard/reduce/batched_gemm`），本文件
 *   负责参数校验、布局规划、设备 workspace 管理、stream 并行和结果写回。
 *
 * 二、在原生收缩栈中的位置与 Python 对应
 *   - 共享核心：`plan_core.cpp`（规划）与 `runtime.cpp`（version-2 计划解析）
 *     直接编译进 CUDA 库；`apply_plan.cu` 提供 `applyPlanQcd`。
 *   - 扩展入口：`qcd_cuda_dedicated_apply` 在 `dedicated_apply.cu`；四个
 *     provider 声明于 `einsum_cuda.h`（weak，缺实现时本文件返回 3）。
 *   - Python 绑定：
 *       * `pyqcd/einsum/cuda/einsum.pyx`（Cython，`applyPlanQcd` /
 *         `applyContractQcd` / compiled 三入口 / `contract_plan`）；
 *       * `pyqcd/einsum/cuda/_program.py::TopologyBinding`（ctypes 绑定
 *         `qcd_cuda_topology_apply`，流式为默认流 nullptr）；
 *       * `pyqcd/einsum/_native.py::execute/compile` 与 `_native_plan.py`
 *         （version-2 计划编解码）；
 *       * `pyqcd/einsum/_kernel_cuda.py::try_topology_apply` 生成描述符或计划
 *         并下发；`_kernel_cuda.try_dedicated` 走独立步表入口。
 *
 * 三、数据布局 / ABI / 错误码
 *   - 所有张量指针（`tensors`/`out` 地址表里的值、拓扑入口 `operands`）都是
 *     **设备指针**；本库不做 host↔device 隐式拷贝（仅最后一步用
 *     `cudaMemcpyAsync` D2D 写入调用方 out，并在返回前同步）。
 *   - version-2 计划格式与 KUPL 相同；拓扑描述符布局：8×int32 头
 *     （magic=0x51435444, version=1, total_bytes, dtype_id, num_inputs,
 *     num_labels, num_output, reserved=0）、16 字节签名摘要（4×int32 原样
 *     搬运）、每个操作数的 rank/labels/shape、输出标签；解析要求恰好读完。
 *   - dtype_id 支持 0..3 四类 IEEE 精度，复数按交错实虚对存放；mixed 伪 dtype
 *     在此不解释（由 dedicated 入口处理）。`params` 在数值/编译入口只要求
 *     非空，当前不消费内容。
 *   - 状态码：0 成功；1 参数/格式/校验失败；2 显存不足；3 内部错误（含 provider
 *     缺失、CUDA/cuBLAS 非内存错误）；拓扑扩展另用 4
 *     `QCD_TOPOLOGY_UNSUPPORTED`（描述符/计划超出入口能力、步表缺失或路径
 *     病态）。任何非 0 返回不保证 out 完整（fail-closed）。
 *   - 环境变量：`PYQCD_EINSUM_TRACE` 非空打印 trace（值 >=2 开启逐步 CUDA
 *     event 计时）；`PYQCD_EINSUM_CUDA_STREAMS` 控制 stream pool 上限
 *     （1..32，实际受 batch/M 可切分单元数与并发上限约束）。
 *
 * 四、关键机制与注意事项
 *   - `CudaWorkspace`：一次性分配单块设备 arena，按“所有步骤输出 + 最大左/
 *     右 pack + 最大 GEMM 输出”布局；`layout_signature_` 相同且容量足够则
 *     复用（换拓扑只失效布局签名，不立即 free）；stream/cublasHandle/event
 *     池只增不减。stream 并行只在单一当前 CUDA device 内（多设备未实现）。
 *   - `execute_prepared`：按步骤种类调用 provider；GEMM 步骤支持 `batch` 或
 *     `M` 维切分到多 stream（pack 完成后 event 同步，完成后默认流 wait）；
 *     pack 恒等时跳过拷贝；输出 permute 单独调用 `qcd_cuda_permute`；最后
 *     D2D 拷贝到用户 out 并 `cudaDeviceSynchronize`。
 *   - 拓扑执行本文件内有两层缓存：`TopologyProgram`（静态最近一次字节流）与
 *     `CudaWorkspace`（布局复用）；`compile_entry` 的 context 则把计划缓存到
 *     堆对象。所有执行路径都先完成全量校验再启动 kernel。
 *   - 本文件使用 cuBLAS/cuBLASLt/CUDA runtime API；在 ROCm/DCU（HIP）上的
 *     兼容由编译工具链提供同名接口，代码里没有 `__HIP__` 条件编译分支；
 *     对 `cublas*StridedBatched` 返回 NOT_SUPPORTED 的情况由 provider 内的
 *     cublasLt 回退处理（见 dedicated_apply.cu）。
 */

#include "einsum_cuda.h"
#include "einsum_runtime.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "../include/einsum_topology.h"

#include "topology_steps.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

bool contains(const std::vector<int32_t>& values, int32_t value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

int32_t position_of(const std::vector<int32_t>& labels, int32_t label) {
    const auto found = std::find(labels.begin(), labels.end(), label);
    return found == labels.end() ? -1 : static_cast<int32_t>(found - labels.begin());
}

/* 解析 version-2 字节流（调用共享 `runtime.cpp::parse_execution_plan`），
 * 并额外要求：至少 1 个输入、至少 1 个步骤、最后一步输出标签必须等于计划
 * 最终 `output_labels`。空计划/不一致在此即被拒绝（返回 false）。成功时整体
 * move 到 `*plan`。 */
bool decode_execution_plan(const void* data, pyqcd_einsum::ExecutionPlan* plan) {
    if (data == nullptr || plan == nullptr) {
        return false;
    }
    std::string error;
    pyqcd_einsum::ExecutionPlan parsed;
    if (!pyqcd_einsum::parse_execution_plan(data, &parsed, &error) ||
        parsed.num_inputs <= 0 || parsed.steps.empty() ||
        parsed.steps.back().output.labels != parsed.output_labels) {
        return false;
    }
    *plan = std::move(parsed);
    return true;
}

/* 把 ABI 的 int64 地址还原为指针：<=0 视为空，避免把非法负值强转；
 * 注意设备指针对齐/合法性由后续校验与 runtime 错误处理。 */
template <typename Type>
Type* pointer_from_address(long long address) {
    if (address <= 0) {
        return nullptr;
    }
    return reinterpret_cast<Type*>(static_cast<std::uintptr_t>(address));
}

bool multiply_checked(int64_t left, int64_t right, int64_t* product) {
    if (left < 0 || right < 0 ||
        (left != 0 && right > std::numeric_limits<int64_t>::max() / left)) {
        return false;
    }
    *product = left * right;
    return true;
}

bool checked_product(const std::vector<int64_t>& shape, int64_t* product) {
    int64_t value = 1;
    for (int64_t extent : shape) {
        if (!multiply_checked(value, extent, &value)) {
            return false;
        }
    }
    *product = value;
    return true;
}

bool checked_product(const int64_t* shape, int32_t rank, int64_t* product) {
    int64_t value = 1;
    for (int32_t axis = 0; axis < rank; ++axis) {
        if (!multiply_checked(value, shape[axis], &value)) {
            return false;
        }
    }
    *product = value;
    return true;
}

/* 元素字节数（CUDA 侧固定值，不依赖 sizeof 运行期类型）：complex128=16、
 * complex64=8、float64=8、float32=4；未知 dtype 返回 0（上层据此拒绝）。
 * `allocation_bytes` 在乘法/尺寸越界时失败并保证空分配至少 1 字节（使
 * cudaMalloc 参数非零，并由调用方单独判断元素数）。 */
int64_t dtype_size(int dtype_id) {
    switch (dtype_id) {
        case QCD_DTYPE_COMPLEX128:
            return 16;
        case QCD_DTYPE_COMPLEX64:
            return 8;
        case QCD_DTYPE_FLOAT64:
            return 8;
        case QCD_DTYPE_FLOAT32:
            return 4;
        default:
            return 0;
    }
}

bool allocation_bytes(int64_t elements, int dtype_id, std::size_t* bytes) {
    const int64_t element_size = dtype_size(dtype_id);
    int64_t total = 0;
    if (element_size <= 0 || !multiply_checked(elements, element_size, &total) ||
        static_cast<uint64_t>(total) > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    *bytes = total == 0 ? 1 : static_cast<std::size_t>(total);
    return true;
}

std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (std::size_t index = shape.size(); index > 1; --index) {
        strides[index - 2] = strides[index - 1] * shape[index - 1];
    }
    return strides;
}

bool target_shape(
    const std::vector<int32_t>& labels,
    const std::vector<int64_t>& sizes,
    std::vector<int64_t>* shape) {
    shape->resize(labels.size());
    for (std::size_t axis = 0; axis < labels.size(); ++axis) {
        const int32_t label = labels[axis];
        if (label < 0 || static_cast<std::size_t>(label) >= sizes.size()) {
            return false;
        }
        (*shape)[axis] = sizes[static_cast<std::size_t>(label)];
    }
    return true;
}

/* 构造 copy/permute 描述符：输出（目的）轴序为 `destination_labels`，
 * 源侧按 label 查物理轴。若目的轴在源中不存在或源 extent=1 而目的>1 则
 * `src_stride=0`（广播）；若两侧 extent 相等则使用连续源步长；其它不等长
 * 组合拒绝。`spec.elements` 为目标形状元素数（已溢出检查）。 */
bool make_copy_spec(
    const std::vector<int32_t>& source_labels,
    const std::vector<int64_t>& source_shape,
    const std::vector<int32_t>& destination_labels,
    const std::vector<int64_t>& destination_shape,
    qcd_cuda_copy_spec* spec) {
    if (source_labels.size() != source_shape.size() ||
        destination_labels.size() != destination_shape.size() ||
        destination_labels.size() > static_cast<std::size_t>(QCD_CUDA_MAX_PACKED_RANK)) {
        return false;
    }
    int64_t elements = 0;
    if (!checked_product(destination_shape, &elements)) {
        return false;
    }
    const std::vector<int64_t> source_strides = contiguous_strides(source_shape);
    *spec = qcd_cuda_copy_spec{};
    spec->rank = static_cast<int32_t>(destination_labels.size());
    spec->elements = elements;
    for (std::size_t axis = 0; axis < destination_labels.size(); ++axis) {
        spec->shape[axis] = destination_shape[axis];
        const int32_t source_axis = position_of(source_labels, destination_labels[axis]);
        if (source_axis < 0) {
            spec->src_stride[axis] = 0;
            continue;
        }
        const int64_t source_extent = source_shape[static_cast<std::size_t>(source_axis)];
        const int64_t destination_extent = destination_shape[axis];
        if (source_extent == destination_extent) {
            spec->src_stride[axis] = source_strides[static_cast<std::size_t>(source_axis)];
        } else if (source_extent == 1 && destination_extent > 1) {
            spec->src_stride[axis] = 0;
        } else {
            return false;
        }
    }
    return true;
}

/* 构造逐元素乘描述符：输出形状决定枚举空间；左右分别按输出 label 找源轴，
 * 轴长相等用连续 stride，源 extent=1（或该侧没有此 label）置 stride=0 广播；
 * 其它长度冲突返回 false。rank 上限 QCD_CUDA_MAX_RANK。 */
bool make_hadamard_spec(
    const std::vector<int32_t>& left_labels,
    const std::vector<int64_t>& left_shape,
    const std::vector<int32_t>& right_labels,
    const std::vector<int64_t>& right_shape,
    const std::vector<int32_t>& output_labels,
    const std::vector<int64_t>& output_shape,
    qcd_cuda_hadamard_spec* spec) {
    if (left_labels.size() != left_shape.size() || right_labels.size() != right_shape.size() ||
        output_labels.size() != output_shape.size() ||
        output_labels.size() > static_cast<std::size_t>(QCD_CUDA_MAX_RANK)) {
        return false;
    }
    int64_t elements = 0;
    if (!checked_product(output_shape, &elements)) {
        return false;
    }
    const std::vector<int64_t> left_strides = contiguous_strides(left_shape);
    const std::vector<int64_t> right_strides = contiguous_strides(right_shape);
    *spec = qcd_cuda_hadamard_spec{};
    spec->rank = static_cast<int32_t>(output_labels.size());
    spec->elements = elements;
    for (std::size_t axis = 0; axis < output_labels.size(); ++axis) {
        spec->shape[axis] = output_shape[axis];
        const int32_t left_axis = position_of(left_labels, output_labels[axis]);
        const int32_t right_axis = position_of(right_labels, output_labels[axis]);
        if (left_axis < 0) {
            spec->left_stride[axis] = 0;
        } else {
            const int64_t extent = left_shape[static_cast<std::size_t>(left_axis)];
            if (extent == output_shape[axis]) {
                spec->left_stride[axis] = left_strides[static_cast<std::size_t>(left_axis)];
            } else if (extent == 1 && output_shape[axis] > 1) {
                spec->left_stride[axis] = 0;
            } else {
                return false;
            }
        }
        if (right_axis < 0) {
            spec->right_stride[axis] = 0;
        } else {
            const int64_t extent = right_shape[static_cast<std::size_t>(right_axis)];
            if (extent == output_shape[axis]) {
                spec->right_stride[axis] = right_strides[static_cast<std::size_t>(right_axis)];
            } else if (extent == 1 && output_shape[axis] > 1) {
                spec->right_stride[axis] = 0;
            } else {
                return false;
            }
        }
    }
    return true;
}

/* 构造一元归约描述符：输出的每个 label 必须存在于输入（支持输入 extent=1
 * -> 输出>1 的广播 stride=0）；输入中不在输出里的轴按输入轴顺序收集为
 * reduction 轴。最后同时计算 output_elements 与 reduction_elements（溢出
 * 安全）；任一不合法返回 false。 */
bool make_reduce_spec(
    const std::vector<int32_t>& input_labels,
    const std::vector<int64_t>& input_shape,
    const std::vector<int32_t>& output_labels,
    const std::vector<int64_t>& output_shape,
    qcd_cuda_reduce_spec* spec) {
    if (input_labels.size() != input_shape.size() || output_labels.size() != output_shape.size() ||
        output_labels.size() > static_cast<std::size_t>(QCD_CUDA_MAX_RANK)) {
        return false;
    }
    const std::vector<int64_t> input_strides = contiguous_strides(input_shape);
    *spec = qcd_cuda_reduce_spec{};
    spec->output_rank = static_cast<int32_t>(output_labels.size());
    for (std::size_t axis = 0; axis < output_labels.size(); ++axis) {
        const int32_t input_axis = position_of(input_labels, output_labels[axis]);
        if (input_axis < 0) {
            return false;
        }
        spec->output_shape[axis] = output_shape[axis];
        const int64_t extent = input_shape[static_cast<std::size_t>(input_axis)];
        if (extent == output_shape[axis]) {
            spec->output_src_stride[axis] = input_strides[static_cast<std::size_t>(input_axis)];
        } else if (extent == 1 && output_shape[axis] > 1) {
            spec->output_src_stride[axis] = 0;
        } else {
            return false;
        }
    }
    for (std::size_t input_axis = 0; input_axis < input_labels.size(); ++input_axis) {
        const int32_t label = input_labels[input_axis];
        if (contains(output_labels, label)) {
            continue;
        }
        const int32_t reduction_axis = spec->reduction_rank++;
        spec->reduction_extent[reduction_axis] = input_shape[input_axis];
        spec->reduction_src_stride[reduction_axis] = input_strides[input_axis];
    }
    return checked_product(output_shape, &spec->output_elements) &&
           checked_product(spec->reduction_extent, spec->reduction_rank,
                           &spec->reduction_elements);
}

/* 节点元数据（节点编号 0..num_inputs-1 是输入，num_inputs+step 是中间结果）：
 * `labels` 在输入节点上通常为空，只有 `fixed_labels=true`（步骤输出）才强制
 * 比较；`shape` 为 CUDA 侧已校验的实际/期望形状。 */
struct NodeMeta {
    std::vector<int32_t> labels;
    std::vector<int64_t> shape;
    bool fixed_labels = false;
};

/* 解析后的步骤：`operands` 是节点编号（而非活表位置），`output` 是本步在
 * node 表中的编号；由 `resolve_plan` 按活表 pop/append 规则映射得到。 */
struct ResolvedStep {
    std::vector<int32_t> operands;
    int32_t output = -1;
};

/* 节点形状/标签校验：节点 rank 必须等于期望 labels 数；若节点已固定标签
 * （中间结果）必须与期望 labels 逐项一致；每个期望 label 在 plan.sizes 中
 * 合法，节点 extent 必须等于 size 或“节点为 1 且目标>1”的广播情形。 */
bool validate_operand(
    const pyqcd_einsum::ExecutionPlan& plan,
    const std::vector<NodeMeta>& nodes,
    int32_t node_id,
    const pyqcd_einsum::TensorMeta& expected) {
    if (node_id < 0 || static_cast<std::size_t>(node_id) >= nodes.size()) {
        return false;
    }
    const NodeMeta& node = nodes[static_cast<std::size_t>(node_id)];
    if (node.shape.size() != expected.labels.size()) {
        return false;
    }
    if (node.fixed_labels && node.labels != expected.labels) {
        return false;
    }
    for (std::size_t axis = 0; axis < expected.labels.size(); ++axis) {
        const int32_t label = expected.labels[axis];
        if (label < 0 || static_cast<std::size_t>(label) >= plan.sizes.size()) {
            return false;
        }
        const int64_t target = plan.sizes[static_cast<std::size_t>(label)];
        const int64_t extent = node.shape[axis];
        if (extent != target && !(extent == 1 && target > 1)) {
            return false;
        }
    }
    return true;
}

/* 把 ExecutionPlan 的活表位置解析为稳定节点编号：
 *   - 初始活表 slots[i]=i（输入节点），中间结果节点 id = num_inputs+step；
 *   - 每步校验 positions 非负/不重复/在活表内，映射成 node id 并逐个
 *     `validate_operand`；输出节点必须有固定标签与按 sizes 构造的形状；
 *   - 按降序删除被消费位置，再把新输出节点压入活表；结束时活表必须只剩
 *     1 个节点。
 * 返回 false 表示计划结构非法（上层转 INVALID/UNSUPPORTED）。 */
bool resolve_plan(
    const pyqcd_einsum::ExecutionPlan& plan,
    std::vector<ResolvedStep>* resolved) {
    const int32_t num_nodes = plan.num_inputs + static_cast<int32_t>(plan.steps.size());
    std::vector<NodeMeta> nodes(static_cast<std::size_t>(num_nodes));
    std::vector<bool> ready(static_cast<std::size_t>(num_nodes), false);
    std::vector<int32_t> slots(static_cast<std::size_t>(plan.num_inputs));
    for (int32_t input = 0; input < plan.num_inputs; ++input) {
        nodes[static_cast<std::size_t>(input)].shape =
            plan.input_shapes[static_cast<std::size_t>(input)];
        slots[static_cast<std::size_t>(input)] = input;
        ready[static_cast<std::size_t>(input)] = true;
    }

    std::vector<ResolvedStep> candidate;
    candidate.reserve(plan.steps.size());
    for (std::size_t step_index = 0; step_index < plan.steps.size(); ++step_index) {
        const pyqcd_einsum::ExecutionStep& step = plan.steps[step_index];
        ResolvedStep step_result;
        std::vector<int32_t> unique_positions = step.positions;
        std::sort(unique_positions.begin(), unique_positions.end());
        if (std::adjacent_find(unique_positions.begin(), unique_positions.end()) !=
            unique_positions.end()) {
            return false;
        }
        for (int32_t position : step.positions) {
            if (position < 0 || static_cast<std::size_t>(position) >= slots.size()) {
                return false;
            }
            step_result.operands.push_back(slots[static_cast<std::size_t>(position)]);
        }

        for (std::size_t operand = 0; operand < step_result.operands.size(); ++operand) {
            if (!validate_operand(plan, nodes, step_result.operands[operand],
                                  step.inputs[operand])) {
                return false;
            }
        }

        step_result.output = plan.num_inputs + static_cast<int32_t>(step_index);
        if (step_result.output < 0 || static_cast<std::size_t>(step_result.output) >= nodes.size() ||
            ready[static_cast<std::size_t>(step_result.output)]) {
            return false;
        }
        NodeMeta& output = nodes[static_cast<std::size_t>(step_result.output)];
        output.labels = step.output.labels;
        if (!target_shape(output.labels, plan.sizes, &output.shape)) {
            return false;
        }
        output.fixed_labels = true;
        ready[static_cast<std::size_t>(step_result.output)] = true;

        std::sort(unique_positions.begin(), unique_positions.end(), std::greater<int32_t>());
        for (int32_t position : unique_positions) {
            slots.erase(slots.begin() + position);
        }
        slots.push_back(step_result.output);
        candidate.push_back(std::move(step_result));
    }
    if (slots.size() != 1) {
        return false;
    }
    *resolved = std::move(candidate);
    return true;
}

/* 步骤数值种类：一元纯轴重排（kCopy，仍走 permute provider）、一元归约
 * （kReduce）、无归约轴的二元逐元素乘（kHadamard）、含归约轴的二元 GEMM。
 * 注意 kCopy 与 kReduce 都对应 arity=1，区别由输出标签是否消去输入轴决定。 */
enum class OperationKind {
    kCopy,
    kReduce,
    kHadamard,
    kGemm,
};

/* 已准备好的设备执行步骤：把高层的标签/形状预先编译成 provider 描述符与
 * GEMM 尺寸，执行期只按节点数组取指针调用 provider。
 *   - kCopy: `copy` + output_elements；
 *   - kReduce: `reduce` + output_elements；
 *   - kHadamard: `hadamard` + output_elements；
 *   - kGemm: `left_pack`/`right_pack` 为规范序打包描述符（batch/M/K 与
 *     batch/N/K），`m/n/k/batch` 为尺寸；`output_permute` 在结果物理轴序
 *     非规范序时启用；`left_pack_identity`/`right_pack_identity` 表示操作数
 *     本身已经是所需连续布局，可跳过 pack；
 *   - `left/right/output` 为节点编号（用于 workspace 输出偏移与依赖）。 */
struct PreparedStep {
    OperationKind kind = OperationKind::kCopy;
    int32_t left = -1;
    int32_t right = -1;
    int32_t output = -1;
    int64_t output_elements = 0;
    qcd_cuda_copy_spec copy{};
    qcd_cuda_reduce_spec reduce{};
    qcd_cuda_hadamard_spec hadamard{};
    qcd_cuda_copy_spec left_pack{};
    qcd_cuda_copy_spec right_pack{};
    qcd_cuda_copy_spec output_permute{};
    int64_t m = 1;
    int64_t n = 1;
    int64_t k = 1;
    int64_t batch = 1;
    bool permute_output = false;
    /* pack 恒等：操作数已在所需 pack 序上且形状一致，无需再拷一次。
     * 这是 per-拓扑步表最常命中的优化——中间体本来就是上一步的规范输出。 */
    bool left_pack_identity = false;
    bool right_pack_identity = false;
};

bool same_labels(const std::vector<int32_t>& left, const std::vector<int32_t>& right) {
    return left == right;
}

/* 准备一个二元步骤：
 *   1. 按两侧与输出标签划分：
 *        batch         = 左右共有且出现在输出中；
 *        reduction     = 左右共有但不在输出中，**以及**仅出现在一侧且不在
 *                        输出中的 label（左遍历时加入，右遍历时同样加入）；
 *        left_free     = 仅左且出现在输出中；
 *        right_free    = 仅右且出现在输出中；
 *      随后校验输出每个 label 至少存在于一侧，并构造两侧/输出形状；
 *   2. 无归约轴 -> kHadamard，只需 left/right/output 描述符；
 *   3. 有归约轴 -> kGemm：规范 pack 标签 left=[batch,left_free,reduction]，
 *      right=[batch,right_free,reduction]，canonical 输出=[batch,left_free,
 *      right_free]；生成 left_pack/right_pack 描述符与 batch/m/n/k；M/N/K/
 *      batch 必须 <=INT_MAX；
 *   4. 若 canonical 标签序与输出标签序不同，生成 output_permute 并置
 *      `permute_output`；最后判定两侧 pack 是否恒等（标签与形状都逐位一致）。 */
bool prepare_binary(
    const pyqcd_einsum::ExecutionPlan& plan,
    const std::vector<NodeMeta>& nodes,
    const ResolvedStep& resolved,
    const pyqcd_einsum::ExecutionStep& step,
    PreparedStep* prepared) {
    const std::vector<int32_t>& left_labels = step.inputs[0].labels;
    const std::vector<int32_t>& right_labels = step.inputs[1].labels;
    const std::vector<int64_t>& left_shape = nodes[resolved.operands[0]].shape;
    const std::vector<int64_t>& right_shape = nodes[resolved.operands[1]].shape;
    const std::vector<int32_t>& output_labels = step.output.labels;
    std::vector<int64_t> output_shape;
    if (!target_shape(output_labels, plan.sizes, &output_shape)) {
        return false;
    }
    for (int32_t label : output_labels) {
        if (!contains(left_labels, label) && !contains(right_labels, label)) {
            return false;
        }
    }

    std::vector<int32_t> batch_labels;
    std::vector<int32_t> left_free;
    std::vector<int32_t> right_free;
    std::vector<int32_t> reduction_labels;
    for (int32_t label : left_labels) {
        if (contains(right_labels, label)) {
            if (contains(output_labels, label)) {
                batch_labels.push_back(label);
            } else {
                reduction_labels.push_back(label);
            }
        } else if (contains(output_labels, label)) {
            left_free.push_back(label);
        } else {
            reduction_labels.push_back(label);
        }
    }
    for (int32_t label : right_labels) {
        if (!contains(left_labels, label)) {
            if (contains(output_labels, label)) {
                right_free.push_back(label);
            } else {
                reduction_labels.push_back(label);
            }
        }
    }

    prepared->left = resolved.operands[0];
    prepared->right = resolved.operands[1];
    prepared->output = resolved.output;
    if (reduction_labels.empty()) {
        prepared->kind = OperationKind::kHadamard;
        if (!make_hadamard_spec(left_labels, left_shape, right_labels, right_shape,
                                output_labels, output_shape, &prepared->hadamard) ||
            !checked_product(output_shape, &prepared->output_elements)) {
            return false;
        }
        return true;
    }

    prepared->kind = OperationKind::kGemm;
    std::vector<int32_t> left_pack_labels = batch_labels;
    left_pack_labels.insert(left_pack_labels.end(), left_free.begin(), left_free.end());
    left_pack_labels.insert(left_pack_labels.end(), reduction_labels.begin(), reduction_labels.end());
    std::vector<int32_t> right_pack_labels = batch_labels;
    right_pack_labels.insert(right_pack_labels.end(), right_free.begin(), right_free.end());
    right_pack_labels.insert(right_pack_labels.end(), reduction_labels.begin(), reduction_labels.end());
    std::vector<int32_t> canonical_labels = batch_labels;
    canonical_labels.insert(canonical_labels.end(), left_free.begin(), left_free.end());
    canonical_labels.insert(canonical_labels.end(), right_free.begin(), right_free.end());

    std::vector<int64_t> left_pack_shape;
    std::vector<int64_t> right_pack_shape;
    std::vector<int64_t> canonical_shape;
    if (!target_shape(left_pack_labels, plan.sizes, &left_pack_shape) ||
        !target_shape(right_pack_labels, plan.sizes, &right_pack_shape) ||
        !target_shape(canonical_labels, plan.sizes, &canonical_shape) ||
        !make_copy_spec(left_labels, left_shape, left_pack_labels, left_pack_shape,
                        &prepared->left_pack) ||
        !make_copy_spec(right_labels, right_shape, right_pack_labels, right_pack_shape,
                        &prepared->right_pack)) {
        return false;
    }

    std::vector<int64_t> batch_shape;
    std::vector<int64_t> left_free_shape;
    std::vector<int64_t> right_free_shape;
    std::vector<int64_t> reduction_shape;
    if (!target_shape(batch_labels, plan.sizes, &batch_shape) ||
        !target_shape(left_free, plan.sizes, &left_free_shape) ||
        !target_shape(right_free, plan.sizes, &right_free_shape) ||
        !target_shape(reduction_labels, plan.sizes, &reduction_shape) ||
        !checked_product(batch_shape, &prepared->batch) ||
        !checked_product(left_free_shape, &prepared->m) ||
        !checked_product(right_free_shape, &prepared->n) ||
        !checked_product(reduction_shape, &prepared->k) ||
        !checked_product(canonical_shape, &prepared->output_elements)) {
        return false;
    }
    if (prepared->m > std::numeric_limits<int>::max() ||
        prepared->n > std::numeric_limits<int>::max() ||
        prepared->k > std::numeric_limits<int>::max() ||
        prepared->batch > std::numeric_limits<int>::max()) {
        return false;
    }

    prepared->permute_output = !same_labels(canonical_labels, output_labels);
    if (prepared->permute_output &&
        !make_copy_spec(canonical_labels, canonical_shape, output_labels, output_shape,
                        &prepared->output_permute)) {
        return false;
    }
    /* 只有在标签序与形状都逐位一致时，pack 才是恒等拷贝：
     * 此时 src_stride 恰好等于目标连续步长，跳过拷贝不影响任何元素。 */
    prepared->left_pack_identity =
        same_labels(left_pack_labels, left_labels) && left_pack_shape == left_shape;
    prepared->right_pack_identity =
        same_labels(right_pack_labels, right_labels) && right_pack_shape == right_shape;
    return true;
}

/* 逐步骤准备：一元（arity=1）判断是无归约的 kCopy 还是 kReduce（收集输入
 * 中不在输出里的 label），二元转 `prepare_binary`；同时维护 node 形状表
 * （输出节点按 plan.sizes 生成形状）。成功返回 true 且 `*prepared` 与步骤
 * 一一对应；任何布局/尺寸不合法返回 false。 */
bool prepare_execution(
    const pyqcd_einsum::ExecutionPlan& plan,
    const std::vector<ResolvedStep>& resolved,
    std::vector<PreparedStep>* prepared) {
    std::vector<NodeMeta> nodes(
        static_cast<std::size_t>(plan.num_inputs + static_cast<int32_t>(plan.steps.size())));
    for (int32_t input = 0; input < plan.num_inputs; ++input) {
        nodes[static_cast<std::size_t>(input)].shape =
            plan.input_shapes[static_cast<std::size_t>(input)];
    }
    for (std::size_t step_index = 0; step_index < plan.steps.size(); ++step_index) {
        const pyqcd_einsum::ExecutionStep& step = plan.steps[step_index];
        const ResolvedStep& step_resolved = resolved[step_index];
        NodeMeta& output = nodes[static_cast<std::size_t>(step_resolved.output)];
        output.labels = step.output.labels;
        output.fixed_labels = true;
        if (!target_shape(output.labels, plan.sizes, &output.shape)) {
            return false;
        }
    }

    prepared->clear();
    prepared->reserve(plan.steps.size());
    for (std::size_t step_index = 0; step_index < plan.steps.size(); ++step_index) {
        const pyqcd_einsum::ExecutionStep& step = plan.steps[step_index];
        const ResolvedStep& step_resolved = resolved[step_index];
        PreparedStep item;
        item.output = step_resolved.output;
        if (step.inputs.size() == 1) {
            const std::vector<int32_t>& input_labels = step.inputs[0].labels;
            const std::vector<int64_t>& input_shape = nodes[step_resolved.operands[0]].shape;
            const std::vector<int32_t>& output_labels = step.output.labels;
            std::vector<int64_t> output_shape;
            if (!target_shape(output_labels, plan.sizes, &output_shape)) {
                return false;
            }
            for (int32_t label : output_labels) {
                if (!contains(input_labels, label)) {
                    return false;
                }
            }
            item.left = step_resolved.operands[0];
            std::vector<int32_t> reduction_labels;
            for (int32_t label : input_labels) {
                if (!contains(output_labels, label)) {
                    reduction_labels.push_back(label);
                }
            }
            if (reduction_labels.empty()) {
                item.kind = OperationKind::kCopy;
                if (!make_copy_spec(input_labels, input_shape, output_labels, output_shape,
                                    &item.copy) ||
                    !checked_product(output_shape, &item.output_elements)) {
                    return false;
                }
            } else {
                item.kind = OperationKind::kReduce;
                if (!make_reduce_spec(input_labels, input_shape, output_labels, output_shape,
                                      &item.reduce)) {
                    return false;
                }
                item.output_elements = item.reduce.output_elements;
            }
        } else {
            if (!prepare_binary(plan, nodes, step_resolved, step, &item)) {
                return false;
            }
        }
        prepared->push_back(std::move(item));
    }
    return true;
}

/* -------------------------------------------------------------------------
 * 拓扑描述符 → 预编译步表 → 执行计划
 *
 * 描述符（由 `pyqcd/einsum/_kernel_cuda.py` 生产）只带**结构**：dtype、每个
 * 操作数的 rank/标签/形状、输出标签，以及拓扑签名摘要。收缩顺序不在描述符里，
 * 而是取 `topology_steps.h` 的编译期常量步表（每拓扑一条紧凑步表）——运行期
 * 不做 path 搜索，Python 也不逐步调度。
 *
 * 步表只存"位置对"（相对活表），标签在原生侧按 einsum 语义展开：
 *   - 中间体按 (与另一操作数共享的批次标, 本侧自由标, 对侧自由标) 的规范序排布，
 *     与 `prepare_binary` 建 pack 序的口径一致，可让下一步的 pack 判定为恒等；
 *   - 末步输出直接取描述符给的输出标签顺序，省掉一次输出 permute；
 *   - 任何越界/标签失配/尺寸超限都 fail closed（返回 UNSUPPORTED，由上层回落）。
 *
 * 摘要 key 用签名 blake2b-128 的前 8 字节（与 `_topology_registry` 同一口径），
 * 另加规范标签流的 64 位 FNV 指纹由原生侧重算并比对：表项、摘要、实际结构三者
 * 必须同时吻合，否则这条计划本入口不认。
 * ---------------------------------------------------------------------- */

constexpr uint32_t kTopologyDescriptorMagic = 0x51435444u; /* 'DTCQ' */
constexpr uint32_t kTopologyDescriptorVersion = 1u;
constexpr int32_t kTopologyDescriptorHeaderWords = 8;
constexpr int32_t kTopologyDescriptorDigestWords = 4;
constexpr int32_t kTopologyDescriptorMaxInputs = 64;
constexpr int32_t kTopologyDescriptorMaxLabels = 200;
constexpr int64_t kTopologyMaxIntermediateElements = int64_t(1) << 31;

bool topology_dtype_supported(int dtype_id) {
    return dtype_id >= QCD_DTYPE_COMPLEX128 && dtype_id <= QCD_DTYPE_FLOAT32;
}

struct TopologyDescriptor {
    int32_t dtype_id = -1;
    int32_t num_inputs = 0;
    int32_t num_labels = 0;
    uint64_t key = 0;
    std::vector<int64_t> sizes;
    std::vector<std::vector<int64_t>> input_shapes;
    std::vector<std::vector<int32_t>> input_labels;
    std::vector<int32_t> output_labels;
};

/* FNV-1a 64 位参数与流式哈希器：拓扑描述符指纹与生成端
 * `pyqcd/einsum/topology_steps_gen.py` 使用同一常数/算法，用于在摘要 key
 * 基础上二次核对标签结构，防止摘要碰撞或表/代码漂移。 */
constexpr uint64_t kFnvOffsetBasis = 0xCBF29CE484222325ULL;
constexpr uint64_t kFnvPrime = 0x100000001B3ULL;

struct FnvHasher {
    uint64_t state = kFnvOffsetBasis;
    void byte(uint8_t value) {
        state = (state ^ value) * kFnvPrime;
    }
};

/* 取 16 字节摘要的前 8 字节按大端解释为 uint64 查找键（与生成端 `table_key`
 * 读取方式一致）；剩余 8 字节仅用于描述符完整性，不进入 key。 */
uint64_t topology_key_from_digest(const uint8_t* digest) {
    uint64_t value = 0;
    for (int32_t index = 0; index < 8; ++index) {
        value = (value << 8) | static_cast<uint64_t>(digest[index]);
    }
    return value;
}

/* 与 `pyqcd/testing` 侧生成脚本同一口径：每个操作数 rank 字节 + 标签字节，
 * 0xFF 分隔后接输出标签。
 * 中文：结构指纹（FNV-1a 64），描述符解析后现场重算，与二进制步表记录里的
 * `fnv` 比对；同时作为 `find_topology_entry` 的匹配条件之一。 */
uint64_t topology_structure_fingerprint(
    const std::vector<std::vector<int32_t>>& inputs,
    const std::vector<int32_t>& output) {
    FnvHasher hasher;
    for (const std::vector<int32_t>& labels : inputs) {
        hasher.byte(static_cast<uint8_t>(labels.size()));
        for (int32_t label : labels) {
            hasher.byte(static_cast<uint8_t>(label));
        }
    }
    hasher.byte(0xFF);
    for (int32_t label : output) {
        hasher.byte(static_cast<uint8_t>(label));
    }
    return hasher.state;
}

/* 在 `kQcdTopoEntries`（按 key 升序）中二分查找；命中 key 后还要求 `fnv`
 * 指纹相等，否则返回 nullptr（fail closed，防止摘要撞车/表版本不匹配）。 */
const qcd_topology_entry* find_topology_entry(uint64_t key, uint64_t fingerprint) {
    int32_t low = 0;
    int32_t high = kQcdTopoEntryCount - 1;
    while (low <= high) {
        const int32_t middle = low + (high - low) / 2;
        const qcd_topology_entry& entry = kQcdTopoEntries[middle];
        if (entry.key == key) {
            /* 指纹与元数必须同时吻合：摘要撞车或表/代码漂移都不得静默执行。 */
            return entry.fnv == fingerprint ? &entry : nullptr;
        }
        if (entry.key < key) {
            low = middle + 1;
        } else {
            high = middle - 1;
        }
    }
    return nullptr;
}

/* 形状判断：data 非空、长度至少 8 个 int32，且首字等于 `0x51435444`
 * ("DTCQ")。用于与 version-2 计划（magic 0x51434532）区分；注意错误 magic
 * 一律按“非法计划”处理（随后 decode 失败返回 4）。 */
bool is_topology_descriptor(const void* data, long long bytes) {
    if (data == nullptr ||
        bytes < static_cast<long long>(kTopologyDescriptorHeaderWords * sizeof(int32_t))) {
        return false;
    }
    int32_t magic = 0;
    std::memcpy(&magic, data, sizeof(magic));
    return magic == static_cast<int32_t>(kTopologyDescriptorMagic);
}

/* 拓扑描述符的受限顺序读取器：只读 int32（描述符字段全是 int32 字，
 * 包括形状 extent），越界返回 false；`at_end()` 要求恰好消费整段字节流。 */
class DescriptorReader {
  public:
    DescriptorReader(const void* data, long long bytes)
        : data_(static_cast<const uint8_t*>(data)), bytes_(bytes) {}

    bool read_i32(int32_t* value) {
        if (offset_ + static_cast<long long>(sizeof(int32_t)) > bytes_) {
            return false;
        }
        std::memcpy(value, data_ + offset_, sizeof(int32_t));
        offset_ += static_cast<long long>(sizeof(int32_t));
        return true;
    }

    bool at_end() const { return offset_ == bytes_; }
  private:
    const uint8_t* data_;
    long long bytes_;
    long long offset_ = 0;
};

/* 解析拓扑描述符（格式见文件头及 `einsum_topology.h`）：
 *   - 头部 8×int32 校验：version==1、total_bytes==bytes、dtype 在 0..3、
 *     num_inputs∈[1,64]、num_labels∈[0,200]、num_output∈[0,num_labels]；
 *     随后 4×int32 摘要原样拷贝为 16 字节 digest，前 8 字节形成查找 key；
 *   - 每个输入：rank∈[1,QCD_CUDA_MAX_RANK]、labels 合法且该输入内不重复、
 *     rank 个 extent 均为正（int32）；
 *   - 标签尺寸推断：同标签在不同操作数中可相等或一侧为 1（1↔N 广播），
 *     否则冲突失败；解析后所有 label 都必须有 >0 的 size；
 *   - 输出：num_output 个合法且互异的 label；
 *   - `DescriptorReader::at_end()` 必须为真（拒绝尾随字节）。
 * 成功时整体 move 到 `*descriptor`。 */
bool parse_topology_descriptor(
    const void* data, long long bytes, TopologyDescriptor* descriptor) {
    if (!is_topology_descriptor(data, bytes) || descriptor == nullptr) {
        return false;
    }
    DescriptorReader reader(data, bytes);
    int32_t header[kTopologyDescriptorHeaderWords] = {0};
    for (int32_t index = 0; index < kTopologyDescriptorHeaderWords; ++index) {
        if (!reader.read_i32(&header[index])) {
            return false;
        }
    }
    const int32_t version = header[1];
    const int32_t total_bytes = header[2];
    const int32_t dtype_id = header[3];
    const int32_t num_inputs = header[4];
    const int32_t num_labels = header[5];
    const int32_t num_output = header[6];
    if (version != static_cast<int32_t>(kTopologyDescriptorVersion) ||
        total_bytes != bytes || !topology_dtype_supported(dtype_id) ||
        num_inputs <= 0 || num_inputs > kTopologyDescriptorMaxInputs ||
        num_labels < 0 || num_labels > kTopologyDescriptorMaxLabels ||
        num_output < 0 || num_output > num_labels) {
        return false;
    }

    uint8_t digest[16] = {0};
    int32_t digest_words[kTopologyDescriptorDigestWords] = {0};
    for (int32_t index = 0; index < kTopologyDescriptorDigestWords; ++index) {
        if (!reader.read_i32(&digest_words[index])) {
            return false;
        }
    }
    std::memcpy(digest, digest_words, sizeof(digest));

    TopologyDescriptor candidate;
    candidate.dtype_id = dtype_id;
    candidate.num_inputs = num_inputs;
    candidate.num_labels = num_labels;
    candidate.key = topology_key_from_digest(digest);
    candidate.sizes.assign(static_cast<std::size_t>(num_labels), -1);
    candidate.input_labels.resize(static_cast<std::size_t>(num_inputs));
    candidate.input_shapes.resize(static_cast<std::size_t>(num_inputs));

    for (int32_t input = 0; input < num_inputs; ++input) {
        int32_t rank = 0;
        if (!reader.read_i32(&rank) || rank <= 0 ||
            rank > static_cast<int32_t>(QCD_CUDA_MAX_RANK)) {
            return false;
        }
        std::vector<int32_t> labels;
        labels.reserve(static_cast<std::size_t>(rank));
        for (int32_t axis = 0; axis < rank; ++axis) {
            int32_t label = 0;
            if (!reader.read_i32(&label) || label < 0 || label >= num_labels ||
                contains(labels, label)) {
                return false;
            }
            labels.push_back(label);
        }
        std::vector<int64_t> shape(static_cast<std::size_t>(rank), 0);
        for (int32_t axis = 0; axis < rank; ++axis) {
            int32_t extent = 0;
            if (!reader.read_i32(&extent) || extent <= 0) {
                return false;
            }
            shape[static_cast<std::size_t>(axis)] = extent;
            const int32_t label = labels[static_cast<std::size_t>(axis)];
            int64_t& size = candidate.sizes[static_cast<std::size_t>(label)];
            /* 同一标签在多个操作数里出现：允许 1 对 N 广播，其余一律拒绝。 */
            if (size < 0) {
                size = extent;
            } else if (size == extent) {
                continue;
            } else if (extent == 1) {
                continue;
            } else if (size == 1) {
                size = extent;
            } else {
                return false;
            }
        }
        candidate.input_labels[static_cast<std::size_t>(input)] = std::move(labels);
        candidate.input_shapes[static_cast<std::size_t>(input)] = std::move(shape);
    }

    std::vector<int32_t> output;
    output.reserve(static_cast<std::size_t>(num_output));
    for (int32_t axis = 0; axis < num_output; ++axis) {
        int32_t label = 0;
        if (!reader.read_i32(&label) || label < 0 || label >= num_labels ||
            contains(output, label)) {
            return false;
        }
        output.push_back(label);
    }
    candidate.output_labels = std::move(output);
    if (!reader.at_end()) {
        return false;
    }
    for (int64_t size : candidate.sizes) {
        if (size <= 0) {
            return false;
        }
    }
    *descriptor = std::move(candidate);
    return true;
}

/* 拓扑展开期间的活操作数：只保留标签序列（形状由 descriptor.sizes 推得）。
 * 位置对 `pairs` 指向 `live` 向量下标，每步先删较大位置再删较小位置，再把
 * 合并结果追加到末尾（与执行器活表约定一致）。 */
struct LiveOperand {
    std::vector<int32_t> labels;
};

/* 计算一步收缩的输出标签（中间体）：保留“最终输出标签”或仍存在于其它活
 * 操作数的标签；顺序固定为“两侧共有 batch 标签（按左侧顺序）→ 左侧独有 →
 * 右侧独有”，去重。与 `prepare_binary` 构造规范 pack 序一致，使后续步骤
 * 更易命中 pack 恒等。最后一步直接用 descriptor.output_labels（由调用方取）。 */
bool topology_step_output_labels(
    const std::vector<int32_t>& left,
    const std::vector<int32_t>& right,
    const std::vector<LiveOperand>& live,
    std::size_t left_position,
    std::size_t right_position,
    const std::vector<int32_t>& final_labels,
    std::vector<int32_t>* output) {
    output->clear();
    const auto survives = [&live, &final_labels, left_position, right_position](int32_t label) {
        if (contains(final_labels, label)) {
            return true;
        }
        for (std::size_t index = 0; index < live.size(); ++index) {
            if (index == left_position || index == right_position) {
                continue;
            }
            if (contains(live[index].labels, label)) {
                return true;
            }
        }
        return false;
    };
    /* 规范序：批次标（两侧共享）→ 左自由标 → 右自由标，与 `prepare_binary`
     * 构造 pack 序的顺序一致，后续步骤的 pack 更容易判定为恒等。 */
    for (int32_t label : left) {
        if (contains(right, label) && survives(label) && !contains(*output, label)) {
            output->push_back(label);
        }
    }
    for (int32_t label : left) {
        if (!contains(right, label) && survives(label) && !contains(*output, label)) {
            output->push_back(label);
        }
    }
    for (int32_t label : right) {
        if (!contains(left, label) && survives(label) && !contains(*output, label)) {
            output->push_back(label);
        }
    }
    return true;
}

/* -------------------------------------------------------------------------
 * 收缩序体检：表内序 vs 本描述符真实尺寸上的贪心参考序
 *
 * `topology_steps.h` 的文件头写明步序取自语料在**均匀 dim=4 超立方体**上的
 * greedy。等长时全部轴长相同、路径代价与轴长无关，因此任何等长探针都看不出
 * 问题；生产轴却是异形的（`Nev=100` / `Ns=4` / `Mom=1`），同一条步序可能多做
 * 几万倍乘加，还会把中间体顶到 4e8 元素 —— `kTopologyMaxIntermediateElements`
 * 只挡 2^31，挡得住越界、挡不住病态。
 *
 * 实测（`python -m pyqcd.testing.einsum.analyze_cuda_topology_order`，语料
 * 2582 条 × `dims("distill")`）：表内序相对 `contract_path(optimize="auto")`
 * 中位 60 倍、p90 9521 倍、最差 3.8e4 倍（seq=510/654，14 操作数，中间体
 * 4e8 元素）；相对本文件的贪心参考序中位 55 倍。参考序本身相对最优序中位只差
 * 1.1%，因此足以当尺子。
 *
 * 判据只用描述符自带的 sizes，没有任何机器相关常量：MAC = 每步「两侧标签并集」
 * 的元素数（与执行器的 pack + cuBLAS GEMM 一致）。表内序劣化超过
 * `kTopologyOrderTolerance` 倍就 fail closed，让上层回落带真实 path 搜索的
 * 通用路径 —— 与 KUPL 的 `_topology_pack_bound_reason` 同一思路。
 * ---------------------------------------------------------------------- */
constexpr int64_t kTopologyCostSaturation = int64_t(1) << 62;
/*: 表内序最多允许是参考序的多少倍。取 8：语料上该阈值与 16 落在同一个空档，
 * 被拒条数完全相同（1540/2582），因此判据对阈值取值不敏感。 */
constexpr int64_t kTopologyOrderTolerance = 8;

/* 拓扑体检用的饱和乘积：对 `labels` 的轴长逐步乘并饱和到
 * `kTopologyCostSaturation`；任一 extent<=0 返回 0。 */
int64_t topology_saturating_product(const TopologyDescriptor& descriptor,
                                    const std::vector<int32_t>& labels) {
    int64_t value = 1;
    for (int32_t label : labels) {
        const int64_t extent = descriptor.sizes[static_cast<std::size_t>(label)];
        if (extent <= 0) {
            return 0;
        }
        if (value > kTopologyCostSaturation / extent) {
            return kTopologyCostSaturation;
        }
        value *= extent;
    }
    return value;
}

/*: 一步二元收缩的乘加数：`prod(左 ∪ 右)`。执行器把它拆成 batch/M/K/N 后正是
 * 这一步的 GEMM 乘加数，因此两条序之间只有「谁和谁先缩」的差异。 */
/* 单步乘加数：prod(左标签并集 ∪ 右标签并集)，饱和到 cap。对应执行器
 * batch/M/K/N 拆分后的 GEMM MAC 数（含只在一侧的标签）。 */
int64_t topology_step_cost(const TopologyDescriptor& descriptor,
                           const std::vector<int32_t>& left,
                           const std::vector<int32_t>& right) {
    int64_t value = topology_saturating_product(descriptor, left);
    for (int32_t label : right) {
        if (contains(left, label)) {
            continue;
        }
        const int64_t extent = descriptor.sizes[static_cast<std::size_t>(label)];
        if (extent <= 0) {
            return 0;
        }
        if (value > kTopologyCostSaturation / extent) {
            return kTopologyCostSaturation;
        }
        value *= extent;
    }
    return value;
}

/*: 一条位置对序列在**本描述符尺寸**下的总乘加数。标签存活规则与
 * `topology_step_output_labels` 完全一致（最后一步取描述符的输出标签）。
 * 中文：同时校验每步位置范围/不重复；只有最后一步用最终输出标签，其余
 * 中间输出由 `topology_step_output_labels` 生成。总代价饱和到 cap。 */
bool topology_order_cost(const TopologyDescriptor& descriptor,
                         const int8_t* pairs, int32_t steps, int64_t* cost) {
    if (pairs == nullptr || steps <= 0 || cost == nullptr) {
        return false;
    }
    std::vector<LiveOperand> live(static_cast<std::size_t>(descriptor.num_inputs));
    for (int32_t input = 0; input < descriptor.num_inputs; ++input) {
        live[static_cast<std::size_t>(input)].labels =
            descriptor.input_labels[static_cast<std::size_t>(input)];
    }
    int64_t total = 0;
    for (int32_t step = 0; step < steps; ++step) {
        const int32_t left_position = pairs[2 * step];
        const int32_t right_position = pairs[2 * step + 1];
        if (left_position < 0 || right_position < 0 ||
            static_cast<std::size_t>(left_position) >= live.size() ||
            static_cast<std::size_t>(right_position) >= live.size() ||
            left_position == right_position) {
            return false;
        }
        const std::size_t first =
            static_cast<std::size_t>(std::min(left_position, right_position));
        const std::size_t second =
            static_cast<std::size_t>(std::max(left_position, right_position));
        const int64_t step_cost = topology_step_cost(
            descriptor, live[first].labels, live[second].labels);
        if (step_cost <= 0) {
            return false;
        }
        if (total > kTopologyCostSaturation - step_cost) {
            total = kTopologyCostSaturation;
        } else {
            total += step_cost;
        }
        std::vector<int32_t> output_labels;
        if (step + 1 == steps) {
            output_labels = descriptor.output_labels;
        } else if (!topology_step_output_labels(
                       live[first].labels, live[second].labels, live, first, second,
                       descriptor.output_labels, &output_labels)) {
            return false;
        }
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(second));
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(first));
        LiveOperand merged;
        merged.labels = std::move(output_labels);
        live.push_back(std::move(merged));
    }
    *cost = total;
    return true;
}

/*: 贪心参考序：每步挑「省下内存最多」的一对 —— 判据与 ``opt_einsum`` greedy 的
 * （中文补充：仅作 topology 表内序的体检尺子，不用于生成生产路径；
 * 每步选 `size12 - (size1+size2)` 最小者，平局按 size12 较小、再按下标
 * 顺序；位置对按 Int8 存储，最多支持 127 个活操作数。）
 * ``memory-removed`` 同口径 ``size12 - size1 - size2``（越小越省），并列时先比
 * 并集元素数、再比位置下标。全程只用描述符尺寸，不做任何路径空间搜索。
 *
 * 为什么不用「并集乘加最小」：语料里 ``Mom=1`` / ``Lt=1`` 让大量并集乘加数相等，
 * 「最小值」这类判据会先做一堆零成本的外积，参考序本身就能比生产最优序差 1.5e3 倍，
 * 于是守卫在该族上**漏放** 184 条实为 100 倍劣化的表序。改用 ``memory-removed``
 * 后同一语料漏放降到 32 条、误拒仍为 0（两条判据在同一份 2582 条语料上的对照见
 * ``pyqcd/testing/einsum/analyze_cuda_topology_order.py`` 的注释与产物）。
 *
 * 代价 O(steps · n² · 活表标签数)，且每个计划只算一次 —— V100 上实测 arity=16 的
 * 条目整条计划构建（含描述符解析）约 1.4 ms，相对「不体检」的 arity=7 条目仅多约
 * 0.45 ms，与执行期开销（µs 到 s 量级）相比可忽略。 */
bool topology_greedy_order(const TopologyDescriptor& descriptor,
                           std::vector<int8_t>* pairs) {
    if (pairs == nullptr || descriptor.num_inputs < 2) {
        return false;
    }
    std::vector<LiveOperand> live(static_cast<std::size_t>(descriptor.num_inputs));
    for (int32_t input = 0; input < descriptor.num_inputs; ++input) {
        live[static_cast<std::size_t>(input)].labels =
            descriptor.input_labels[static_cast<std::size_t>(input)];
    }
    pairs->clear();
    pairs->reserve(static_cast<std::size_t>(2 * (descriptor.num_inputs - 1)));
    while (live.size() > 1) {
        int32_t best_left = -1;
        int32_t best_right = -1;
        int64_t best_cost = 0;
        int64_t best_size = 0;
        for (std::size_t left = 0; left < live.size(); ++left) {
            for (std::size_t right = left + 1; right < live.size(); ++right) {
                const int64_t size12 = topology_step_cost(
                    descriptor, live[left].labels, live[right].labels);
                if (size12 <= 0) {
                    return false;
                }
                const int64_t size1 = topology_saturating_product(
                    descriptor, live[left].labels);
                const int64_t size2 = topology_saturating_product(
                    descriptor, live[right].labels);
                /* size1 + size2 可能饱和；两侧都 ≤ kTopologyCostSaturation，
                 * 因此差值落在 [-cap, cap] 内，不会溢出。 */
                const int64_t footprint =
                    (size1 > kTopologyCostSaturation - size2)
                        ? kTopologyCostSaturation
                        : size1 + size2;
                const int64_t cost = size12 - footprint;
                /* 严格小于：并列时下标小者优先，结果与实现无关、可复现。 */
                const bool better = best_left < 0 || cost < best_cost ||
                                    (cost == best_cost && size12 < best_size);
                if (better) {
                    best_left = static_cast<int32_t>(left);
                    best_right = static_cast<int32_t>(right);
                    best_cost = cost;
                    best_size = size12;
                }
            }
        }
        if (best_left < 0 ||
            best_left > std::numeric_limits<int8_t>::max() ||
            best_right > std::numeric_limits<int8_t>::max()) {
            return false;
        }
        pairs->push_back(static_cast<int8_t>(best_left));
        pairs->push_back(static_cast<int8_t>(best_right));
        const std::size_t first = static_cast<std::size_t>(best_left);
        const std::size_t second = static_cast<std::size_t>(best_right);
        std::vector<int32_t> output_labels;
        if (live.size() == 2) {
            output_labels = descriptor.output_labels;
        } else if (!topology_step_output_labels(
                       live[first].labels, live[second].labels, live, first, second,
                       descriptor.output_labels, &output_labels)) {
            return false;
        }
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(second));
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(first));
        LiveOperand merged;
        merged.labels = std::move(output_labels);
        live.push_back(std::move(merged));
    }
    return true;
}

/*: 表内序是否还值得执行。无法判定时一律返回 true（保持原行为，由
 * `topology_plan_from_table` 自己的越界/尺寸检查去兜底）。 */
/* 表内序体检：若表内序代价 <= `kTopologyOrderTolerance(8)` × 引用 greedy 序
 * 代价则接受；无法计算/饱和/形状不完整时保守返回 true（交由后续检查）。
 * 病态序返回 false，上层回落通用 version-2 路径（带真实 path 搜索）。 */
bool topology_order_acceptable(const TopologyDescriptor& descriptor,
                               const qcd_topology_order& order) {
    if (order.pairs == nullptr || order.steps <= 0 ||
        order.steps != descriptor.num_inputs - 1) {
        return true;
    }
    int64_t table_cost = 0;
    if (!topology_order_cost(descriptor, order.pairs, order.steps, &table_cost)) {
        return true;
    }
    std::vector<int8_t> greedy;
    if (!topology_greedy_order(descriptor, &greedy) || greedy.size() < 2) {
        return true;
    }
    int64_t greedy_cost = 0;
    if (!topology_order_cost(descriptor, greedy.data(),
                             static_cast<int32_t>(greedy.size() / 2), &greedy_cost)) {
        return true;
    }
    if (greedy_cost <= 0 ||
        table_cost >= kTopologyCostSaturation ||
        greedy_cost >= kTopologyCostSaturation) {
        return true;                     /* 饱和后无法比较，不因不确定而拒绝 */
    }
    return table_cost <= kTopologyOrderTolerance * greedy_cost;
}

/* 把拓扑步表展开成标准 ExecutionPlan：按 `order.pairs` 的活表位置对逐步
 * 生成 ExecutionStep（positions、两侧/输出标签及按 sizes 构造的 shape），
 * 最后一步输出标签强制为 descriptor.output_labels；每步输出元素数不得超过
 * `kTopologyMaxIntermediateElements(2^31)`，否则失败（UNSUPPORTED）。展开后
 * 的 plan 走与 version-2 完全相同的 `resolve_plan`/`prepare_execution`/
 * `execute_prepared`，因此数值口径一致。 */
bool topology_plan_from_table(
    const TopologyDescriptor& descriptor,
    const qcd_topology_order& order,
    pyqcd_einsum::ExecutionPlan* plan) {
    if (order.pairs == nullptr || order.steps <= 0 ||
        order.steps != descriptor.num_inputs - 1) {
        return false;
    }
    pyqcd_einsum::ExecutionPlan candidate;
    candidate.dtype_id = descriptor.dtype_id;
    candidate.num_inputs = descriptor.num_inputs;
    candidate.output_ndim = static_cast<int32_t>(descriptor.output_labels.size());
    candidate.sizes = descriptor.sizes;
    candidate.input_shapes = descriptor.input_shapes;
    candidate.output_labels = descriptor.output_labels;

    std::vector<LiveOperand> live(static_cast<std::size_t>(descriptor.num_inputs));
    for (int32_t input = 0; input < descriptor.num_inputs; ++input) {
        live[static_cast<std::size_t>(input)].labels =
            descriptor.input_labels[static_cast<std::size_t>(input)];
    }

    const auto shape_of = [&descriptor](const std::vector<int32_t>& labels) {
        std::vector<int64_t> shape(labels.size(), 0);
        for (std::size_t axis = 0; axis < labels.size(); ++axis) {
            shape[axis] = descriptor.sizes[static_cast<std::size_t>(labels[axis])];
        }
        return shape;
    };

    candidate.steps.reserve(static_cast<std::size_t>(order.steps));
    for (int32_t step_index = 0; step_index < order.steps; ++step_index) {
        const int32_t left_position = order.pairs[2 * step_index];
        const int32_t right_position = order.pairs[2 * step_index + 1];
        const std::size_t live_size = live.size();
        if (left_position < 0 || right_position < 0 ||
            static_cast<std::size_t>(left_position) >= live_size ||
            static_cast<std::size_t>(right_position) >= live_size ||
            left_position == right_position) {
            return false;
        }
        /* 位置对按升序记账：先擦大的，再擦小的（步表位置指的是紧凑活表）。 */
        const std::size_t first = static_cast<std::size_t>(
            std::min(left_position, right_position));
        const std::size_t second = static_cast<std::size_t>(
            std::max(left_position, right_position));

        pyqcd_einsum::ExecutionStep step;
        step.positions = {static_cast<int32_t>(first), static_cast<int32_t>(second)};
        const std::vector<int32_t>& first_labels = live[first].labels;
        const std::vector<int32_t>& second_labels = live[second].labels;
        const bool last_step = step_index + 1 == order.steps;
        std::vector<int32_t> output_labels;
        if (last_step) {
            output_labels = descriptor.output_labels;
        } else if (!topology_step_output_labels(
                       first_labels, second_labels, live, first, second,
                       descriptor.output_labels, &output_labels)) {
            return false;
        }
        step.inputs.resize(2);
        step.inputs[0].labels = first_labels;
        step.inputs[0].shape = shape_of(first_labels);
        step.inputs[1].labels = second_labels;
        step.inputs[1].shape = shape_of(second_labels);
        step.output.labels = output_labels;
        step.output.shape = shape_of(output_labels);
        candidate.steps.push_back(std::move(step));

        int64_t elements = 0;
        if (!checked_product(step.output.shape, &elements) ||
            elements > kTopologyMaxIntermediateElements) {
            return false;
        }

        LiveOperand merged;
        merged.labels = candidate.steps.back().output.labels;
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(second));
        live.erase(live.begin() + static_cast<std::ptrdiff_t>(first));
        live.push_back(std::move(merged));
    }
    if (candidate.steps.size() != static_cast<std::size_t>(order.steps) ||
        candidate.steps.back().output.labels != descriptor.output_labels) {
        return false;
    }
    *plan = std::move(candidate);
    return true;
}

/* 不在语料步表里的拓扑只接受极小的链式收缩（左到右），其余一律 UNSUPPORTED
 * 让上层回落到带真实 path 搜索的通用路径。
 * 中文：num_inputs==1 时生成单步一元步骤（positions={0}，输出标签取
 * descriptor.output_labels）；2..6 输入时生成 `(0,1)` 重复链式位置对，经
 * `topology_plan_from_table` 展开；超过 6 个输入返回 false。 */
bool topology_plan_chain(
    const TopologyDescriptor& descriptor, pyqcd_einsum::ExecutionPlan* plan) {
    if (descriptor.num_inputs < 1 || descriptor.num_inputs > 6) {
        return false;
    }
    if (descriptor.num_inputs == 1) {
        pyqcd_einsum::ExecutionPlan candidate;
        candidate.dtype_id = descriptor.dtype_id;
        candidate.num_inputs = 1;
        candidate.output_ndim = static_cast<int32_t>(descriptor.output_labels.size());
        candidate.sizes = descriptor.sizes;
        candidate.input_shapes = descriptor.input_shapes;
        candidate.output_labels = descriptor.output_labels;
        pyqcd_einsum::ExecutionStep step;
        step.positions = {0};
        step.inputs.resize(1);
        step.inputs[0].labels = descriptor.input_labels[0];
        step.inputs[0].shape = descriptor.input_shapes[0];
        step.output.labels = descriptor.output_labels;
        step.output.shape.resize(descriptor.output_labels.size(), 0);
        for (std::size_t axis = 0; axis < descriptor.output_labels.size(); ++axis) {
            step.output.shape[axis] =
                descriptor.sizes[static_cast<std::size_t>(descriptor.output_labels[axis])];
        }
        candidate.steps.push_back(std::move(step));
        *plan = std::move(candidate);
        return true;
    }
    std::vector<int8_t> pairs;
    pairs.reserve(static_cast<std::size_t>(2 * (descriptor.num_inputs - 1)));
    for (int32_t step = 0; step + 1 < descriptor.num_inputs; ++step) {
        pairs.push_back(0);
        pairs.push_back(1);
    }
    const qcd_topology_order order{pairs.data(),
                                   descriptor.num_inputs - 1};
    return topology_plan_from_table(descriptor, order, plan);
}

/* 拓扑描述符 -> 执行计划：先由结构指纹查表（`find_topology_entry`）；
 * 查不到则走 `topology_plan_chain`；查到后检查 order 索引范围、执行
 * `topology_order_acceptable` 病态体检（失败 reason="order-pathological"），
 * 再 `topology_plan_from_table`。`reason` 仅用于 trace 诊断。 */
bool build_topology_plan(
    const TopologyDescriptor& descriptor, pyqcd_einsum::ExecutionPlan* plan,
    const char** reason = nullptr) {
    const uint64_t fingerprint =
        topology_structure_fingerprint(descriptor.input_labels, descriptor.output_labels);
    const qcd_topology_entry* entry =
        find_topology_entry(descriptor.key, fingerprint);
    if (entry == nullptr) {
        if (reason != nullptr) {
            *reason = "table-miss";
        }
        return topology_plan_chain(descriptor, plan);
    }
    if (entry->order >= static_cast<uint16_t>(sizeof(kQcdTopoOrders) /
                                              sizeof(kQcdTopoOrders[0]))) {
        if (reason != nullptr) {
            *reason = "order-index";
        }
        return false;
    }
    const qcd_topology_order& order = kQcdTopoOrders[entry->order];
    /* 表内序由均匀 dim=4 定型，到异形生产轴上可能病态（见上面的体检说明）。
     * 病态即 fail closed：上层回落带真实 path 搜索的通用路径，而不是把一条
     * 多做几万倍乘加的步序列当真。 */
    if (!topology_order_acceptable(descriptor, order)) {
        if (reason != nullptr) {
            *reason = "order-pathological";
        }
        return false;
    }
    return topology_plan_from_table(descriptor, order, plan);
}

/* CUDA/cuBLAS 错误映射：成功 0；显存分配失败 2；其他（参数/执行/初始化等）
 * 统一为内部错误 3。上层入口不在返回值里细分具体 CUDA 错误码。 */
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

/* compiled context 魔数 "QCECONTX"（与 KUPL 的 "QCEKUPLX" 不同，防止跨库
 * 误解释）；stream 池上限 32（`PYQCD_EINSUM_CUDA_STREAMS` 只能调低/在此范围
 * 内限制）。`context_lifecycle_mutex` 保护 compile/destroy 与 execute 的并发
 * 生命周期（execute 持 shared lock，destroy 持 unique lock）。 */
constexpr uint64_t kCompiledContextMagic = 0x514345434f4e5458ULL;
constexpr int32_t kMaxCudaStreams = 32;
std::shared_mutex context_lifecycle_mutex;

// TODO: streams are scoped to one CUDA device; multi-device scheduling is not implemented.
/* 诊断：`PYQCD_EINSUM_TRACE` 存在即打印基础 trace（首次读取缓存为 static）。 */
bool trace_enabled() {
    static const bool enabled = std::getenv("PYQCD_EINSUM_TRACE") != nullptr;
    return enabled;
}

/* 解析 `PYQCD_EINSUM_CUDA_STREAMS`：未设/空/非法/<=0 返回 1；合法值截断到
 * `kMaxCudaStreams(32)`。实际使用数还要受可切分并行单元数（batch 或 m）
 * 限制，见 CudaWorkspace::prepare 与 execute_prepared。 */
int requested_stream_count() {
    const char* value = std::getenv("PYQCD_EINSUM_CUDA_STREAMS");
    if (value == nullptr || *value == '\0') {
        return 1;
    }
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed <= 0) {
        return 1;
    }
    return static_cast<int>(std::min<long>(parsed, kMaxCudaStreams));
}

/* 是否至少有一个 GEMM 步骤（用于决定是否创建 cuBLAS handle；纯 copy/
 * reduce/hadamard 计划不需要 cuBLAS）。 */
bool needs_gemm(const std::vector<PreparedStep>& steps) {
    for (const PreparedStep& step : steps) {
        if (step.kind == OperationKind::kGemm) {
            return true;
        }
    }
    return false;
}

/* 在设备 arena 基址上按“元素数 × dtype 字节数”偏移指针；调用前溢出与
 * 容量由 prepare/调用方保证（不在此处检查 null）。 */
void* offset_pointer(void* base, int64_t elements, int dtype_id) {
    const int64_t size = dtype_size(dtype_id);
    return static_cast<uint8_t*>(base) + elements * size;
}

constexpr uint64_t kLayoutFnvOffset = 0xCBF29CE484222325ULL;
constexpr uint64_t kLayoutFnvPrime = 0x100000001B3ULL;

/* 步骤布局指纹：只覆盖决定 arena 尺寸与偏移的字段（步骤种类、output_elements、
 * m/n/k/batch、是否输出 permute、两侧 pack 恒等标志）。布局相同即可直接
 * 复用上一次的 arena 与偏移表；布局不同但容量够时只重算偏移，不重新分配。 */
uint64_t layout_signature_of(const std::vector<PreparedStep>& steps) {
    uint64_t hash = kLayoutFnvOffset;
    const auto mix = [&hash](uint64_t value) {
        hash = (hash ^ value) * kLayoutFnvPrime;
    };
    mix(steps.size());
    for (const PreparedStep& step : steps) {
        mix(static_cast<uint64_t>(step.kind));
        mix(static_cast<uint64_t>(step.output_elements));
        mix(static_cast<uint64_t>(step.m));
        mix(static_cast<uint64_t>(step.n));
        mix(static_cast<uint64_t>(step.k));
        mix(static_cast<uint64_t>(step.batch));
        mix(step.permute_output ? 1u : 2u);
        mix(step.left_pack_identity ? 3u : 4u);
        mix(step.right_pack_identity ? 5u : 6u);
    }
    return hash;
}

/* 设备 workspace：把一次计划所需的所有显存合并为一块 arena：
 *   [各步骤输出区（按 PreparedStep 顺序累计 output_elements）]
 *   [最大 left_pack（batch*m*k）]
 *   [最大 right_pack（batch*k*n）]
 *   [最大 gemm_output（batch*m*n，仅输出 permute 时需要）]
 * 外加最多 32 个非阻塞 stream、每 worker 一个 cuBLAS handle（PointerMode=HOST）、
 * 记录 pack 完成与各 worker 完成的 event。`prepare` 以
 * `(initialized_, device, dtype, layout_signature)` 判断复用：签名相同直接
 * 返回；布局变化但总元素数不超容量时只更新偏移/worker；容量不足才释放并
 * 重新 cudaMalloc。`invalidate_layout()` 在换计划时让签名失配但保留 arena。
 * 当前实现未处理跨设备迁移：释放时会切回创建时设备再销毁资源。 */
class CudaWorkspace {
  public:
    CudaWorkspace() = default;
    CudaWorkspace(const CudaWorkspace&) = delete;
    CudaWorkspace& operator=(const CudaWorkspace&) = delete;

    ~CudaWorkspace() { release(); }

    /* 换一条拓扑只换布局，不换池子：arena 仅在容量不够时才重新 cudaMalloc。
     * `layout_signature_` 是步骤布局的指纹（步种类 + 各步 m/n/k/batch + 中间体
     * 元素数 + pack 恒等标志），布局变了就必须重算偏移；容量不足才扩容。
     * 这样同一进程里连续跑多条拓扑不再反复 free/alloc，也不再重建 cuBLAS 句柄。
     * 中文流程：
     *   1. 读取当前 device；若 device/dtype 变化或尚未初始化则不可复用；
     *   2. 汇总 output 前缀偏移、三段 pack 最大元素数、最大并行单元
     *      `max_batch=max(batch>1?batch:m)`；
     *   3. 依据环境变量与并发单元决定 wanted_streams，若复用且容量够则只
     *      调用 ensure_workers 并更新元数据，返回（mallocs=0）；
     *   4. 否则 release 旧资源、按新布局分配 arena、cudaMalloc、建立 worker，
     *      失败回滚 release；trace 时打印 elements/streams/mallocs 证据。 */
    int prepare(const std::vector<PreparedStep>& prepared, int dtype_id) {
        int device = -1;
        int status = map_cuda_error(cudaGetDevice(&device));
        if (status != QCD_STATUS_OK) {
            return status;
        }
        const uint64_t signature = layout_signature_of(prepared);
        const bool reusable = initialized_ && device_ == device &&
                              dtype_id_ == dtype_id &&
                              capacity_elements_ > 0;
        if (reusable && signature == layout_signature_) {
            return QCD_STATUS_OK;
        }

        std::vector<int64_t> output_offsets(prepared.size(), 0);
        int64_t output_elements = 0;
        int64_t max_left_pack = 0;
        int64_t max_right_pack = 0;
        int64_t max_gemm_output = 0;
        int64_t max_batch = 1;
        for (std::size_t index = 0; index < prepared.size(); ++index) {
            const PreparedStep& step = prepared[index];
            output_offsets[index] = output_elements;
            if (!add_checked(output_elements, step.output_elements, &output_elements)) {
                return QCD_STATUS_INVALID;
            }
            if (step.kind != OperationKind::kGemm) {
                continue;
            }
            int64_t elements = 0;
            int64_t temporary = 0;
            if (!multiply_checked(step.batch, step.m, &temporary) ||
                !multiply_checked(temporary, step.k, &elements)) {
                return QCD_STATUS_INVALID;
            }
            max_left_pack = std::max(max_left_pack, elements);
            if (!multiply_checked(step.batch, step.n, &temporary) ||
                !multiply_checked(temporary, step.k, &elements)) {
                return QCD_STATUS_INVALID;
            }
            max_right_pack = std::max(max_right_pack, elements);
            if (!multiply_checked(step.batch, step.m, &temporary) ||
                !multiply_checked(temporary, step.n, &elements)) {
                return QCD_STATUS_INVALID;
            }
            max_gemm_output = std::max(max_gemm_output, elements);
            const int64_t parallel_units = step.batch > 1 ? step.batch : step.m;
            max_batch = std::max(max_batch, parallel_units);
        }

        int64_t total_elements = output_elements;
        if (!add_checked(total_elements, max_left_pack, &total_elements) ||
            !add_checked(total_elements, max_right_pack, &total_elements) ||
            !add_checked(total_elements, max_gemm_output, &total_elements)) {
            return QCD_STATUS_INVALID;
        }

        const int wanted_streams = std::max(
            1, std::min(requested_stream_count(),
                        static_cast<int>(std::min<int64_t>(
                            max_batch, std::numeric_limits<int>::max()))));
        const bool reuse_arena = reusable && total_elements <= capacity_elements_;

        output_offsets_ = std::move(output_offsets);
        output_elements_ = output_elements;
        max_left_pack_ = max_left_pack;
        max_right_pack_ = max_right_pack;
        max_gemm_output_ = max_gemm_output;
        max_batch_ = max_batch;
        dtype_id_ = dtype_id;
        device_ = device;
        layout_signature_ = signature;

        if (reuse_arena) {
            storage_elements_ = capacity_elements_;
            status = ensure_workers(wanted_streams, needs_gemm(prepared));
            if (status != QCD_STATUS_OK) {
                release();
                return status;
            }
            initialized_ = true;
            if (trace_enabled()) {
                std::fprintf(
                    stderr,
                    "PYQCD_EINSUM_CUDA_WORKSPACE elements=%lld streams=%d "
                    "mallocs=0 reused=1 needed=%lld\n",
                    static_cast<long long>(storage_elements_), stream_count_,
                    static_cast<long long>(total_elements));
            }
            return QCD_STATUS_OK;
        }

        release();
        dtype_id_ = dtype_id;
        device_ = device;
        output_offsets_.resize(prepared.size(), 0);
        int64_t running = 0;
        for (std::size_t index = 0; index < prepared.size(); ++index) {
            output_offsets_[index] = running;
            running += prepared[index].output_elements;
        }
        output_elements_ = output_elements;
        max_left_pack_ = max_left_pack;
        max_right_pack_ = max_right_pack;
        max_gemm_output_ = max_gemm_output;
        max_batch_ = max_batch;
        layout_signature_ = signature;
        storage_elements_ = total_elements;
        capacity_elements_ = total_elements;
        std::size_t bytes = 0;
        if (!allocation_bytes(storage_elements_, dtype_id_, &bytes)) {
            release();
            return QCD_STATUS_INVALID;
        }
        status = map_cuda_error(cudaMalloc(&storage_, bytes));
        if (status != QCD_STATUS_OK) {
            release();
            return status;
        }
        status = ensure_workers(wanted_streams, needs_gemm(prepared));
        if (status != QCD_STATUS_OK) {
            release();
            return status;
        }
        initialized_ = true;
        if (trace_enabled()) {
            std::fprintf(
                stderr,
                "PYQCD_EINSUM_CUDA_WORKSPACE elements=%lld streams=%d mallocs=1\n",
                static_cast<long long>(storage_elements_), stream_count_);
        }
        return QCD_STATUS_OK;
    }

    void* output(std::size_t index) {
        return offset_pointer(storage_, output_offsets_[index], dtype_id_);
    }

    void* left_pack() {
        return offset_pointer(storage_, output_elements_, dtype_id_);
    }

    void* right_pack() {
        return offset_pointer(
            storage_, output_elements_ + max_left_pack_, dtype_id_);
    }

    void* gemm_output() {
        return offset_pointer(
            storage_, output_elements_ + max_left_pack_ + max_right_pack_, dtype_id_);
    }

    int workers(int64_t batch) const {
        return std::max(1, std::min(stream_count_, static_cast<int>(batch)));
    }

    cudaStream_t stream(int worker, int workers) const {
        return workers > 1 ? streams_[static_cast<std::size_t>(worker)] : nullptr;
    }

    cublasHandle_t handle(int worker) const {
        return handles_[static_cast<std::size_t>(worker)];
    }

    int begin_batch_split(int workers) {
        if (workers <= 1) {
            return QCD_STATUS_OK;
        }
        const cudaError_t record_error = cudaEventRecord(pack_event_, nullptr);
        if (record_error != cudaSuccess) {
            return map_cuda_error(record_error);
        }
        for (int worker = 0; worker < workers; ++worker) {
            const cudaError_t wait_error = cudaStreamWaitEvent(
                streams_[static_cast<std::size_t>(worker)], pack_event_, 0);
            if (wait_error != cudaSuccess) {
                return map_cuda_error(wait_error);
            }
        }
        return QCD_STATUS_OK;
    }

    int end_batch_split(int workers) {
        if (workers <= 1) {
            return QCD_STATUS_OK;
        }
        for (int worker = 0; worker < workers; ++worker) {
            const cudaError_t record_error = cudaEventRecord(
                done_events_[static_cast<std::size_t>(worker)],
                streams_[static_cast<std::size_t>(worker)]);
            if (record_error != cudaSuccess) {
                return map_cuda_error(record_error);
            }
        }
        for (int worker = 0; worker < workers; ++worker) {
            const cudaError_t wait_error = cudaStreamWaitEvent(
                nullptr, done_events_[static_cast<std::size_t>(worker)], 0);
            if (wait_error != cudaSuccess) {
                return map_cuda_error(wait_error);
            }
        }
        return QCD_STATUS_OK;
    }

    /* 让流/句柄池至少容纳 wanted 个 worker；只增不减，复用时不重建。
     * wanted>1 时按槽位补建非阻塞 stream 与 disable-timing event；with_gemm
     * 时补建 cuBLAS handle 并设 `CUBLAS_POINTER_MODE_HOST`（alpha/beta 是
     * 主机标量）；wanted==1 不创建额外 stream/event（使用默认流）。
     * stream_count_ 记录上次需要的 worker 数。 */
    int ensure_workers(int wanted, bool with_gemm) {
        if (wanted < 1) {
            wanted = 1;
        }
        const std::size_t size = static_cast<std::size_t>(wanted);
        if (streams_.size() < size) {
            streams_.resize(size, nullptr);
        }
        if (handles_.size() < size) {
            handles_.resize(size, nullptr);
        }
        if (done_events_.size() < size) {
            done_events_.resize(size, nullptr);
        }
        for (int index = 0; index < wanted; ++index) {
            const std::size_t slot = static_cast<std::size_t>(index);
            if (wanted > 1 && streams_[slot] == nullptr) {
                const cudaError_t error = cudaStreamCreateWithFlags(
                    &streams_[slot], cudaStreamNonBlocking);
                if (error != cudaSuccess) {
                    return map_cuda_error(error);
                }
            }
            if (wanted > 1 && done_events_[slot] == nullptr) {
                const cudaError_t error = cudaEventCreateWithFlags(
                    &done_events_[slot], cudaEventDisableTiming);
                if (error != cudaSuccess) {
                    return map_cuda_error(error);
                }
            }
            if (with_gemm && handles_[slot] == nullptr) {
                cublasHandle_t handle = nullptr;
                int status = map_cublas_status(cublasCreate(&handle));
                if (status != QCD_STATUS_OK) {
                    return status;
                }
                status = map_cublas_status(
                    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
                if (status != QCD_STATUS_OK) {
                    cublasDestroy(handle);
                    return status;
                }
                handles_[slot] = handle;
            }
        }
        if (wanted > 1 && pack_event_ == nullptr) {
            const cudaError_t error = cudaEventCreateWithFlags(
                &pack_event_, cudaEventDisableTiming);
            if (error != cudaSuccess) {
                return map_cuda_error(error);
            }
        }
        stream_count_ = wanted;
        return QCD_STATUS_OK;
    }

    /* 计划换了：偏移表作废，但 arena 留着（下一次 prepare 按新布局决定复用或扩容）。 */
    void invalidate_layout() { layout_signature_ = 0; }

    /* 释放全部设备资源：先切回创建时设备（若当前不同）、synchronize，再销毁
     * event/handle/stream 并 cudaFree arena，最后恢复调用方原设备。析构与
     * 扩容/报错路径共用；可重复调用（字段清零）。 */
    void release() {
        if (device_ >= 0) {
            int current_device = -1;
            if (cudaGetDevice(&current_device) == cudaSuccess) {
                cudaSetDevice(device_);
            }
            cudaDeviceSynchronize();
            if (pack_event_ != nullptr) {
                cudaEventDestroy(pack_event_);
            }
            for (cudaEvent_t event : done_events_) {
                if (event != nullptr) {
                    cudaEventDestroy(event);
                }
            }
            for (cublasHandle_t handle : handles_) {
                if (handle != nullptr) {
                    cublasDestroy(handle);
                }
            }
            for (cudaStream_t stream : streams_) {
                if (stream != nullptr) {
                    cudaStreamDestroy(stream);
                }
            }
            if (storage_ != nullptr) {
                cudaFree(storage_);
            }
            if (current_device >= 0 && current_device != device_) {
                cudaSetDevice(current_device);
            }
        }
        storage_ = nullptr;
        storage_elements_ = 0;
        capacity_elements_ = 0;
        layout_signature_ = 0;
        output_elements_ = 0;
        max_left_pack_ = 0;
        max_right_pack_ = 0;
        max_gemm_output_ = 0;
        max_batch_ = 1;
        stream_count_ = 1;
        device_ = -1;
        dtype_id_ = -1;
        pack_event_ = nullptr;
        output_offsets_.clear();
        done_events_.clear();
        handles_.clear();
        streams_.clear();
        initialized_ = false;
    }

  private:
    static bool add_checked(int64_t left, int64_t right, int64_t* result) {
        if (left < 0 || right < 0 ||
            left > std::numeric_limits<int64_t>::max() - right) {
            return false;
        }
        *result = left + right;
        return true;
    }

    void* storage_ = nullptr;
    int64_t storage_elements_ = 0;
    /* arena 的实际容量（元素）；`storage_elements_` 只用于 trace。 */
    int64_t capacity_elements_ = 0;
    uint64_t layout_signature_ = 0;
    int64_t output_elements_ = 0;
    int64_t max_left_pack_ = 0;
    int64_t max_right_pack_ = 0;
    int64_t max_gemm_output_ = 0;
    int64_t max_batch_ = 1;
    int dtype_id_ = -1;
    int device_ = -1;
    int stream_count_ = 1;
    bool initialized_ = false;
    cudaEvent_t pack_event_ = nullptr;
    std::vector<int64_t> output_offsets_;
    std::vector<cudaStream_t> streams_;
    std::vector<cublasHandle_t> handles_;
    std::vector<cudaEvent_t> done_events_;
};

// ``PYQCD_EINSUM_TRACE=2`` adds per-step CUDA-event timing to the trace output.
/* 中文：`PYQCD_EINSUM_TRACE` 数值 >=2 时启用逐步 CUDA event 计时（注意会
 * 插入同步/event 记录，只用于诊断；默认 TRACE=1 只有轻量日志）。 */
bool step_timing_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("PYQCD_EINSUM_TRACE");
        if (value == nullptr) {
            return false;
        }
        return std::atoi(value) >= 2;
    }();
    return enabled;
}

/* trace 打印用的步骤种类名（copy/reduce/hadamard/gemm；未知返回 "?"）。 */
const char* operation_kind_name(OperationKind kind) {
    switch (kind) {
        case OperationKind::kCopy:
            return "copy";
        case OperationKind::kReduce:
            return "reduce";
        case OperationKind::kHadamard:
            return "hadamard";
        case OperationKind::kGemm:
            return "gemm";
    }
    return "?";
}

/* 执行已准备的步骤序列（所有入口的公共内核）：
 *   1. 校验 workspace/prepared/output，调用 `workspace->prepare` 分配或复用
 *      arena；建立按节点编号索引的 `nodes` 指针表，输入节点来自 input_data；
 *   2. 若开启 step timing，为每步创建 start/stop CUDA event；
 *   3. 逐步分派：
 *        - kCopy/kReduce/kHadamard：直接调对应 provider（stream=nullptr），
 *          provider 缺失返回 INTERNAL；
 *        - kGemm：按 `left_pack_identity/right_pack_identity` 决定是否跳过
 *          左侧/右侧 `qcd_cuda_permute`；确定 GEMM 输出位置（需要输出
 *          permute 时写 workspace->gemm_output()，否则直接写步骤输出）；
 *          若 batch>1 则按 batch 维切分到 workers 个 stream，否则按 m 维
 *          切分（每 worker 处理一段 m），用 `begin_batch_split`/`end_batch_split`
 *          通过 pack_event/done_events 与默认流同步；每个 worker 使用自己的
 *          handle 与 stream 调 `qcd_cuda_batched_gemm`；之后若
 *          `permute_output` 调 `qcd_cuda_permute` 写到步骤输出；
 *   4. 任一步失败：同步设备、销毁计时 event 并返回错误（fail-closed）；
 *   5. 全部完成：把最终节点结果 `cudaMemcpyAsync` D2D 到调用方 output_data，
 *      然后 `cudaDeviceSynchronize`；trace=2 时打印每步 event 毫秒数（含跳过
 *      pack 的计数）；销毁 event 返回同步状态。
 * 注意：当前所有 provider 调用在默认流上用 nullptr；多 stream 只用于 GEMM
 * 分片，并通过 event 保证 pack 数据可见性与最终汇合。 */
int execute_prepared(
    const pyqcd_einsum::ExecutionPlan& plan,
    const std::vector<PreparedStep>& prepared,
    CudaWorkspace* workspace,
    const std::vector<void*>& input_data,
    void* output_data) {
    if (workspace == nullptr || prepared.empty() || output_data == nullptr) {
        return QCD_STATUS_INVALID;
    }
    const int dtype_id = plan.dtype_id;
    int status = workspace->prepare(prepared, dtype_id);
    if (status != QCD_STATUS_OK) {
        return status;
    }
    const int32_t num_nodes = plan.num_inputs + static_cast<int32_t>(prepared.size());
    std::vector<void*> nodes(static_cast<std::size_t>(num_nodes), nullptr);
    for (int32_t input = 0; input < plan.num_inputs; ++input) {
        nodes[static_cast<std::size_t>(input)] = input_data[static_cast<std::size_t>(input)];
    }

    const bool step_timing = step_timing_enabled();
    const std::size_t timing_count = step_timing ? prepared.size() : 0;
    std::vector<cudaEvent_t> timing_start(timing_count, nullptr);
    std::vector<cudaEvent_t> timing_stop(timing_count, nullptr);
    std::vector<int> timing_skipped(timing_count, 0);  // reserved: pack elision off
    if (step_timing) {
        for (std::size_t index = 0; index < timing_count; ++index) {
            if (cudaEventCreate(&timing_start[index]) != cudaSuccess ||
                cudaEventCreate(&timing_stop[index]) != cudaSuccess) {
                for (cudaEvent_t event : timing_start) {
                    if (event != nullptr) {
                        cudaEventDestroy(event);
                    }
                }
                for (cudaEvent_t event : timing_stop) {
                    if (event != nullptr) {
                        cudaEventDestroy(event);
                    }
                }
                timing_start.clear();
                timing_stop.clear();
                return QCD_STATUS_INTERNAL;
            }
        }
    }
    const auto destroy_timing = [&timing_start, &timing_stop] {
        for (cudaEvent_t event : timing_start) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
        for (cudaEvent_t event : timing_stop) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
    };
    if (step_timing) {
        cudaEventRecord(timing_start[0], nullptr);
    }

    for (std::size_t step_index = 0; step_index < prepared.size(); ++step_index) {
        const PreparedStep& step = prepared[step_index];
        void* step_output = workspace->output(step_index);
        nodes[static_cast<std::size_t>(step.output)] = step_output;

        switch (step.kind) {
            case OperationKind::kCopy:
                if (qcd_cuda_permute == nullptr) {
                    return QCD_STATUS_INTERNAL;
                }
                status = qcd_cuda_permute(
                    dtype_id, nodes[static_cast<std::size_t>(step.left)], step_output,
                    step.copy, nullptr);
                break;
            case OperationKind::kReduce:
                if (qcd_cuda_reduce == nullptr) {
                    return QCD_STATUS_INTERNAL;
                }
                status = qcd_cuda_reduce(
                    dtype_id, nodes[static_cast<std::size_t>(step.left)], step_output,
                    step.reduce, nullptr);
                break;
            case OperationKind::kHadamard:
                if (qcd_cuda_hadamard == nullptr) {
                    return QCD_STATUS_INTERNAL;
                }
                status = qcd_cuda_hadamard(
                    dtype_id,
                    nodes[static_cast<std::size_t>(step.left)],
                    nodes[static_cast<std::size_t>(step.right)],
                    step_output,
                    step.hadamard,
                    nullptr);
                break;
            case OperationKind::kGemm: {
                if (qcd_cuda_permute == nullptr || qcd_cuda_batched_gemm == nullptr) {
                    return QCD_STATUS_INTERNAL;
                }
                void* left_pack = workspace->left_pack();
                void* right_pack = workspace->right_pack();
                /* pack 恒等就不下发拷贝 kernel：操作数已经在 [batch,free,reduce]
                 * 的连续布局上，直接把它当 GEMM 的 A/B 用。 */
                void* left_data = nodes[static_cast<std::size_t>(step.left)];
                if (step.left_pack_identity) {
                    left_pack = left_data;
                } else {
                    status = qcd_cuda_permute(
                        dtype_id, left_data, left_pack, step.left_pack, nullptr);
                }
                if (status != QCD_STATUS_OK) {
                    destroy_timing();
                    return status;
                }
                void* right_data = nodes[static_cast<std::size_t>(step.right)];
                if (step.right_pack_identity) {
                    right_pack = right_data;
                } else {
                    status = qcd_cuda_permute(
                        dtype_id, right_data, right_pack, step.right_pack, nullptr);
                }
                if (status != QCD_STATUS_OK) {
                    destroy_timing();
                    return status;
                }
                if (step_timing) {
                    timing_skipped[step_index] =
                        (step.left_pack_identity ? 1 : 0) + (step.right_pack_identity ? 1 : 0);
                }
                void* gemm_output = step.permute_output ? workspace->gemm_output() : step_output;
                const bool split_batch = step.batch > 1;
                const int64_t parallel_units = split_batch ? step.batch : step.m;
                const int workers = workspace->workers(parallel_units);
                status = workspace->begin_batch_split(workers);
                for (int worker = 0; worker < workers && status == QCD_STATUS_OK; ++worker) {
                    const int64_t begin = parallel_units * worker / workers;
                    const int64_t end = parallel_units * (worker + 1) / workers;
                    const int64_t count = end - begin;
                    int64_t worker_m = step.m;
                    int64_t worker_batch = step.batch;
                    void* worker_left = left_pack;
                    void* worker_right = right_pack;
                    void* worker_output = gemm_output;
                    if (split_batch) {
                        worker_batch = count;
                        worker_left = offset_pointer(
                            left_pack, begin * step.m * step.k, dtype_id);
                        worker_right = offset_pointer(
                            right_pack, begin * step.n * step.k, dtype_id);
                        worker_output = offset_pointer(
                            gemm_output, begin * step.m * step.n, dtype_id);
                    } else {
                        worker_m = count;
                        worker_left = offset_pointer(
                            left_pack, begin * step.k, dtype_id);
                        worker_output = offset_pointer(
                            gemm_output, begin * step.n, dtype_id);
                    }
                    status = qcd_cuda_batched_gemm(
                        dtype_id, workspace->handle(worker), worker_left, worker_right,
                        worker_output, worker_m, step.n, step.k, worker_batch,
                        workspace->stream(worker, workers));
                }
                if (status == QCD_STATUS_OK) {
                    status = workspace->end_batch_split(workers);
                }
                if (trace_enabled() && status == QCD_STATUS_OK) {
                    std::fprintf(
                        stderr,
                        "PYQCD_EINSUM_CUDA_GEMM batch=%lld m=%lld n=%lld k=%lld streams=%d\n",
                        static_cast<long long>(step.batch), static_cast<long long>(step.m),
                        static_cast<long long>(step.n), static_cast<long long>(step.k), workers);
                }
                if (status == QCD_STATUS_OK && step.permute_output) {
                    status = qcd_cuda_permute(
                        dtype_id, gemm_output, step_output, step.output_permute, nullptr);
                }
                break;
            }
        }
        if (status != QCD_STATUS_OK) {
            cudaDeviceSynchronize();
            destroy_timing();
            return status;
        }
        if (step_timing) {
            cudaEventRecord(timing_stop[step_index], nullptr);
            if (step_index + 1 < prepared.size()) {
                cudaEventRecord(timing_start[step_index + 1], nullptr);
            }
        }
    }

    const int32_t final_node = prepared.back().output;
    int64_t final_elements = prepared.back().output_elements;
    std::size_t final_bytes = 0;
    if (!allocation_bytes(final_elements, dtype_id, &final_bytes)) {
        destroy_timing();
        return QCD_STATUS_INVALID;
    }
    if (final_elements > 0) {
        const cudaError_t copy_error = cudaMemcpyAsync(
            output_data, nodes[static_cast<std::size_t>(final_node)], final_bytes,
            cudaMemcpyDeviceToDevice, nullptr);
        if (copy_error != cudaSuccess) {
            destroy_timing();
            return map_cuda_error(copy_error);
        }
    }
    const cudaError_t sync_error = cudaDeviceSynchronize();
    if (step_timing) {
        for (std::size_t index = 0; index < timing_count; ++index) {
            float milliseconds = 0.0f;
            const bool measured =
                cudaEventElapsedTime(&milliseconds, timing_start[index],
                                     timing_stop[index]) == cudaSuccess;
            const PreparedStep& step = prepared[index];
            std::fprintf(
                stderr,
                "PYQCD_EINSUM_CUDA_STEP index=%zu kind=%s m=%lld n=%lld k=%lld "
                "batch=%lld pack_skipped=%d ms=%.4f\n",
                index, operation_kind_name(step.kind),
                static_cast<long long>(step.m), static_cast<long long>(step.n),
                static_cast<long long>(step.k), static_cast<long long>(step.batch),
                timing_skipped[index], measured ? milliseconds : -1.0f);
        }
    }
    destroy_timing();
    return map_cuda_error(sync_error);
}

/* compiled context 对象（`applyCompileQcd` 返回其堆指针的 int64 表示）：
 * 缓存解析后的 `ExecutionPlan`、节点解析结果 `resolved`、已准备步骤
 * `prepared`、复用中的 `CudaWorkspace`，以及串行化执行/释放的互斥量。
 * 注意 `applyCompileQcd` 只做解析/准备，不分配设备显存；首次 execute 才在
 * `execute_prepared` 中 prepare workspace。析构时释放 workspace 并清 magic。 */
struct CompiledContext {
    uint64_t magic = kCompiledContextMagic;
    pyqcd_einsum::ExecutionPlan plan;
    std::vector<ResolvedStep> resolved;
    std::vector<PreparedStep> prepared;
    CudaWorkspace workspace;
    std::mutex mutex;

    ~CompiledContext() {
        workspace.release();
        magic = 0;
    }
};

/* 解析并准备一个 context：decode（含最后一步输出标签==output_labels 检查）、
 * resolve（活表位置->节点 id）、prepare（描述符/GEMM 尺寸/permute）。任一
 * 失败返回 false，不分配设备内存。 */
bool initialize_context(const void* plan_data, CompiledContext* context) {
    if (plan_data == nullptr || context == nullptr ||
        !decode_execution_plan(plan_data, &context->plan)) {
        return false;
    }
    if (!resolve_plan(context->plan, &context->resolved) ||
        context->resolved.size() != context->plan.steps.size()) {
        return false;
    }
    if (!prepare_execution(context->plan, context->resolved, &context->prepared) ||
        context->prepared.size() != context->plan.steps.size()) {
        return false;
    }
    return true;
}

/* 用 context 执行一次：校验 magic；把 `tensors_address` 指向的 int64 设备地址
 * 数组（长度 num_inputs）还原成 input_data，`out_address` 指向 int64[1]（设备
 * 输出地址）；任一指针为空返回 INVALID。持有 context->mutex 串行执行（同一
 * context 不并发；不同 context 可并行，但共享当前 device）。 */
int execute_context(
    CompiledContext* context,
    long long tensors_address,
    long long out_address) {
    if (context == nullptr || context->magic != kCompiledContextMagic) {
        return QCD_STATUS_INVALID;
    }
    const int64_t* tensor_addresses = pointer_from_address<const int64_t>(tensors_address);
    const int64_t* out_addresses = pointer_from_address<const int64_t>(out_address);
    if (tensor_addresses == nullptr || out_addresses == nullptr) {
        return QCD_STATUS_INVALID;
    }

    std::vector<void*> input_data(
        static_cast<std::size_t>(context->plan.num_inputs), nullptr);
    for (int32_t input = 0; input < context->plan.num_inputs; ++input) {
        input_data[static_cast<std::size_t>(input)] =
            pointer_from_address<void>(tensor_addresses[input]);
        if (input_data[static_cast<std::size_t>(input)] == nullptr) {
            return QCD_STATUS_INVALID;
        }
    }
    void* output_data = pointer_from_address<void>(out_addresses[0]);
    if (output_data == nullptr) {
        return QCD_STATUS_INVALID;
    }

    std::lock_guard<std::mutex> lock(context->mutex);
    return execute_prepared(
        context->plan, context->prepared, &context->workspace, input_data, output_data);
}

/* `applyCompileQcd` 内部：要求 plan/params/out_context 地址非空；解析并准备
 * context 后把 `unique_ptr::release()` 的堆地址写入 `*out_context`。任何失败
 * 由 unique_ptr 自动释放，不触碰 destination。`params` 不消费。 */
int compile_entry(long long plan_address, long long params_address, long long out_context) {
    const void* plan_data = pointer_from_address<const void>(plan_address);
    const int32_t* params = pointer_from_address<const int32_t>(params_address);
    int64_t* destination = pointer_from_address<int64_t>(out_context);
    if (plan_data == nullptr || params == nullptr || destination == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    auto context = std::make_unique<CompiledContext>();
    if (!initialize_context(plan_data, context.get())) {
        return QCD_STATUS_INVALID;
    }
    *destination = static_cast<int64_t>(reinterpret_cast<std::uintptr_t>(context.release()));
    return QCD_STATUS_OK;
}

/* `applyContractQcd` 内部：每次建立临时栈上 context，解析/准备后执行；
 * 与 `applyCompiledQcd` 相比不复用解析结果/workspace——栈上 `CudaWorkspace`
 * 在函数返回时析构释放 arena/stream/handle（需要跨调用复用请走 compiled
 * context）。 */
int contract_entry(long long plan_address, long long tensors_address, long long out_address,
                   long long params_address) {
    const void* plan_data = pointer_from_address<const void>(plan_address);
    const int32_t* params = pointer_from_address<const int32_t>(params_address);
    if (plan_data == nullptr || params == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    CompiledContext context;
    if (!initialize_context(plan_data, &context)) {
        return QCD_STATUS_INVALID;
    }
    return execute_context(&context, tensors_address, out_address);
}

/* `applyCompiledQcd` 内部：shared_lock 保护 context 生命周期，校验 magic 与
 * params 非空后交给 execute_context；注意 `execute_context` 内部再取
 * context->mutex（与全局生命周期锁为两把锁）。 */
int compiled_entry(long long context_address, long long tensors_address, long long out_address,
                   long long params_address) {
    std::shared_lock<std::shared_mutex> lifecycle(context_lifecycle_mutex);
    CompiledContext* context = pointer_from_address<CompiledContext>(context_address);
    const int32_t* params = pointer_from_address<const int32_t>(params_address);
    if (context == nullptr || params == nullptr) {
        return QCD_STATUS_INVALID;
    }
    (void)params;
    return execute_context(context, tensors_address, out_address);
}

/* `applyDestroyQcd` 内部：唯一锁下校验 magic、清 magic 并 delete（析构会
 * 释放 workspace 的设备资源）。空/非法句柄静默返回。 */
void destroy_entry(long long context_address) {
    std::unique_lock<std::shared_mutex> lifecycle(context_lifecycle_mutex);
    CompiledContext* context = pointer_from_address<CompiledContext>(context_address);
    if (context == nullptr || context->magic != kCompiledContextMagic) {
        return;
    }
    context->magic = 0;
    delete context;
}

/* 检查执行所需 provider 是否全部链接可见（它们以 weak 声明在 einsum_cuda.h；
 * 缺实现时函数指针为 nullptr）。按步骤类型只要求实际会用到的 provider：
 * copy -> permute；reduce -> reduce；hadamard -> hadamard；gemm -> permute +
 * batched_gemm。返回 false 时入口返回 INTERNAL(3)，不伪造成功。 */
bool providers_available(const std::vector<PreparedStep>& prepared) {
    bool needs_permute = false;
    bool needs_reduce = false;
    bool needs_hadamard = false;
    bool needs_gemm = false;
    for (const PreparedStep& step : prepared) {
        switch (step.kind) {
            case OperationKind::kCopy:
                needs_permute = true;
                break;
            case OperationKind::kReduce:
                needs_reduce = true;
                break;
            case OperationKind::kHadamard:
                needs_hadamard = true;
                break;
            case OperationKind::kGemm:
                needs_permute = true;
                needs_gemm = true;
                break;
        }
    }
    return (!needs_permute || qcd_cuda_permute != nullptr) &&
           (!needs_reduce || qcd_cuda_reduce != nullptr) &&
           (!needs_hadamard || qcd_cuda_hadamard != nullptr) &&
           (!needs_gemm || qcd_cuda_batched_gemm != nullptr);
}

/* 拓扑入口的进程级缓存：仅保存**最近一次**字节流（原始 plan 或 descriptor
 * 字节副本）、dtype、解析/准备结果和 workspace；`matches` 用 dtype+长度+
 * `memcmp` 判断完全命中，未命中的新计划会替换它，但 workspace 只
 * `invalidate_layout`（arena/stream/handle 复用）。`mutex` 串行化整个
 * 拓扑调用（load/执行共用），避免缓存在并发调用中被替换。 */
struct TopologyProgram {
    std::mutex mutex;
    std::vector<uint8_t> bytes;
    int dtype_id = -1;
    pyqcd_einsum::ExecutionPlan plan;
    std::vector<ResolvedStep> resolved;
    std::vector<PreparedStep> prepared;
    CudaWorkspace workspace;

    bool matches(const void* plan_data, long long plan_len, int requested_dtype) {
        if (dtype_id != requested_dtype || bytes.empty() ||
            plan_len != static_cast<long long>(bytes.size())) {
            return false;
        }
        return std::memcmp(bytes.data(), plan_data, bytes.size()) == 0;
    }

    /* 加载新字节流：若为拓扑描述符，parse -> build_topology_plan（表未命中
     * 且 arity<=6 时走链式回落）-> ExecutionPlan；否则 decode version-2 计划。
     * 随后统一 resolve_plan -> prepare_execution -> providers_available；全部
     * 通过才替换缓存并保存字节副本（供后续 byte-compare），同时使 workspace
     * 布局签名失效。返回值 0/1/3/4，描述符解析失败/结构不支持为 4。 */
    int load(const void* plan_data, long long plan_len, int requested_dtype) {
        pyqcd_einsum::ExecutionPlan parsed;
        if (is_topology_descriptor(plan_data, plan_len)) {
            /* 描述符：结构 + 拓扑摘要 → 预编译步表 → 执行计划。
             * 一条 path 搜索都没有：顺序来自 topology_steps.h 的常量表。 */
            TopologyDescriptor descriptor;
            if (!parse_topology_descriptor(plan_data, plan_len, &descriptor)) {
                if (trace_enabled()) {
                    std::fprintf(stderr, "PYQCD_EINSUM_CUDA_TOPOLOGY reject=descriptor\n");
                }
                return QCD_TOPOLOGY_UNSUPPORTED;
            }
            if (descriptor.dtype_id != requested_dtype) {
                return QCD_STATUS_INVALID;
            }
            const char* reason = "";
            if (!build_topology_plan(descriptor, &parsed, &reason)) {
                if (trace_enabled()) {
                    std::fprintf(
                        stderr,
                        "PYQCD_EINSUM_CUDA_TOPOLOGY reject=%s key=0x%016llx arity=%d\n",
                        reason, static_cast<unsigned long long>(descriptor.key),
                        descriptor.num_inputs);
                }
                return QCD_TOPOLOGY_UNSUPPORTED;
            }
        } else if (!decode_execution_plan(plan_data, &parsed)) {
            return QCD_TOPOLOGY_UNSUPPORTED;
        }
        if (parsed.dtype_id != requested_dtype) {
            return QCD_STATUS_INVALID;
        }
        std::vector<ResolvedStep> candidate_resolved;
        std::vector<PreparedStep> candidate_prepared;
        if (!resolve_plan(parsed, &candidate_resolved) ||
            candidate_resolved.size() != parsed.steps.size() ||
            !prepare_execution(parsed, candidate_resolved, &candidate_prepared) ||
            candidate_prepared.size() != parsed.steps.size()) {
            return QCD_TOPOLOGY_UNSUPPORTED;
        }
        if (!providers_available(candidate_prepared)) {
            return QCD_STATUS_INTERNAL;
        }
        std::vector<uint8_t> candidate_bytes(
            static_cast<const uint8_t*>(plan_data),
            static_cast<const uint8_t*>(plan_data) + plan_len);
        /* 计划换了：偏移表作废，但 arena 留在池子里复用（容量够就不重新 malloc）。 */
        workspace.invalidate_layout();
        bytes = std::move(candidate_bytes);
        dtype_id = requested_dtype;
        plan = std::move(parsed);
        resolved = std::move(candidate_resolved);
        prepared = std::move(candidate_prepared);
        return QCD_STATUS_OK;
    }
};

TopologyProgram& topology_program() {
    static TopologyProgram program;
    return program;
}

/* 对设备地址 base 加字节偏移 offset（允许 0），检查负偏移与 uintptr 上溢；
 * 与 `topology_entry` 的 operand_offsets 配套，成功写 `*result`。 */
bool offset_pointer_checked(
    void* base, long long offset, void** result) {
    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(base);
    if (offset < 0 ||
        static_cast<std::uint64_t>(offset) >
            std::numeric_limits<std::uintptr_t>::max() - address) {
        return false;
    }
    *result = reinterpret_cast<void*>(address + static_cast<std::uintptr_t>(offset));
    return true;
}

/* `qcd_cuda_topology_apply` 内部：
 *   - 校验 plan/operands/output 非空、plan_len>0、stream==nullptr（不支持
 *     外部流）、n_operands>0、dtype 0..3；要求头部第 3 个字等于 plan_len
 *     （version-2 与描述符都在该位置存 total_bytes）；
 *   - 锁定 `TopologyProgram`；字节流完全命中则直接复用，否则 `load` 并
 *     处理返回码（1/3/4）；
 *   - 校验 n_operands == plan.num_inputs，把每个操作数基址 + 可选 offsets
 *     转为设备指针（空地址/溢出返回 1）；
 *   - 调 `execute_prepared`（workspace 复用；输出 D2D 拷贝并同步）。
 * 注意 `dtype_id` 与计划/描述符头 dtype 不一致由 load 返回 1。 */
int topology_entry(
    const void* plan_data,
    long long plan_len,
    void* const* operands,
    int n_operands,
    const long long* operand_offsets,
    void* output,
    int dtype_id,
    void* stream) {
    if (plan_data == nullptr || plan_len <= 0 || operands == nullptr ||
        output == nullptr || stream != nullptr || n_operands <= 0 ||
        !topology_dtype_supported(dtype_id)) {
        return QCD_STATUS_INVALID;
    }
    const bool descriptor = is_topology_descriptor(plan_data, plan_len);
    const long long minimum_bytes =
        static_cast<long long>((descriptor ? kTopologyDescriptorHeaderWords
                                           : 9) * sizeof(int32_t));
    if (plan_len < minimum_bytes ||
        static_cast<long long>(static_cast<const int32_t*>(plan_data)[2]) != plan_len) {
        return QCD_STATUS_INVALID;
    }
    TopologyProgram& program = topology_program();
    std::lock_guard<std::mutex> lock(program.mutex);
    if (!program.matches(plan_data, plan_len, dtype_id)) {
        const int status = program.load(plan_data, plan_len, dtype_id);
        if (status != QCD_STATUS_OK) {
            return status;
        }
    }
    if (n_operands != program.plan.num_inputs) {
        return QCD_STATUS_INVALID;
    }
    std::vector<void*> input_data(
        static_cast<std::size_t>(program.plan.num_inputs), nullptr);
    for (int32_t index = 0; index < program.plan.num_inputs; ++index) {
        void* base = operands[index];
        if (base == nullptr) {
            return QCD_STATUS_INVALID;
        }
        const long long offset =
            operand_offsets == nullptr ? 0 : operand_offsets[index];
        if (!offset_pointer_checked(base, offset, &input_data[static_cast<std::size_t>(index)])) {
            return QCD_STATUS_INVALID;
        }
    }
    return execute_prepared(
        program.plan, program.prepared, &program.workspace, input_data, output);
}

}  // namespace

/* 冻结导出入口（数值/编译/销毁）：
 *   - `applyContractQcd`：每次解析+准备，执行后释放临时 workspace；
 *   - `applyContractMpiQcd`：显式 fail-closed 桩，当前未实现 MPI 分片/collective；
 *   - `applyCompileQcd` / `applyCompiledQcd` / `applyDestroyQcd`：compiled
 *     context 生命周期；bad_alloc 映射 2，其它异常映射 3（destroy 吞异常）。 */
extern "C" QCD_EINSUM_API int applyContractQcd(
    long long plan, long long tensors, long long out, long long params) {
    try {
        return contract_entry(plan, tensors, out, params);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* MPI 入口占位：与 KUPL 侧不同，CUDA 侧尚未实现 MPI rank 分片/Allreduce；
 * 按“不假装支持”原则始终返回 QCD_STATUS_INVALID(1)，参数不触碰。上层不得
 * 把本符号视为可用 MPI 能力；Python 侧也没有绑定它。 */
extern "C" QCD_EINSUM_API int applyContractMpiQcd(
    long long plan, long long tensors, long long out, long long params) {
    (void)plan;
    (void)tensors;
    (void)out;
    (void)params;
    return QCD_STATUS_INVALID;
}

extern "C" QCD_EINSUM_API int applyCompileQcd(
    long long plan, long long params, long long out_context) {
    try {
        return compile_entry(plan, params, out_context);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

extern "C" QCD_EINSUM_API int applyCompiledQcd(
    long long context, long long tensors, long long out, long long params) {
    try {
        return compiled_entry(context, tensors, out, params);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

extern "C" QCD_EINSUM_API void applyDestroyQcd(long long context) {
    try {
        destroy_entry(context);
    } catch (...) {
    }
}

/* 扩展拓扑入口（`QCD_CUDA_TOPOLOGY_API` = default visibility，由
 * `libpyqcdeinsum_cuda.so` 导出；Cython 扩展并不绑定它，`cuda/_program.py`
 * 用 ctypes 按名加载）。异常边界同其他入口；任何非 0 不保证 out 完整。 */
extern "C" QCD_CUDA_TOPOLOGY_API int qcd_cuda_topology_apply(
    const void* plan,
    long long plan_len,
    void* const* operands,
    int n_operands,
    const long long* operand_offsets,
    void* out,
    int dtype_id,
    void* stream) {
    try {
        return topology_entry(
            plan, plan_len, operands, n_operands, operand_offsets, out, dtype_id,
            stream);
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}
