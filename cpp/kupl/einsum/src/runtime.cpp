/*
 * ============================================================================
 * runtime.cpp — version-2 执行计划的解析、校验与 pair/unary 布局分析实现
 * ============================================================================
 *
 * 一、文件职责
 *   实现 `einsum_runtime.h` 声明的共享运行时：
 *     * `parse_execution_plan`：把 `_native_plan.py::encode_execution_plan`
 *       生成的字节流解析成 `ExecutionPlan`，并完成全量结构校验；
 *     * `analyze_pair` / `analyze_unary`：把单步操作数标签/形状转成规范
 *       GEMM 或一元布局（pack 置换、M/N/K/batch 尺寸）；
 *     * 连续步长、溢出安全乘积等公共小工具。
 *
 * 二、在原生收缩栈中的位置
 *   - 本 TU 同时被 KUPL 与 CUDA 构建编译：
 *       * KUPL：`apply_contract.cpp`（数值执行）、`topology_apply.cpp`
 *         （编译期步表入口）直接链接；
 *       * CUDA：`apply_contract.cu` 直接 `#include "einsum_runtime.h"` 并
 *         链接本 TU（share plan/runtime 源，避免复制）。
 *     CUDA 侧在解析之后另有自己的 `resolve_plan`/`prepare_execution`
 *     （见 `cpp/cuda/einsum/src/apply_contract.cu`），它把活表位置解析成
 *     节点 id 并生成 `PreparedStep`；本源文件只负责通用格式与数学布局。
 *   - 规划器 `plan_core.cpp` 不依赖本文件。
 *
 * 三、数据布局 / 格式契约
 *   - 计划头是 9 个 int32：magic=0x51434532 ("QCE2")、version=2、
 *     total_bytes、num_inputs、num_steps、num_symbols、output_ndim、dtype_id、
 *     reserved。`total_bytes` 必须与实际长度相等且 <= 2^30。
 *   - 头部之后是 `num_symbols` 个 int64 轴长（读取器要求 offset 对齐到 8；
 *     编码器在 9*4=36 字节后补齐到 40 字节），然后依次是输入形状、输出标签、
 *     各步骤（arity、positions、inputs 标签表、output 标签表）；每个 int64 在
 *     读取器内按相对偏移做 8 字节对齐。
 *   - `sizes` 非负；所有 label 必须在 `[0, num_symbols)`；每个标签序列必须
 *     无重复；步骤 arity 只能是 1 或 2；解析必须恰好消费完 `total_bytes`，
 *     有尾随字节即拒绝。
 *   - 上限：rank<=64、inputs<=65536、steps<=2^20、symbols<=2^20、plan<=1 GiB。
 *
 * 四、布局分析语义
 *   - `analyze_pair` 把标签分为：
 *       batch   = 左、右、输出三者共有（按输出标签顺序）；
 *       sum     = 左、右共有但不在输出中；
 *       left_free / right_free = 只在一侧出现且在输出中；
 *     规范序 left=[batch,left_free,sum]、right=[batch,right_free,sum]、
 *     out=[batch,left_free,right_free]；`*_perm` 是规范序各轴在源中的物理轴
 *     位置，`*_packed_shape` 给出重排形状，`*_is_packed` 标记是否需要拷贝。
 *   - 不支持纯归约轴（只在一侧出现且既不在输出也不在另一侧）——返回 false，
 *     这类步骤由 dedicated reduce kernel 或上层拆分处理。
 *   - `analyze_unary` 要求输出标签都在输入中存在；允许消去轴（reduction）或
 *     纯重排（permutation）；`input_perm` 只保留输出中仍存在的输入轴位置。
 *
 * 五、错误/状态与 Python 对应
 *   - 所有函数无状态、可重入；失败通过 bool + `error`/`reason` 文本表达，
 *     由 C ABI 入口统一映射为 `QCD_STATUS_INVALID(1)`。
 *   - 计划格式与 Python `pyqcd/einsum/_native_plan.py` 的
 *     `_Reader`/`decode_execution_plan` 保持一致；`_native.py::execute/compile`、
 *     `kupl/einsum.py`、`cuda/_program.py`、`cuda/einsum.pyx` 均消费该格式。
 *
 * 六、注意事项
 *   - 广播（实际 extent=1 对计划 size>1）不在此处展开；实际输入形状校验在
 *     执行层（`apply_contract.cpp::validate_actual_shape` 与 CUDA
 *     `resolve_plan`/`prepare_execution`）完成。
 *   - `read_labels` 限制 rank<=64；`unique_labels` 用哈希集合检查重复标签，
 *     复杂度线性，但不接受同一操作数内的 Einstein 对角重复下标。
 */

#include "einsum_runtime.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace pyqcd_einsum {
namespace {

/* 与 Python `_native_plan.py` 的 _MAX_RANK/_MAX_INPUTS/_MAX_STEPS/
 * _MAX_SYMBOLS/_MAX_PLAN_BYTES 逐值一致；解析前先做头部范围检查，防止后续
 * 向量分配/乘法被恶意长度放大。 */
constexpr int32_t kMaxRank = 64;
constexpr int32_t kMaxInputs = 1 << 16;
constexpr int32_t kMaxSteps = 1 << 20;
constexpr int32_t kMaxSymbols = 1 << 20;
constexpr uint64_t kMaxPlanBytes = uint64_t(1) << 30;

/* 受限字节流读取器：不信任调用方缓冲区大小，所有读取先做剩余长度检查，
 * 并用 memcpy 避免未对齐访问 UB。`read_i64` 会先把当前偏移向上对齐到 8
 * （编码器在 int64 表前插入 0 填充；因为子读取器的起点本身已对齐，相对
 * 对齐与绝对对齐等价）。 */
class Reader {
  public:
    Reader(const void* data, std::size_t limit) : data_(static_cast<const uint8_t*>(data)), limit_(limit) {}

    bool read_i32(int32_t* value) {
        if (offset_ + sizeof(int32_t) > limit_) {
            return false;
        }
        std::memcpy(value, data_ + offset_, sizeof(int32_t));
        offset_ += sizeof(int32_t);
        return true;
    }

    bool read_i64(int64_t* value) {
        const std::size_t aligned = (offset_ + alignof(int64_t) - 1) & ~(alignof(int64_t) - 1);
        if (aligned + sizeof(int64_t) > limit_) {
            return false;
        }
        std::memcpy(value, data_ + aligned, sizeof(int64_t));
        offset_ = aligned + sizeof(int64_t);
        return true;
    }

    std::size_t offset() const { return offset_; }

  private:
    const uint8_t* data_;
    std::size_t limit_;
    std::size_t offset_ = 0;
};

/* 读取 `int32 rank` + `int32 labels[rank]`；rank 必须在 [0,64]，每个 label 在
 * [0,num_symbols)。只做范围校验，重复标签由调用方再用 unique_labels 检查。 */
bool read_labels(Reader* reader, std::vector<int32_t>* labels, int32_t num_symbols) {
    int32_t rank = 0;
    if (!reader->read_i32(&rank) || rank < 0 || rank > kMaxRank) {
        return false;
    }
    labels->assign(static_cast<std::size_t>(rank), 0);
    for (int32_t index = 0; index < rank; ++index) {
        int32_t label = 0;
        if (!reader->read_i32(&label) || label < 0 || label >= num_symbols) {
            return false;
        }
        (*labels)[static_cast<std::size_t>(index)] = label;
    }
    return true;
}

/* 标签无重复判定；native 执行器不支持同操作数内的重复下标（如 "ii"）。 */
bool unique_labels(const std::vector<int32_t>& labels) {
    return std::unordered_set<int32_t>(labels.begin(), labels.end()).size() == labels.size();
}

bool contains(const std::vector<int32_t>& labels, int32_t value) {
    return std::find(labels.begin(), labels.end(), value) != labels.end();
}

int32_t position_of(const std::vector<int32_t>& labels, int32_t value) {
    const auto found = std::find(labels.begin(), labels.end(), value);
    return found == labels.end() ? -1 : static_cast<int32_t>(found - labels.begin());
}

bool valid_symbol(int32_t label, const std::vector<int64_t>& sizes) {
    return label >= 0 && static_cast<std::size_t>(label) < sizes.size();
}

}  // namespace

/* C 行主序连续步长（元素单位）：最后一个轴步长 1，向前逐轴乘以下一轴长度。
 * 空 shape 返回空向量；不检查溢出（调用方先经 checked_product 校验）。 */
std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (std::size_t index = shape.size(); index > 1; --index) {
        strides[index - 2] = strides[index - 1] * shape[index - 1];
    }
    return strides;
}

/* 溢出安全形状乘积：任何负 extents 或乘法溢出都把 `*ok` 置 false 并返回 0；
 * 空 shape（标量）返回 1。注意计数为 0 的轴合法且乘积归零。 */
int64_t checked_product(const std::vector<int64_t>& shape, bool* ok) {
    int64_t product = 1;
    for (int64_t extent : shape) {
        if (extent < 0 || (extent != 0 && product > std::numeric_limits<int64_t>::max() / extent)) {
            *ok = false;
            return 0;
        }
        product *= extent;
    }
    return product;
}

/* TensorMeta 的逐轴元素总数：先要求 labels 与 shape 同长，再走 checked_product。 */
int64_t element_count(const TensorMeta& tensor, bool* ok) {
    if (tensor.shape.size() != tensor.labels.size()) {
        *ok = false;
        return 0;
    }
    return checked_product(tensor.shape, ok);
}

/* 解析 version-2 执行计划（格式摘要见文件头）。步骤：
 *   1. 校验 data/plan 非空、magic/version、total_bytes 范围与上限；
 *   2. 校验头部 8 个计数字段范围，并检查 dtype_id 为 0..3；
 *   3. 跳过 9 个 int32 头（Reader 推进到 36 字节），对齐到 8 字节后读取
 *      sizes[num_symbols]（必须 >=0）；
 *   4. 从 sizes 之后的字节构造 body Reader，读取每个输入 shape（rank<=64、
 *      extent>=0）、输出标签（合法且唯一）、每个步骤：
 *        arity in {1,2}、positions 非负、各输入/输出标签序列合法且唯一，
 *        并按 sizes 回填每个 TensorMeta 的 shape；
 *   5. body 必须恰好读到末尾（拒绝尾随字节）。
 * 任一步失败返回 false，错误文本写入 `*error`（可为 nullptr）；此时不保证
 * `*plan` 被修改（成功时整体 move 赋值）。所有字段均为副本，不保留 data 指针。 */
bool parse_execution_plan(const void* data, ExecutionPlan* plan, std::string* error) {
    if (data == nullptr || plan == nullptr) {
        if (error != nullptr) {
            *error = "plan pointer is null";
        }
        return false;
    }
    const int32_t* header = static_cast<const int32_t*>(data);
    if (header[0] != static_cast<int32_t>(kExecutionMagic)) {
        if (error != nullptr) {
            *error = "bad execution-plan magic";
        }
        return false;
    }
    if (header[1] != static_cast<int32_t>(kExecutionVersion)) {
        if (error != nullptr) {
            *error = "unsupported execution-plan version";
        }
        return false;
    }
    const int64_t total_bytes = header[2];
    if (total_bytes <= 0 || static_cast<uint64_t>(total_bytes) > kMaxPlanBytes) {
        if (error != nullptr) {
            *error = "invalid execution-plan byte count";
        }
        return false;
    }
    const int32_t num_inputs = header[3];
    const int32_t num_steps = header[4];
    const int32_t num_symbols = header[5];
    const int32_t output_ndim = header[6];
    const int32_t dtype_id = header[7];
    if (num_inputs < 0 || num_inputs > kMaxInputs || num_steps < 0 || num_steps > kMaxSteps ||
        num_symbols < 0 || num_symbols > kMaxSymbols || output_ndim < 0 || output_ndim > kMaxRank ||
        dtype_id < QCD_DTYPE_COMPLEX128 || dtype_id > QCD_DTYPE_FLOAT32) {
        if (error != nullptr) {
            *error = "execution-plan header is out of range";
        }
        return false;
    }

    Reader reader(data, static_cast<std::size_t>(total_bytes));
    for (int32_t index = 0; index < 9; ++index) {
        int32_t ignored = 0;
        if (!reader.read_i32(&ignored)) {
            return false;
        }
    }
    const std::size_t aligned_sizes = (reader.offset() + alignof(int64_t) - 1) &
                                      ~(alignof(int64_t) - 1);
    if (aligned_sizes > static_cast<std::size_t>(total_bytes)) {
        return false;
    }
    Reader sizes_reader(static_cast<const uint8_t*>(data) + aligned_sizes,
                        static_cast<std::size_t>(total_bytes) - aligned_sizes);
    std::vector<int64_t> sizes(static_cast<std::size_t>(num_symbols), 0);
    for (int32_t index = 0; index < num_symbols; ++index) {
        if (!sizes_reader.read_i64(&sizes[static_cast<std::size_t>(index)]) || sizes[static_cast<std::size_t>(index)] < 0) {
            if (error != nullptr) {
                *error = "invalid symbol-size table";
            }
            return false;
        }
    }
    const std::size_t after_sizes = aligned_sizes + sizes_reader.offset();
    Reader body(static_cast<const uint8_t*>(data) + after_sizes,
                static_cast<std::size_t>(total_bytes) - after_sizes);

    ExecutionPlan parsed;
    parsed.dtype_id = dtype_id;
    parsed.num_inputs = num_inputs;
    parsed.output_ndim = output_ndim;
    parsed.sizes = std::move(sizes);
    parsed.input_shapes.resize(static_cast<std::size_t>(num_inputs));
    for (int32_t input = 0; input < num_inputs; ++input) {
        int32_t rank = 0;
        if (!body.read_i32(&rank) || rank < 0 || rank > kMaxRank) {
            if (error != nullptr) {
                *error = "invalid input rank";
            }
            return false;
        }
        parsed.input_shapes[static_cast<std::size_t>(input)].resize(static_cast<std::size_t>(rank));
        for (int32_t axis = 0; axis < rank; ++axis) {
            int64_t extent = 0;
            if (!body.read_i64(&extent) || extent < 0) {
                if (error != nullptr) {
                    *error = "invalid input shape";
                }
                return false;
            }
            parsed.input_shapes[static_cast<std::size_t>(input)][static_cast<std::size_t>(axis)] = extent;
        }
    }
    parsed.output_labels.resize(static_cast<std::size_t>(output_ndim));
    for (int32_t axis = 0; axis < output_ndim; ++axis) {
        int32_t label = 0;
        if (!body.read_i32(&label) || !valid_symbol(label, parsed.sizes)) {
            if (error != nullptr) {
                *error = "invalid output label";
            }
            return false;
        }
        parsed.output_labels[static_cast<std::size_t>(axis)] = label;
    }
    if (!unique_labels(parsed.output_labels)) {
        if (error != nullptr) {
            *error = "duplicate output label";
        }
        return false;
    }

    parsed.steps.resize(static_cast<std::size_t>(num_steps));
    for (int32_t step_index = 0; step_index < num_steps; ++step_index) {
        ExecutionStep& step = parsed.steps[static_cast<std::size_t>(step_index)];
        int32_t arity = 0;
        if (!body.read_i32(&arity) || arity < 1 || arity > 2) {
            if (error != nullptr) {
                *error = "execution step arity must be one or two";
            }
            return false;
        }
        step.positions.resize(static_cast<std::size_t>(arity));
        for (int32_t operand = 0; operand < arity; ++operand) {
            if (!body.read_i32(&step.positions[static_cast<std::size_t>(operand)]) ||
                step.positions[static_cast<std::size_t>(operand)] < 0) {
                if (error != nullptr) {
                    *error = "invalid operand position";
                }
                return false;
            }
        }
        step.inputs.resize(static_cast<std::size_t>(arity));
        for (int32_t operand = 0; operand < arity; ++operand) {
            TensorMeta& input = step.inputs[static_cast<std::size_t>(operand)];
            if (!read_labels(&body, &input.labels, num_symbols) || !unique_labels(input.labels)) {
                if (error != nullptr) {
                    *error = "native execution does not support repeated labels within an operand";
                }
                return false;
            }
            input.shape.resize(input.labels.size());
            for (std::size_t axis = 0; axis < input.labels.size(); ++axis) {
                input.shape[axis] = parsed.sizes[static_cast<std::size_t>(input.labels[axis])];
            }
        }
        if (!read_labels(&body, &step.output.labels, num_symbols) || !unique_labels(step.output.labels)) {
            if (error != nullptr) {
                *error = "invalid step output labels";
            }
            return false;
        }
        step.output.shape.resize(step.output.labels.size());
        for (std::size_t axis = 0; axis < step.output.labels.size(); ++axis) {
            step.output.shape[axis] = parsed.sizes[static_cast<std::size_t>(step.output.labels[axis])];
        }
    }
    if (body.offset() != static_cast<std::size_t>(total_bytes) - after_sizes) {
        if (error != nullptr) {
            *error = "execution plan has trailing bytes";
        }
        return false;
    }
    *plan = std::move(parsed);
    return true;
}

/* 二元步骤布局分析（详细语义见文件头第四节）。实现要点：
 *   - 先要求 plan 非空、左/右/输出标签各自唯一；
 *   - 分别校验左、右侧标签：一侧独有的标签必须出现在输出中，否则视为纯归约
 *     并给出 "requires a dedicated reduce kernel" 原因；
 *   - 输出标签必须至少出现在一侧，否则拒绝；
 *   - batch_labels 按输出顺序收集两侧共有标签；sum_labels 按左侧顺序收集
 *     两侧共有但不在输出中的标签；
 *   - left_free/right_free 分别是只在一侧出现且在输出中的标签；
 *   - 生成 left/right/output 的规范序 perm 与 packed_shape；计算
 *     batches/m/n/k（乘法不检查溢出：由上层尺寸总量/分配阶段校验）；
 *     `*_is_packed` 与恒等排列比较得到。
 * 成功时整体 move 到 `*plan`，失败返回 false 并保留 `result.reason`（仅在
 * 局部对象中，直到成功才写出）。 */
bool analyze_pair(
    const TensorMeta& left,
    const TensorMeta& right,
    const TensorMeta& output,
    const std::vector<int64_t>& sizes,
    PairPlan* plan) {
    if (plan == nullptr || !unique_labels(left.labels) || !unique_labels(right.labels) ||
        !unique_labels(output.labels)) {
        return false;
    }
    PairPlan result;
    result.left_labels = left.labels;
    result.right_labels = right.labels;
    result.output_labels = output.labels;

    std::unordered_set<int32_t> left_set(left.labels.begin(), left.labels.end());
    std::unordered_set<int32_t> right_set(right.labels.begin(), right.labels.end());
    std::unordered_set<int32_t> output_set(output.labels.begin(), output.labels.end());

    for (int32_t label : left.labels) {
        if (!valid_symbol(label, sizes)) {
            result.reason = "invalid left label";
            return false;
        }
        const bool in_right = right_set.count(label) != 0;
        const bool in_output = output_set.count(label) != 0;
        if (!in_output && !in_right) {
            result.reason = "left-only reduction requires a dedicated reduce kernel";
            return false;
        }
    }
    for (int32_t label : right.labels) {
        if (!valid_symbol(label, sizes)) {
            result.reason = "invalid right label";
            return false;
        }
        const bool in_left = left_set.count(label) != 0;
        const bool in_output = output_set.count(label) != 0;
        if (!in_output && !in_left) {
            result.reason = "right-only reduction requires a dedicated reduce kernel";
            return false;
        }
    }
    for (int32_t label : output.labels) {
        if (!valid_symbol(label, sizes) || (left_set.count(label) == 0 && right_set.count(label) == 0)) {
            result.reason = "output label is absent from both operands";
            return false;
        }
    }

    for (int32_t label : output.labels) {
        if (left_set.count(label) != 0 && right_set.count(label) != 0) {
            result.batch_labels.push_back(label);
        }
    }
    for (int32_t label : left.labels) {
        if (right_set.count(label) != 0 && output_set.count(label) == 0) {
            result.sum_labels.push_back(label);
        }
    }

    std::vector<int32_t> left_free;
    for (int32_t label : left.labels) {
        if (right_set.count(label) == 0) {
            left_free.push_back(label);
            result.left_perm.push_back(position_of(left.labels, label));
        }
    }
    std::vector<int32_t> right_free;
    for (int32_t label : right.labels) {
        if (left_set.count(label) == 0) {
            right_free.push_back(label);
            result.right_perm.push_back(position_of(right.labels, label));
        }
    }

    std::vector<int32_t> left_ordered = result.batch_labels;
    left_ordered.insert(left_ordered.end(), left_free.begin(), left_free.end());
    left_ordered.insert(left_ordered.end(), result.sum_labels.begin(), result.sum_labels.end());
    result.left_perm.clear();
    for (int32_t label : left_ordered) {
        result.left_perm.push_back(position_of(left.labels, label));
        result.left_packed_shape.push_back(sizes[static_cast<std::size_t>(label)]);
    }

    std::vector<int32_t> right_ordered = result.batch_labels;
    right_ordered.insert(right_ordered.end(), right_free.begin(), right_free.end());
    right_ordered.insert(right_ordered.end(), result.sum_labels.begin(), result.sum_labels.end());
    result.right_perm.clear();
    for (int32_t label : right_ordered) {
        result.right_perm.push_back(position_of(right.labels, label));
        result.right_packed_shape.push_back(sizes[static_cast<std::size_t>(label)]);
    }

    std::vector<int32_t> canonical_labels = result.batch_labels;
    canonical_labels.insert(canonical_labels.end(), left_free.begin(), left_free.end());
    canonical_labels.insert(canonical_labels.end(), right_free.begin(), right_free.end());
    for (int32_t label : canonical_labels) {
        result.output_packed_shape.push_back(sizes[static_cast<std::size_t>(label)]);
    }
    for (int32_t label : output.labels) {
        result.output_perm.push_back(position_of(canonical_labels, label));
    }

    result.batches = 1;
    for (int32_t label : result.batch_labels) {
        result.batches *= sizes[static_cast<std::size_t>(label)];
    }
    result.m = 1;
    for (int32_t label : left_free) {
        result.m *= sizes[static_cast<std::size_t>(label)];
    }
    result.n = 1;
    for (int32_t label : right_free) {
        result.n *= sizes[static_cast<std::size_t>(label)];
    }
    result.k = 1;
    for (int32_t label : result.sum_labels) {
        result.k *= sizes[static_cast<std::size_t>(label)];
    }
    std::vector<int32_t> identity_left;
    for (std::size_t axis = 0; axis < left.labels.size(); ++axis) {
        identity_left.push_back(static_cast<int32_t>(axis));
    }
    result.left_is_packed = result.left_perm != identity_left;
    std::vector<int32_t> identity_right;
    for (std::size_t axis = 0; axis < right.labels.size(); ++axis) {
        identity_right.push_back(static_cast<int32_t>(axis));
    }
    result.right_is_packed = result.right_perm != identity_right;
    std::vector<int32_t> identity_output;
    for (std::size_t axis = 0; axis < output.labels.size(); ++axis) {
        identity_output.push_back(static_cast<int32_t>(axis));
    }
    result.output_is_packed = result.output_perm != identity_output;
    *plan = std::move(result);
    return true;
}

/* 一元步骤布局分析：输出标签必须全部在输入中；`input_perm` 按输入顺序列出
 * 输出仍保留的轴位置；`is_reduction` 由输出阶数是否小于输入决定；无消去且
 * perm 非恒等则为 permutation。不执行实际搬运/归约。失败写 `reason` 返回 false。 */
bool analyze_unary(
    const TensorMeta& input,
    const TensorMeta& output,
    const std::vector<int64_t>& sizes,
    UnaryPlan* plan) {
    if (plan == nullptr || !unique_labels(input.labels) || !unique_labels(output.labels)) {
        return false;
    }
    UnaryPlan result;
    result.input_labels = input.labels;
    result.output_labels = output.labels;
    for (int32_t label : input.labels) {
        if (!valid_symbol(label, sizes)) {
            result.reason = "invalid unary input label";
            return false;
        }
        if (contains(output.labels, label)) {
            result.input_perm.push_back(position_of(input.labels, label));
        }
    }
    for (int32_t label : output.labels) {
        if (!contains(input.labels, label) || !valid_symbol(label, sizes)) {
            result.reason = "unary output label is absent from its input";
            return false;
        }
        result.output_shape.push_back(sizes[static_cast<std::size_t>(label)]);
    }
    result.is_reduction = output.labels.size() != input.labels.size();
    std::vector<int32_t> identity;
    for (std::size_t axis = 0; axis < input.labels.size(); ++axis) {
        identity.push_back(static_cast<int32_t>(axis));
    }
    result.is_permutation = !result.is_reduction && result.input_perm != identity;
    *plan = std::move(result);
    return true;
}

}  // namespace pyqcd_einsum
