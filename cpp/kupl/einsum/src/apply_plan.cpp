/*
 * ============================================================================
 * apply_plan.cpp — `applyPlanQcd` 的 C ABI 适配、全量参数校验与状态码映射
 * ============================================================================
 *
 * 一、文件职责
 *   把冻结 ABI 的 `set_ptrs`（int64[16] 地址表）与 `params`（int32[32] 配置）
 *   解包成 C++ `PlanSpec`，调用共享规划核心 `plan_core.cpp::plan_contract`，
 *   再把路径/代价写回调用方缓冲区。本文件不实现任何路径搜索算法。
 *
 * 二、在原生栈中的位置与 Python 对应
 *   - KUPL 库：本文件产出 `applyPlanQcd`，同时给出 `applyInitQcd` /
 *     `applyEndQcd` 的**弱**空定义，使“只编译规划内核”的构建仍导出冻结 ABI；
 *     强定义可由数值域 TU 覆盖。
 *   - CUDA 库：`cpp/cuda/einsum/src/apply_plan.cu` 是同一逻辑的薄适配，
 *     也直接编译共享 `plan_core.cpp`，并给出强定义生命周期钩子。
 *   - Python：`pyqcd/einsum/_native.py::plan` -> `kupl/einsum.py`（ctypes
 *     `load_plan`）或 `cuda/einsum.pyx::applyPlanQcd`；槽位约定与
 *     `pyqcd/einsum/kupl/einsum.py` 的 `_SET_*` / `_PARAM_*` 常量对应。
 *
 * 三、输入校验与数据布局（fail-closed）
 *   所有指针以 int64 地址传入，0 地址视为 nullptr。入口按以下顺序校验，
 *   任何一条失败立即返回 `QCD_STATUS_INVALID(1)` 且**不写任何输出**：
 *     1. set_ptrs/params 指针非空；`params` 的 num_ops/max_ndim/planner_id
 *        范围合法（num_ops<=65536）；set_ptrs 的 num_symbols<=2^18、
 *        output_ndim<=num_symbols、path_capacity>=0；声明 scratch_size>0 时
 *        scratch 指针必须非零；
 *     2. sizes 指针（num_symbols>0 时）非空且每项 >=0；
 *     3. num_ops>0 时输入偏移表非空、offsets[0]>=0、单调不减，总扁平长度
 *        <=2^26；每个扁平符号在 [0,num_symbols)；
 *     4. output_ndim>0 时输出标签指针非空且每个标签在 [0,num_symbols)；
 *     5. out_cost 指针非空；num_ops>=2 时要求 path_capacity >= 2*(num_ops-1)
 *        且 out_path 非空；
 *     6. 把每个操作的符号切片包装成 `TensorView`，构造 `PlanSpec`（下标为
 *        稠密非负整数，不做名字哈希）；内存上限 `mem_hi` 为负表示无限制，
 *        否则 `memory_limit = (int64(mem_hi)<<32) | uint32(mem_lo)`。
 *   成功时按顺序写：`out_path[0 .. 2*(num_ops-1))`（路径对，仅 num_ops>=2）、
 *   `out_cost[0]=opt_cost`、`out_cost[1]=largest_intermediate`。
 *
 * 四、错误码与异常边界
 *   - `plan_contract` 返回的状态原样透传（0/1）；返回值路径长度与预期不符时
 *     返回内部错误 3；
 *   - `PlanBudgetExceeded`（键表超 2^24 words）和 `std::bad_alloc` 映射为
 *     `QCD_STATUS_MEMORY(2)`；其它异常兜底为 `QCD_STATUS_INTERNAL(3)`。
 *
 * 五、注意事项
 *   - 单操作数（num_ops==1）时规划核心不写路径对（required_path=0），但
 *     `out_cost` 仍写 `{opt_cost, largest_intermediate}`；调用方（`_native.py`
 *     / `kupl/einsum.py`）据此补出 `((0,),)` 一元步骤。
 *   - 零操作数（num_ops==0）路径为空、代价 `{0,1}`，入口直接成功。
 *   - `memory_limit` 非空时 greedy 应转 branch，当前未实现，规划核心返回 1。
 */

/* C ABI marshalling for the planning kernel.
 *
 * Everything that crosses this file is a raw address, so every length the
 * planner cannot derive from the data is validated before a single byte is
 * written: the kernel either fills ``set_ptrs`` exactly as documented in
 * einsum_define.h or reports a status and leaves the output untouched.
 */

#include "einsum_define.h"
#include "einsum_plan.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <vector>

namespace {

/* 与 `plan_core.cpp` / `einsum_define.h` 对齐的硬上限：操作数 <=65536、
 * 符号 <=2^18、所有输入扁平下标总数 <=2^26；防止恶意 ABI 参数导致超大分配。 */
constexpr int32_t kMaxTensors = 1 << 16;
constexpr int32_t kMaxSymbols = 1 << 18;
constexpr int64_t kMaxFlatIndices = int64_t(1) << 26;

/* 把 ABI 的 int64 地址还原为类型指针；0 地址视为空指针（不触发解引用）。
 * 地址合法性（范围/可读性）由调用方在解引用前逐项校验。 */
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

/* 规划入口的完整解包/校验/调用/回写逻辑（校验顺序见文件头第三节）。
 * 注意：`path_capacity` 只在 required_path>0 时检查（单/零操作数无需路径）；
 * `mem_lo` 仅在 `mem_hi>=0` 时参与拼接；`sizes` 遍历上限为 num_symbols。 */
int plan_entry(long long set_ptrs, long long params) {
    const int64_t* set = as_const_pointer<int64_t>(static_cast<int64_t>(set_ptrs));
    const int32_t* param = as_const_pointer<int32_t>(static_cast<int64_t>(params));
    if (set == nullptr || param == nullptr) {
        return QCD_STATUS_INVALID;
    }

    const int32_t num_ops = param[QCD_PARAM_NUM_OPS];
    const int32_t max_ndim = param[QCD_PARAM_MAX_NDIM];
    const int32_t planner_id = param[QCD_PARAM_PLANNER_ID];
    const int32_t mem_hi = param[QCD_PARAM_MEM_HI];
    const int32_t mem_lo = param[QCD_PARAM_MEM_LO];
    if (num_ops < 0 || num_ops > kMaxTensors || max_ndim < 0 || planner_id < 0 ||
        planner_id > QCD_PLANNER_BRANCH) {
        return QCD_STATUS_INVALID;
    }

    const int64_t num_symbols = set[QCD_SET_NUM_SYMBOLS];
    const int64_t output_ndim = set[QCD_SET_OUTPUT_NDIM];
    const int64_t path_capacity = set[QCD_SET_PATH_CAPACITY];
    if (num_symbols < 0 || num_symbols > kMaxSymbols) {
        return QCD_STATUS_INVALID;
    }
    if (output_ndim < 0 || output_ndim > num_symbols) {
        return QCD_STATUS_INVALID;
    }
    if (path_capacity < 0) {
        return QCD_STATUS_INVALID;
    }
    if (set[QCD_SET_SCRATCH_SIZE] > 0 && set[QCD_SET_SCRATCH] == 0) {
        return QCD_STATUS_INVALID;
    }

    const int64_t* sizes = as_const_pointer<int64_t>(set[QCD_SET_SIZES]);
    if (num_symbols > 0) {
        if (sizes == nullptr) {
            return QCD_STATUS_INVALID;
        }
        for (int64_t symbol = 0; symbol < num_symbols; ++symbol) {
            if (sizes[symbol] < 0) {
                return QCD_STATUS_INVALID;
            }
        }
    }

    const int64_t* offsets = nullptr;
    const int32_t* flat = nullptr;
    int64_t flat_count = 0;
    if (num_ops > 0) {
        offsets = as_const_pointer<int64_t>(set[QCD_SET_INPUT_OFFSETS]);
        if (offsets == nullptr || offsets[0] < 0) {
            return QCD_STATUS_INVALID;
        }
        for (int32_t index = 0; index < num_ops; ++index) {
            if (offsets[index + 1] < offsets[index]) {
                return QCD_STATUS_INVALID;
            }
        }
        flat_count = offsets[num_ops];
        if (flat_count > kMaxFlatIndices) {
            return QCD_STATUS_INVALID;
        }
        if (flat_count > 0) {
            flat = as_const_pointer<int32_t>(set[QCD_SET_INPUTS_FLAT]);
            if (flat == nullptr) {
                return QCD_STATUS_INVALID;
            }
            for (int64_t index = 0; index < flat_count; ++index) {
                if (flat[index] < 0 || flat[index] >= num_symbols) {
                    return QCD_STATUS_INVALID;
                }
            }
        }
    }

    const int32_t* output = nullptr;
    if (output_ndim > 0) {
        output = as_const_pointer<int32_t>(set[QCD_SET_OUTPUT]);
        if (output == nullptr) {
            return QCD_STATUS_INVALID;
        }
        for (int64_t index = 0; index < output_ndim; ++index) {
            if (output[index] < 0 || output[index] >= num_symbols) {
                return QCD_STATUS_INVALID;
            }
        }
    }

    int64_t* out_cost = as_pointer<int64_t>(set[QCD_SET_OUT_COST]);
    if (out_cost == nullptr) {
        return QCD_STATUS_INVALID;
    }
    const int64_t required_path = num_ops >= 2 ? 2 * (static_cast<int64_t>(num_ops) - 1) : 0;
    int32_t* out_path = nullptr;
    if (required_path > 0) {
        if (path_capacity < required_path) {
            return QCD_STATUS_INVALID;
        }
        out_path = as_pointer<int32_t>(set[QCD_SET_OUT_PATH]);
        if (out_path == nullptr) {
            return QCD_STATUS_INVALID;
        }
    }

    std::vector<pyqcd_einsum::TensorView> tensors(static_cast<std::size_t>(num_ops > 0 ? num_ops : 0));
    for (int32_t index = 0; index < num_ops; ++index) {
        tensors[static_cast<std::size_t>(index)] = pyqcd_einsum::TensorView{
            flat == nullptr ? nullptr : flat + offsets[index],
            static_cast<int32_t>(offsets[index + 1] - offsets[index])};
    }

    pyqcd_einsum::PlanSpec spec{};
    spec.tensors = tensors.empty() ? nullptr : tensors.data();
    spec.num_tensors = num_ops;
    spec.output = output;
    spec.output_count = static_cast<int32_t>(output_ndim);
    spec.sizes = sizes;
    spec.num_symbols = static_cast<int32_t>(num_symbols);
    spec.planner_id = planner_id;
    spec.memory_limited = mem_hi >= 0;
    spec.memory_limit =
        mem_hi < 0 ? -1
                  : ((static_cast<int64_t>(mem_hi) << 32) |
                     static_cast<int64_t>(static_cast<uint32_t>(mem_lo)));

    pyqcd_einsum::PlanOutcome outcome;
    const int status = pyqcd_einsum::plan_contract(spec, &outcome);
    if (status != QCD_STATUS_OK) {
        return status;
    }
    if (static_cast<int64_t>(outcome.path.size()) != required_path) {
        return QCD_STATUS_INTERNAL;
    }
    if (required_path > 0) {
        std::memcpy(out_path, outcome.path.data(), static_cast<std::size_t>(required_path) * sizeof(int32_t));
    }
    out_cost[0] = outcome.opt_cost;
    out_cost[1] = outcome.largest_intermediate;
    return QCD_STATUS_OK;
}

}  // namespace

/* C ABI 导出：只做异常边界捕获并映射状态码；不跨 C 边界抛异常。
 * 注意返回值路径长度检查失败属于内部错误（3），参数/校验错误为 1。 */
extern "C" QCD_EINSUM_API int applyPlanQcd(long long set_ptrs, long long params) {
    try {
        return plan_entry(set_ptrs, params);
    } catch (const pyqcd_einsum::PlanBudgetExceeded&) {
        return QCD_STATUS_MEMORY;
    } catch (const std::bad_alloc&) {
        return QCD_STATUS_MEMORY;
    } catch (...) {
        return QCD_STATUS_INTERNAL;
    }
}

/* The planning kernel keeps no session state. These stubs only exist so a
 * planning-only build still exports the frozen ABI; the numeric domain owner
 * replaces them with strong definitions and the linker prefers those.
 * 中文：规划内核没有会话状态；这两个弱空定义只为“只编规划 TU”的构建补齐
 * 冻结导出面。当前 KUPL 库中即由这里提供；CUDA 的 apply_plan.cu 另有强定义。 */
extern "C" QCD_EINSUM_API __attribute__((weak)) void applyInitQcd(long long set_ptrs, long long params) {
    (void)set_ptrs;
    (void)params;
}

extern "C" QCD_EINSUM_API __attribute__((weak)) void applyEndQcd(long long set_ptrs, long long params) {
    (void)set_ptrs;
    (void)params;
}
