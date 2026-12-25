/*
 * ============================================================================
 * apply_plan.cu — CUDA 库的 `applyPlanQcd` 薄适配与生命周期钩子
 * ============================================================================
 *
 * 一、文件职责
 *   把冻结 C ABI 的 `set_ptrs`（int64[16] 地址表）/`params`（int32[32]）解包为
 *   `pyqcd_einsum::PlanSpec`，调用**共享**规划核心 `plan_contract`，再把线性
 *   路径与代价写回调用方缓冲区；并定义 `applyInitQcd` / `applyEndQcd` 的强
 *   空实现以补齐导出面。本文件不包含任何规划算法或 CUDA 设备代码，规划路径
 *   不需要 GPU。
 *
 * 二、在原生栈中的位置与 Python 对应
 *   - `make-nv.sh` 同时编译 `cpp/kupl/einsum/src/plan_core.cpp`，并把
 *     `-I cpp/kupl/einsum/include` 放在本目录 include 之前，因此
 *     `einsum_plan.h` 与 `einsum_define.h` 都取 KUPL 侧定义（本目录的
 *     `include/einsum_define.h` 只是逐字节镜像，供构建前 cmp 检查）。
 *   - 与本文件同名的 KUPL 适配是 `cpp/kupl/einsum/src/apply_plan.cpp`；两者
 *     校验语义逐项对齐，仅实现细节差异：本文件把 `address <= 0` 均视为空，
 *     生命周期钩子为强定义（非 weak）。
 *   - Python：`pyqcd/einsum/cuda/einsum.pyx::applyPlanQcd`（Cython 包装，
 *     经 `apply_plan` 导出）与 `pyqcd/einsum/_native.py::_cuda_entry/plan`；
 *     `pyqcd/einsum/_native_plan.py` 负责输入输出符号与 version-2 计划格式。
 *
 * 三、输入校验 / 数据布局 / 错误码
 *   与 KUPL 完全相同的 fail-closed 顺序（详见 KUPL apply_plan.cpp 文件头）：
 *   `set_ptrs`/`params` 非空；num_ops<=65536、max_ndim/planner_id 范围；
 *   num_symbols<=2^18、output_ndim<=num_symbols、path_capacity>=0、scratch 配对；
 *   sizes 非负；偏移表单调、扁平下标总数<=2^26、每个符号在范围内；输出标签
 *   合法；out_cost 非空；num_ops>=2 时路径容量 >=2*(num_ops-1) 且 out_path 非空。
 *   成功时写 `out_path`（仅多操作数）、`out_cost[0]=opt_cost`、
 *   `out_cost[1]=largest_intermediate`；任何失败不触碰输出。
 *   内存上限 `mem_hi<0` 表示无限制，否则 `(int64(mem_hi)<<32)|uint32(mem_lo)`。
 *   状态码：0 成功、1 参数非法、2 内存不足/键表超预算、3 内部错误。
 *
 * 四、注意事项
 *   - 单操作数时规划核心不写路径对（required_path=0），但 `out_cost` 仍写；
 *     上层按约定补 `((0,),)` 一元步骤。零操作数路径为空、代价 `{0,1}`。
 *   - `planner_id != GREEDY(0)` 或设置 `memory_limit` 由 `plan_contract` 返回 1。
 *   - 所有异常在 `applyPlanQcd` 捕获，不跨 C ABI；规划不使用设备资源，可在
 *     无 GPU 的构建机上调用。
 */

#include "einsum_define.h"
#include "einsum_plan.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <vector>

namespace {

/* 与 KUPL 适配层相同的硬上限：操作数 <=65536、符号 <=2^18、扁平下标 <=2^26。 */
constexpr int32_t kMaxTensors = 1 << 16;
constexpr int32_t kMaxSymbols = 1 << 18;
constexpr int64_t kMaxFlatIndices = int64_t(1) << 26;

/* 地址还原：<=0 一律视为 nullptr（比 KUPL 的 ==0 更保守），之后按
 * `std::uintptr_t` 转换；指针有效性仍由后续校验与调用方保证。 */
template <typename Type>
const Type* as_const_pointer(long long address) {
    if (address <= 0) {
        return nullptr;
    }
    return reinterpret_cast<const Type*>(static_cast<std::uintptr_t>(address));
}

template <typename Type>
Type* as_pointer(long long address) {
    if (address <= 0) {
        return nullptr;
    }
    return reinterpret_cast<Type*>(static_cast<std::uintptr_t>(address));
}

/* 解包/校验/调用/回写主体（校验顺序与 KUPL apply_plan.cpp::plan_entry 对齐）。
 * 校验失败返回 1 且不写 out_path/out_cost；plan_contract 的状态原样透传；
 * 实际路径长度与 required_path 不一致时返回内部错误 3。 */
int plan_entry(long long set_ptrs, long long params) {
    const int64_t* set = as_const_pointer<int64_t>(set_ptrs);
    const int32_t* param = as_const_pointer<int32_t>(params);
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

    std::vector<pyqcd_einsum::TensorView> tensors(
        static_cast<std::size_t>(num_ops > 0 ? num_ops : 0));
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
        std::memcpy(out_path, outcome.path.data(),
                    static_cast<std::size_t>(required_path) * sizeof(int32_t));
    }
    out_cost[0] = outcome.opt_cost;
    out_cost[1] = outcome.largest_intermediate;
    return QCD_STATUS_OK;
}

}  // namespace

/* 导出规划入口：PlanBudgetExceeded / bad_alloc 映射为 2，其它异常映射为 3。
 * 注意即使没有编译/初始化 CUDA 设备，本函数也可正常执行。 */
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

/* 兼容生命周期钩子：CUDA 侧给出强定义空实现（与 KUPL 弱定义不同），确保
 * `libpyqcdeinsum_cuda.so` 导出冻结 ABI 的全部 7 个入口；当前实现无会话状态，
 * 不碰设备、不建流、不做分配。 */
extern "C" QCD_EINSUM_API void applyInitQcd(long long set_ptrs, long long params) {
    (void)set_ptrs;
    (void)params;
}

extern "C" QCD_EINSUM_API void applyEndQcd(long long set_ptrs, long long params) {
    (void)set_ptrs;
    (void)params;
}
