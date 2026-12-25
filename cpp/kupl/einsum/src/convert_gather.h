/* convert_gather.h — 异宽 gather：按计划步长读 TSrc、写 TCompute（`mixed` 内核用）。
 *
 * 为什么单独成文件
 * ----------------
 * `dedicated_apply.cpp` 现有的 `choose_copy_plan` + 里程计拷贝是**等宽**的：一个步
 * 只记一份 `element_size(dtype)`，执行期按同一宽度 memcpy 式搬运（见该文件
 * `:904-921` / `:1620`）。`mixed` 要的是"读 complex128、写 complex64"，需要一个
 * 读窄写宽的异宽变体；把它做成独立头文件可以先单独编译验证，不必先改生产路径。
 *
 * 契约
 * ----
 * - 输入 `source_steps[]` / `packed_steps[]` 与现有拷贝计划同义：`source_steps[i]`
 *   是第 i 个逻辑轴在**源**缓冲里的**元素**步长（已除以 `sizeof(TSrc)`），
 *   `packed_steps[i]` 是目标连续缓冲里的元素步长；
 * - 只做"按里程计展开的 gather + static_cast"，不做任何轴重排之外的算术；
 * - `total` 是目标缓冲的元素数；返回值是实际写入的元素数（正常等于 `total`）。
 *
 * 该头文件不参与当前构建（`make.sh` 只 glob `src/*.cpp`），等 §10.2 的三处改动
 * 一起接线。
 */
/*
 * 补充说明（现状 / 栈位置 / 注意事项）：
 *   原注释中“该头文件不参与当前构建”是早期独立验证阶段的记录；现在
 *   `src/dedicated_apply.cpp` 已 `#include "convert_gather.h"`，在 mixed
 *   （`QCD_DTYPE_COMPLEX128_TO_COMPLEX64` / `FLOAT64_TO_FLOAT32`）步表执行时
 *   由 `run_typed<T>` 调用 `convert_gather_void<T>`，用于**外部操作数**的
 *   异宽 pack；普通同宽 pack 仍走 `dedicated_apply.cpp` 自己的 `run_copy_plan`。
 *   本头只依赖标准库，KUPL/CUDA 侧的等价能力在 CUDA 中另行实现为
 *   `pack_fast_kernel<..., Convert=true>`（见 `cpp/cuda/einsum/src/dedicated_apply.cu`）。
 *
 *   数据契约补充：
 *     - `source_steps` / `dest_steps` 的单位是**元素**（非字节），调用方负责
 *       传入对应 T 的步长表；`extents` 为各轴长度，`rank` 必须在 [1,16]；
 *     - 里程计最内轴先递增、进位向上，与 `dedicated_apply.cpp::run_copy_plan`
 *       的坐标约定一致；`total` 为输出元素数，正常返回 `total`；
 *     - 只接受 `std::is_constructible<TCompute, TSrc>` 的转换组合；其它组合
 *       在编译期落到返回 0 的重载，运行期 `convert_gather_void` 返回 0 让调用
 *       方 fail-closed（`run_typed` 对返回值 != total 直接返回 INVALID）；
 *     - 不做重叠缓冲检测；调用方保证源/目的不重叠，且 `total==0` 直接返回 0。
 *     - 这里按逐元素坐标解码（每元素有除法），用于 mixed 转换路径；它不是
 *       性能主路径的通用 gather（后者在 `dedicated_apply.cpp` 做了 run 合并/
 *       分块转置优化）。
 */
#ifndef PYQCD_EINSUM_CONVERT_GATHER_H
#define PYQCD_EINSUM_CONVERT_GATHER_H

#include <complex>
#include <cstddef>
#include <type_traits>
#include <cstdint>

namespace pyqcd_einsum {

/* 异宽 gather：out[里程计] = static_cast<TCompute>(in[里程计])。
 *
 * `odometer` 是一个长度 `rank` 的计数器，第 i 轴取值 [0, extents[i])；
 * 每写一个元素就加一，与现有 `choose_copy_plan` 生成的循环拆分保持同一语义
 * （最内轴先变，进位向上）。调用方负责保证 `in`/`out` 不重叠。
 * 中文实现要点：`coordinate[16]` 为栈上定长计数器（rank>16 或 <=0 直接
 * 返回 0）；`source_offset`/`dest_offset` 用 `ptrdiff_t` 元素步长增量维护，
 * 进位时回退 `step*extent`，避免每元素重新乘加；每次进位自 rank-1 向 0
 * 传播。返回实际写入元素数，调用方须核对是否等于 `total`。
 */
template <typename TCompute, typename TSrc>
typename std::enable_if<std::is_constructible<TCompute, TSrc>::value, std::size_t>::type
convert_gather(const TSrc* in, const std::ptrdiff_t* source_steps,
               TCompute* out, const std::ptrdiff_t* dest_steps,
               const std::int64_t* extents, int rank,
               std::size_t total) {
    if (total == 0 || rank <= 0 || rank > 16) {
        return 0;
    }
    std::int64_t coordinate[16] = {};
    std::ptrdiff_t source_offset = 0;
    std::ptrdiff_t dest_offset = 0;
    for (std::size_t index = 0; index < total; ++index) {
        out[dest_offset] = static_cast<TCompute>(in[source_offset]);
        /* 最内轴先变、进位向上——与 ``run_copy_plan`` 的里程计同一约定。 */
        for (int axis = rank - 1; axis >= 0; --axis) {
            source_offset += source_steps[axis];
            dest_offset += dest_steps[axis];
            ++coordinate[axis];
            if (coordinate[axis] < extents[axis]) {
                break;
            }
            coordinate[axis] = 0;
            source_offset -= source_steps[axis] * static_cast<std::ptrdiff_t>(extents[axis]);
            dest_offset -= dest_steps[axis] * static_cast<std::ptrdiff_t>(extents[axis]);
        }
    }
    return total;
}

/* 不可转换的组合（例如 complex128 → float）：**编译期**就落到这里，返回 0。
 * 这条重载让 ``run_typed<T>`` 的四种 T 都能编译，而运行期只有合法组合会真的走。
 * 中文：SFINAE 反向条件（!is_constructible）静态选择本重载；参数全部不读取，
 * 只 `(void)sizeof(TSrc)` 保留模板依赖，返回 0 表示“未写入任何元素”。 */
template <typename TCompute, typename TSrc>
typename std::enable_if<!std::is_constructible<TCompute, TSrc>::value, std::size_t>::type
convert_gather(const TSrc*, const std::ptrdiff_t*, TCompute*, const std::ptrdiff_t*,
               const std::int64_t*, int, std::size_t) {
    (void)sizeof(TSrc);
    return 0;
}

/*: 源元素种类：与 ``QCD_DTYPE_*`` 对齐的子集（``mixed`` 只会用到这两个）。
 *  执行期拿到的是 ``void*`` + 计划头里的 dtype id，因此需要一个运行期分派入口。
 *  中文：kNone(-1) 表示无转换（同宽路径）；kFloat64(0) 对应源 float64 -> 计算
 *  float32；kComplex128(1) 对应源 complex128 -> 计算 complex64。注意这里的
 *  数值与 `QCD_DTYPE_FLOAT64(2)`/`COMPLEX128(0)` 不是直接同值，而是
 *  `dedicated_apply.cpp` 显式翻译后的内部枚举。 */
enum class ConvertSource { kNone = -1, kFloat64 = 0, kComplex128 = 1 };

/* 运行期分派：按 ``source`` 把 ``void*`` 还原成具体元素类型后转成 ``TCompute``。
 * 返回 0 表示不支持的组合（调用方按失败关闭处理，绝不静默产出错数据）。
 * 中文：`in==nullptr` 直接返回 0；kFloat64 分派到 `convert_gather<T,double>`；
 * kComplex128 分派到 `convert_gather<T,std::complex<double>>`；kNone 或未知
 * 值返回 0。对合法 mixed 组合，TCompute 为 float（实数窄化）或
 * std::complex<float>（实虚部分别窄化并重组）；返回写入的元素数，成功应等于
 * `total`，否则调用方（`run_typed`）判 INVALID。 */
template <typename TCompute>
std::size_t convert_gather_void(const void* in, ConvertSource source,
                                const std::ptrdiff_t* source_steps,
                                TCompute* out, const std::ptrdiff_t* packed_steps,
                                const std::int64_t* extents, int rank,
                                std::size_t total) {
    if (in == nullptr) {
        return 0;
    }
    switch (source) {
        case ConvertSource::kFloat64:
            return convert_gather<TCompute, double>(
                static_cast<const double*>(in), source_steps, out, packed_steps,
                extents, rank, total);
        case ConvertSource::kComplex128:
            return convert_gather<TCompute, std::complex<double>>(
                static_cast<const std::complex<double>*>(in), source_steps, out,
                packed_steps, extents, rank, total);
    }
    return 0;
}

}  // namespace pyqcd_einsum

#endif  /* PYQCD_EINSUM_CONVERT_GATHER_H */
