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
 * 这条重载让 ``run_typed<T>`` 的四种 T 都能编译，而运行期只有合法组合会真的走。 */
template <typename TCompute, typename TSrc>
typename std::enable_if<!std::is_constructible<TCompute, TSrc>::value, std::size_t>::type
convert_gather(const TSrc*, const std::ptrdiff_t*, TCompute*, const std::ptrdiff_t*,
               const std::int64_t*, int, std::size_t) {
    (void)sizeof(TSrc);
    return 0;
}

/*: 源元素种类：与 ``QCD_DTYPE_*`` 对齐的子集（``mixed`` 只会用到这两个）。
 *  执行期拿到的是 ``void*`` + 计划头里的 dtype id，因此需要一个运行期分派入口。 */
enum class ConvertSource { kNone = -1, kFloat64 = 0, kComplex128 = 1 };

/* 运行期分派：按 ``source`` 把 ``void*`` 还原成具体元素类型后转成 ``TCompute``。
 * 返回 0 表示不支持的组合（调用方按失败关闭处理，绝不静默产出错数据）。 */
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
