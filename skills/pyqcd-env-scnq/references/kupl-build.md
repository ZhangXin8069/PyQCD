# KUPL 原生库：OpenBLAS 依赖与构建（SC 集群实测）

`pyqcd.einsum` 的 `dedicated` / `topology` 内核都在 `cpp/kupl/einsum` 里编成一个
共享库 `libpyqcdeinsum_kupl.so`；它**只依赖 `libopenblas.so.0`**（CBLAS 的
`sgemm/dgemm/cgemm/zgemm`），不依赖 CUDA/ROCm。

## 1. 为什么不能直接用 numpy 自带的 OpenBLAS

本机 `numpy 2.2.6` 链接的是 **scipy-openblas64**：

```text
scipy-openblas64/lib/libscipy_openblas64_-*.so    # USE64BITINT
```

`USE64BITINT` 把 CBLAS 的 `int` 参数改成 64 位整数。KUPL 的声明是标准 LP64
（`int` = 32 位），直接链上去**不会报错，但运行期参数错位**。因此只能用
conda-forge 的 `libopenblas`（LP64）。

## 2. 装 LP64 OpenBLAS（本机踩到的两个坑）

```bash
source $HOME/miniforge3/etc/profile.d/conda.sh && conda activate base
mamba install -y --no-deps -c conda-forge openblas libopenblas
```

* `openblas` 只落了**静态** `libopenblas.a`，`libopenblas.so` 是指向
  `libopenblasp-r0.3.34.so` 的**悬空**软链；
* `libopenblas` 的链接阶段报
  `filesystem error: cannot copy symlink: Invalid argument`，事务被回滚。

实测可行的修法是从包缓存里取真文件：

```bash
P=$HOME/miniforge3/pkgs/https/conda.anaconda.org/conda-forge/linux-64/libopenblas-0.3.34-pthreads_hf13c14d_2/lib
cp -f $P/libopenblasp-r0.3.34.so $HOME/miniforge3/lib/
ln -sf libopenblasp-r0.3.34.so $HOME/miniforge3/lib/libopenblas.so.0
ln -sf libopenblasp-r0.3.34.so $HOME/miniforge3/lib/libopenblas.so
ldd cpp/kupl/einsum/build/libpyqcdeinsum_kupl.so | grep openblas
# 期望: libopenblas.so.0 => /public/home/<user>/miniforge3/lib/libopenblas.so.0
```

`$HOME/miniforge3/lib` 已在动态库搜索路径里（同一目录的 `libstdc++` 能被 `ldd`
解析即为证），所以复制进去即可。

## 3. 构建

```bash
cd $HOME/PyQCD
PYQCD_OPENBLAS_LIBRARY=$HOME/miniforge3/lib/libopenblas.so.0 \
  bash cpp/kupl/einsum/make.sh
```

* 缺省是**可移植 ISA**（不加 `-march=native`）；要主机特化再设
  `PYQCD_EINSUM_NATIVE_ARCH=1`。
* 首次构建会解压 `src/topology_kernels.inc.gz`（约 1.8 MB），并把步表编进
  `topology_apply` 的编译单元；实测 **61 s**。
* 产物 `cpp/kupl/einsum/build/libpyqcdeinsum_kupl.so`（4.2 MB），
  `cpp/kupl/einsum/libpyqcdeinsum_kupl.so` 是指向它的软链；Python 侧
  `pyqcd/einsum/kupl/einsum.py` 的搜索顺序是"环境变量 → 包内 → 仓库内"。
* 警告 `-Wmaybe-uninitialized`（`devtoolset-7` 的 `basic_string` 内联）是已知噪音，
  不影响产物。

## 4. 验收

```bash
python -c "import pyqcd.einsum as pe; print(pe.build_info()['native_available'], pe.build_info()['backend'])"
# True kupl

python -c "
import numpy as np, pyqcd.einsum as pe
a=np.random.default_rng(0).standard_normal((64,64))
pe.contract('ij,jk->ik', a, a, kernel_force='dedicated')
print(pe.last_kernel())"
# ran 应为 kupl_dedicated（不是 None）
```

`ldd` 里若出现 `not found`，先修 §2；**不要**在没有 `libopenblas` 的情况下反复重建
——构建能成功而加载失败，症状只是 `native_available=False`。
