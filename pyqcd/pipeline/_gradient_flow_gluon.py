"""参考 donghx schema-v2 单组态梯度流胶子 OPE 驱动。

中文说明（模块级）
------------------
1. 模块定位
   本模块提供单组态、一次性的梯度流胶子 OPE 驱动：读取一个 ILDG 规范组态，
   调用 :mod:`pyqcd.operator._gradient_flow_gluon_ope` 计算 flowed gauge 上的
   胶子 OPE 矩阵元，并按 donghx schema-v2 约定保存配对的 ``.npy`` + ``.json``。
   它是 ``pyqcd.pipeline`` 的公开导出之一，同时被顶层 ``run_gradient_flow_gluon_ope``
   用户脚本/测试作为最简物理入口使用；更完整的 9 步管线调度在 ``_runner``/
   ``_steps``，TMD 诊断链在 ``_tmd9``。

2. 背景与算法/约定
   - 输入：ILDG ``.lime`` 文件或 ``.lime.contents`` 目录（由 ``read_gauge_lime``
     解析）；当前 reader 与参考生产程序一致，面向各向同性空间格点：
     ``nx`` 是空间边长，``nt`` 是时间边长。
   - 梯度流：Wilson flow 由 ``gradient_flow_gluon_ope`` 内部执行（RK3 积分，
     tau 为格点单位），``epsilon`` 为积分步长（默认 0.01）。
   - 算符：Clover 场强 F 与对偶场强 F̃ 的 staples 组合；z 方向由 ``z_dir``
     指定（0=x,1=y,2=z，默认 2 即 z 方向），``z_count`` 控制 z 采样点数量。
   - 输出：schema-v2 配对产物 ``<output_base>...npy``（数值数组）与
     ``...json``（metadata：schema、格点、tau/eps、conf 等），返回路径
     ``(npy_path, json_path)``；日志通过 ``logger(print-compatible)`` 输出，
     包括加载与输出摘要（schema/shape/路径）。

3. 主要公开 API 一览
   - ``run_gradient_flow_gluon_ope(input_path, output_base, *, nt, nx, tau,
     conf_id=None, epsilon=0.01, z_count=None, z_dir=2, logger=print)``：
     读取组态 → 计算梯度流胶子 OPE → 保存配对产物，返回 ``(data, metadata)``。

4. 数据流 / 上下游
   上游：``read_gauge_lime``（ILDG reader）与
   ``pyqcd.operator._gradient_flow_gluon_ope.gradient_flow_gluon_ope``；
   下游：``save_gradient_flow_gluon_ope`` 写文件；调用方为测试契约
   ``pyqcd/testing/_gradient_flow_gluon_ope_contract.py`` 或手工驱动脚本。

5. 最小使用示例
   ::

       from pyqcd.pipeline import run_gradient_flow_gluon_ope
       data, meta = run_gradient_flow_gluon_ope(
           '/path/to/cfg.lime', '/tmp/out/conf6250',
           nt=72, nx=24, tau=1.0, conf_id=6250)

6. 注意事项与边界
   - 本模块要求 ``conf_id`` 为 None 时回退字符串 ``"unknown"``；建议显式传入。
   - ``nx``/``nt`` 会强制转 ``int`` 并传给 reader 与算符函数；不匹配实际文件
     会导致 reader 尺寸错误或形状异常。
   - ``logger`` 需可调用，消息格式含 ``LOAD`` / ``OUTPUT`` 前缀；不要在此
     逐点做额外物理假设或改变 schema 标签，历史产物依赖 schema-v2 命名。
   - 该入口默认依赖 GPU 可用后端（由 ``gradient_flow_gluon_ope`` 内部决定），
     无 GPU 时可能抛后端/设备异常；本函数自身不做 try/except 降级。
"""
from __future__ import annotations

import os

from ..operator import read_gauge_lime
from ..operator._gradient_flow_gluon_ope import (
    gradient_flow_gluon_ope,
    save_gradient_flow_gluon_ope,
)


def run_gradient_flow_gluon_ope(
        input_path, output_base, *, nt, nx, tau, conf_id=None,
        epsilon=0.01, z_count=None, z_dir=2, logger=print):
    """读取一个 ILDG 组态并生成配对 schema-v2 ``.npy/.json``。

    当前 ILDG reader 与参考生产程序一样面向各向同性空间格点；
    ``nx`` 是空间边长，``nt`` 是时间边长。输入文件也可以是
    ``.lime.contents`` 目录。

    目的
    ----
    提供最简单组态梯度流胶子 OPE 入口：ILDG 读取 → Wilson flow/Clover
    与对偶场强组合算符计算 → schema-v2 配对保存（.npy 数据 + .json
    metadata），供快速测试、契约验证或小规模复现。

    参数
    ----
    input_path : str or os.PathLike
        ILDG 规范组态路径（``.lime`` 文件或 ``.lime.contents`` 目录）。
    output_base : str or os.PathLike
        输出基路径；实际由 ``save_gradient_flow_gluon_ope`` 追加扩展名。
    nt : int
        时间格点长度（如 72）。
    nx : int
        各向同性空间边长（如 24），要求格点为 ``nx^3 × nt``。
    tau : float
        梯度流时间（格点单位；物理约定为 ``tau = 3a²`` 对应格点 t=3）。
    conf_id : int or str, optional
        组态标识，写入 metadata、日志与输出文件名；``None`` 时回退
        ``"unknown"``。
    epsilon : float, optional
        Wilson flow RK3 步长，默认 0.01；越小越精确但更耗时。
    z_count : int or None, optional
        z 方向采样数量；``None`` 用算符函数默认行为。
    z_dir : int, optional
        算符 z 方向索引（0=x, 1=y, 2=z），默认 2。
    logger : callable, optional
        日志输出回调，默认 ``print``。

    返回
    ----
    tuple
        ``(data, metadata)``：``data`` 为 OPE 数值数组（形状由算符实现与
        ``z_count``/格点尺寸决定），``metadata`` 为含 ``schema`` 等键的字典。

    异常
    ----
    - ``os.fspath``/reader 抛出的 ``FileNotFoundError``/``OSError` 等：输入
      路径不可用或格点尺寸与文件不符；
    - ``gradient_flow_gluon_ope`` 的后端/数值异常：如显存不足、无 GPU 后端；
    - 保存路径不可写时由 ``save_gradient_flow_gluon_ope`` 抛出。

    关键步骤
    --------
    1. ``conf_id`` 缺省归一化为 ``"unknown"``；
    2. 打印 ``LOAD conf=... input=... lattice=nx^3xnt`` 摘要；
    3. 调用 ``read_gauge_lime(path, nt, nx)`` 读规范场；
    4. 调用 ``gradient_flow_gluon_ope`` 做梯度流并计算 OPE，得到
       ``(data, metadata)``；
    5. 调用 ``save_gradient_flow_gluon_ope`` 写 schema-v2 配对产物；
    6. 打印 ``OUTPUT conf=... schema=... shape=... npy=... json=...`` 并返回
       ``(data, metadata)``。

    Notes
    -----
    - 所有调用参数在边界显式 ``os.fspath``/``int`` 化，保持与 numpy/路径类型
      兼容；不修改输入文件。
    - schema-v2 的字段与命名由下游保存函数决定；不要在调用方擅自重排数组轴。
    - 该入口是同步单组态串行驱动，无断点续跑/缓存逻辑，重复调用会覆盖输出。
    """
    # 组态标识缺省回退为字符串，仅用于日志与 metadata
    if conf_id is None:
        conf_id = "unknown"
    # 记录读取摘要（输入路径、格点尺寸）
    logger(
        f"LOAD conf={conf_id} input={os.fspath(input_path)} "
        f"lattice={int(nx)}^3x{int(nt)}"
    )
    # 读取 ILDG 规范组态（.lime 或 .lime.contents 目录）为 (nt,nx³,4,3,3) 数组
    gauge = read_gauge_lime(os.fspath(input_path), int(nt), int(nx))
    # Wilson flow + Clover/对偶场强胶子 OPE 计算
    data, metadata = gradient_flow_gluon_ope(
        gauge, tau=tau, epsilon=epsilon, z_count=z_count,
        z_dir=z_dir, conf_id=conf_id,
    )
    # 写 schema-v2 配对产物 (.npy + .json)，返回两条路径
    paths = save_gradient_flow_gluon_ope(output_base, data, metadata)
    # 输出 schema/shape/文件路径摘要
    logger(
        f"OUTPUT conf={conf_id} schema={metadata['schema']} "
        f"shape={data.shape} npy={paths[0]} json={paths[1]}"
    )
    return data, metadata


__all__ = ["run_gradient_flow_gluon_ope"]
