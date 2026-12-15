"""契约：``mixed`` 内核（分段混合精度 + 大中间体的低精度段分块）。

钉住四件事（全部是不跑大张量也能验的结构/数值契约）：

1. 题面示例的分拆：``agbh,…,lrt->as`` 在 ``S={agbh}`` 上给出
   ``["cmdn,…,lrt->bghs", "agbh,bghs->as"]``（题面写作 ``gbhs``，同一标签集合）；
   两段相接收敛回原式（rel ≤ 1e-12）。
2. 数值：``mixed`` 在 complex128 / float64 上相对双精度参考的 rel ≤ 1e-4
   （单精度中间量的物理下限在 5e-7 量级）；单精度输入**不降精度**、输出仍是单精度。
3. 分块：``block_plan`` 对"小中间体"返回 ``None``、对"大中间体"给出带
   ``labels/chunks`` 的计划（``chunks ≤ BLOCK_MAX_CHUNKS``、缩小 ≥ 2×），环境变量
   ``PYQCD_EINSUM_MIXED_BLOCK=off`` 一律不块；分块低精度收缩与不分块结果 rel ≤ 1e-5
   （固定标签不在输出里时各块必须累加，spin2_c2 回归）。
4. 记账与接线：``last_mixed()`` 给出 ``mode`` / ``low_dtype`` / ``block``；
   ``last_kernel()['ran'] == "mixed"``。
5. GPU declined 批处理色基融合核：``zyxcd,nzyxd->nzyxc`` 的形态识别与 CUDA
   ``qcd_cuda_batched_basis_c128`` 数值/接线（无卡跳过）。
6. 默认路由（tune=false）：未指定 ``kernel_force`` 默认 ``mixed + optimize=dp``；
   每进程首次调用精度损失警告一次并介绍 ``low/mixed/high/original`` 优劣；
   显式 ``kernel_force="generic"`` 不警告。

可直接运行::

    python -B -m pyqcd.testing._einsum_mixed_contract
"""
from __future__ import annotations

import contextlib
import os
import unittest
import warnings
from unittest.mock import patch

import numpy as np

from ..einsum import _api, _mixed

#: 题面示例方程及其生产形状（user13）。测试里统一缩放到小尺寸以免吃内存。
TASK_EQUATION = "agbh,cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->as"
TASK_SHAPES = [(50, 4, 40, 40), (4, 4, 5, 40), (4, 4, 50, 5), (4, 50, 5, 50),
               (4, 4, 5, 40), (4, 4), (4, 4), (4, 4), (4, 4), (40, 5, 50),
               (40, 5), (40, 5), (40, 5, 50)]

#: 6 传播子蒸馏结构（中间体主导）：用于"真的会分块"的形状。
DISTILL_EQUATION = ("stab,stcd,stef,stgh,stij,stkl,st,st,st,st,"
                    "maci,mbdj,megk,mfhl,mij,mkl->st")
REST_EQUATION = ("stab,stcd,stef,stgh,stij,stkl,st,st,st,st,"
                 "maci,mbdj,megk,mfhl,mkl->ijmst")

#: 输入主导的 `production` 实例（1 个 4.1 GB 张量主导）：流量感知代价模型必须
#: 选出"避开大张量转置拷贝"的 prefix 切分，且低精度引擎自动选 generic。
PRODUCTION_EQUATION = "ambn,cgdh,ekfl,oipj,ce,mo,gi,bdf,np,hjl->ak"
PRODUCTION_SHAPES = [(400, 4, 1, 1), (4, 4, 9, 1), (4, 400, 400, 400),
                     (4, 4, 9, 9), (4, 4), (4, 4), (4, 4), (1, 9, 400),
                     (1, 9), (1, 9, 400)]

#: 题面示例缩尺：40→8、50→10、5→2、4→2（保持标签尺寸一致）。
_TASK_SCALE = {4: 2, 5: 2, 40: 8, 50: 10}


def _scaled(shape):
    return tuple(_TASK_SCALE.get(int(d), int(d)) for d in shape)


def _distill_shapes(nev: int):
    return [(4, 4, nev, nev)] * 6 + [(4, 4)] * 4 + [(3, nev, nev, nev)] * 4 \
        + [(3, nev, nev)] * 2


def _rest_shapes(nev: int):
    return [(4, 4, nev, nev)] * 6 + [(4, 4)] * 4 + [(3, nev, nev, nev)] * 4 \
        + [(3, nev, nev)]


def _rel(left, right) -> float:
    left = np.asarray(left)
    right = np.asarray(right)
    return float(np.linalg.norm(left - right) / np.linalg.norm(right))


@contextlib.contextmanager
def _block_env(value: str):
    saved = os.environ.get(_mixed.BLOCK_ENV)
    os.environ[_mixed.BLOCK_ENV] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(_mixed.BLOCK_ENV, None)
        else:
            os.environ[_mixed.BLOCK_ENV] = saved


@contextlib.contextmanager
def _precision_env(value: str | None):
    saved = os.environ.get(_mixed.PRECISION_ENV)
    if value is None:
        os.environ.pop(_mixed.PRECISION_ENV, None)
    else:
        os.environ[_mixed.PRECISION_ENV] = value
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop(_mixed.PRECISION_ENV, None)
        else:
            os.environ[_mixed.PRECISION_ENV] = saved


# ── 1. 分拆结构 ────────────────────────────────────────────────────────────
def test_split_equation_matches_the_task_example():
    split = _mixed.split_equation(TASK_EQUATION, TASK_SHAPES, [0])
    assert split["mid"] == "bghs", split["mid"]
    assert sorted(split["mid"]) == sorted("gbhs")
    assert split["rest_eq"] == (
        "cmdn,eqfr,ospt,ikjl,ce,mo,gi,kq,bdf,np,hj,lrt->bghs"), split["rest_eq"]
    assert split["final_eq"] == "agbh,bghs->as", split["final_eq"]
    assert split["mid_shape"] == tuple(
        dim for lab, dim in zip("bghs", split["mid_shape"])
        for dim in [dim])  # 形状字段存在且是元组


def test_split_equation_reconstructs_the_contraction():
    shapes = [_scaled(s) for s in TASK_SHAPES]
    rng = np.random.default_rng(20261214)
    ops = [rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes]
    ref = np.einsum(TASK_EQUATION, *ops, optimize="greedy")
    for pick in ([0], [1], [0, 2]):
        split = _mixed.split_equation(TASK_EQUATION, shapes, pick)
        rest = np.einsum(split["rest_eq"],
                         *[ops[i] for i in split["rest_index"]], optimize="greedy")
        got = np.einsum(split["final_eq"], *[ops[i] for i in pick], rest,
                        optimize="greedy")
        rel = _rel(got, ref)
        assert rel < 1e-12, (pick, rel)


# ── 2. 数值与单精度直跑 ────────────────────────────────────────────────────
def test_mixed_matches_double_precision_reference_complex128():
    with _block_env("off"):
        shapes = _distill_shapes(20)
        rng = np.random.default_rng(7)
        ops = [rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes]
        ref = _api.contract(DISTILL_EQUATION, *ops, kernel_force="generic",
                            optimize="greedy", profile=False)
        got = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                            optimize="greedy", profile=False)
        record = _mixed.last_mixed()
        kernel = _api.last_kernel()
    assert got.dtype == np.dtype(np.complex128)
    rel = _rel(got, ref)
    assert rel < 1e-4, rel
    assert record is not None and record["mode"] in ("outsider", "prefix"), record
    assert record["low_dtype"] == "complex64", record
    assert kernel is not None and kernel.get("ran") == "mixed", kernel


def test_mixed_matches_double_precision_reference_float64():
    with _block_env("off"):
        shapes = _distill_shapes(20)
        rng = np.random.default_rng(8)
        ops = [rng.standard_normal(s) for s in shapes]
        ref = _api.contract(DISTILL_EQUATION, *ops, kernel_force="generic",
                            optimize="greedy", profile=False)
        got = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                            optimize="greedy", profile=False)
        record = _mixed.last_mixed()
    assert got.dtype == np.dtype(np.float64)
    rel = _rel(got, ref)
    assert rel < 1e-4, rel
    assert record is not None and record["low_dtype"] == "float32", record


def test_single_precision_inputs_are_not_downcast():
    with _block_env("off"):
        shapes = _distill_shapes(20)
        rng = np.random.default_rng(11)
        low = [(rng.standard_normal(s) + 1j * rng.standard_normal(s)).astype(np.complex64)
               for s in shapes]
        ref = _api.contract(DISTILL_EQUATION, *low, kernel_force="generic",
                            optimize="greedy", profile=False)
        got = _api.contract(DISTILL_EQUATION, *low, kernel_force="mixed",
                            optimize="greedy", profile=False)
        record = _mixed.last_mixed()
    assert got.dtype == np.dtype(np.complex64)
    rel = _rel(got, ref)
    assert rel < 1e-5, rel
    assert record is not None and record["low_dtype"] == "complex64", record


# ── 3. 分块低精度段 ────────────────────────────────────────────────────────
def test_block_plan_skips_small_and_plans_large_shapes():
    with _block_env("auto"):
        small = _mixed.block_plan(REST_EQUATION, tuple(map(tuple, _rest_shapes(20))),
                                  np.dtype(np.complex64), optimize="greedy", cache=False)
        assert small is None, small
        large = _mixed.block_plan(REST_EQUATION, tuple(map(tuple, _rest_shapes(100))),
                                  np.dtype(np.complex64), optimize="greedy", cache=False)
    assert large is not None
    assert 2 <= large["chunks"] <= _mixed.BLOCK_MAX_CHUNKS, large
    assert large["max_inter_after"] * _mixed.BLOCK_MIN_REDUCTION <= \
        large["max_inter_before"], large
    assert large["labels"], large
    with _block_env("off"):
        off = _mixed.block_plan(REST_EQUATION, tuple(map(tuple, _rest_shapes(100))),
                                np.dtype(np.complex64), optimize="greedy", cache=False)
    assert off is None, off
    # GPU 家族用更少的块（实测 DCU 上 4 块比 16 块快）：target_chunks=4 必须给出 ≤4 块。
    gpu = _mixed.block_plan(REST_EQUATION, tuple(map(tuple, _rest_shapes(100))),
                            np.dtype(np.complex64), optimize="greedy", cache=False,
                            target_chunks=_mixed.BLOCK_GPU_TARGET_CHUNKS)
    assert gpu is not None and 2 <= gpu["chunks"] <= _mixed.BLOCK_GPU_TARGET_CHUNKS, gpu
    # GPU 分块标签评分跨优化器保守：spin2_c2_mid 的 dp/greedy 都选更快的 'm'
    # （此前 dp 的流量估计选 'g'，DCU 实测 12.4 ms vs 'm' 10.1 ms）。
    c2_mid_eq = "eofp,ambn,cgdh,ce,mo,Mbdf,Mnph,Pga->PM"
    c2_mid_shapes = ((4, 4, 48, 48), (4, 4, 48, 48), (4, 4, 48, 48),
                     (4, 4), (4, 4), (9, 48, 48, 48), (9, 48, 48, 48),
                     (2, 4, 4))
    plan_mid = _mixed.plan_mixed(c2_mid_eq, c2_mid_shapes, optimize="dp",
                                 cache=False)
    mid_stage = ([c2_mid_shapes[i] for i in plan_mid["rest_index"]]
                 + [tuple(plan_mid["mid_shape"])])
    for order in ("dp", "greedy"):
        chosen = _mixed.block_plan(plan_mid["second_eq"], tuple(mid_stage),
                                   np.dtype(np.complex64), optimize=order,
                                   cache=False, target_chunks=4, plan_score=True)
        assert chosen is not None and chosen["labels"] == ("m",), (order, chosen)


def test_blocked_low_contract_matches_unblocked():
    shapes = _rest_shapes(20)
    rng = np.random.default_rng(13)
    ops = [rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes]
    low = [op.astype(np.complex64) for op in ops]
    ref = _api.contract(REST_EQUATION, *low, kernel_force="generic",
                        optimize="greedy", profile=False)
    with _block_env("off"):
        plain = _mixed._low_contract(REST_EQUATION, ops, np.dtype(np.complex64),
                                     np.dtype(np.complex128), engine="generic",
                                     optimize="greedy", cache=False)
        assert _mixed._LAST_BLOCK is None
    with _block_env("on"):
        got = _mixed._low_contract(REST_EQUATION, ops, np.dtype(np.complex64),
                                   np.dtype(np.complex128), engine="generic",
                                   optimize="greedy", cache=False)
        block = _mixed._LAST_BLOCK
    assert block is not None and block["chunks"] >= 2, block
    assert got.dtype == np.dtype(np.complex64) and got.shape == ref.shape
    rel = _rel(got, plain)
    assert rel < 1e-5, rel
    assert _rel(plain, ref) < 1e-6


def test_block_mode_env_parsing():
    expectations = {"": "auto", "0": "off", "false": "off", " OFF ": "off",
                    "no": "off", "1": "on", "true": "on", "Yes": "on",
                    "whatever": "auto"}
    for text, expected in expectations.items():
        with _block_env(text):
            assert _mixed.block_mode() == expected, (text, _mixed.block_mode())


def test_mixed_accepts_torch_tensors_and_blocks():
    """torch 张量的 dtype 归一：``torch.complex64`` 不能喂 ``np.dtype``（曾在此崩）。"""
    try:
        import torch
    except ImportError:
        raise unittest.SkipTest("torch not installed")
    with _block_env("off"):
        shapes = _distill_shapes(20)
        rng = np.random.default_rng(17)
        arrays = [rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes]
        ops = [torch.from_numpy(a.astype(np.complex128)) for a in arrays]
        ref = _api.contract(DISTILL_EQUATION, *arrays, kernel_force="generic",
                            optimize="greedy", profile=False)
        got = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                            optimize="greedy", profile=False)
        assert str(got.dtype) == "torch.complex128", got.dtype
        assert _rel(got.numpy(), ref) < 1e-4, _rel(got.numpy(), ref)
    with _block_env("on"):
        blocked = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                                optimize="greedy", profile=False)
        block = _mixed.last_mixed().get("block")
    assert block is not None and block["chunks"] >= 2, block
    assert _rel(blocked.numpy(), ref) < 1e-4, _rel(blocked.numpy(), ref)


def test_cost_model_and_engine_on_memory_bound_production():
    """内存主导实例：代价模型用转置流量选 prefix 切分，低精度引擎自动选 generic。"""
    plan = _mixed.choose_split(PRODUCTION_EQUATION, PRODUCTION_SHAPES,
                               optimize="auto", cache=False)
    assert plan.get("mode") == "prefix", plan.get("mode")
    assert plan.get("split") == [7], plan.get("split")
    assert plan.get("gain", 0.0) > _mixed.MIN_GAIN, plan.get("gain")
    engine_shapes = ([PRODUCTION_SHAPES[i] for i in plan["rest_index"]]
                     + [tuple(plan["mid_shape"])])
    engine = _mixed.resolve_low_kernel(plan["second_eq"], [], "auto",
                                       shapes=engine_shapes)
    assert engine == "generic", engine
    # 算力主导的 distill6 rest 段仍选 dedicated。
    rest_shapes = [(4, 4, 100, 100)] * 6 + [(4, 4)] * 4 \
        + [(3, 100, 100, 100)] * 4 + [(3, 100, 100)]
    assert _mixed.resolve_low_kernel(REST_EQUATION, [], "auto",
                                     shapes=rest_shapes) == "dedicated"
    # 分段规划器选择结果缓存：同方程/形状/itemsize 重复返回，cache=False 不写入。
    _mixed._STAGE_PLANNER_CACHE.clear()
    shapes_key = tuple(tuple(s) for s in rest_shapes)
    first = _mixed._best_stage_planner(REST_EQUATION, shapes_key, cache=True,
                                       itemsize=8)
    assert _mixed._STAGE_PLANNER_CACHE, "分段规划器选择未进入缓存"
    assert _mixed._best_stage_planner(REST_EQUATION, shapes_key, cache=True,
                                      itemsize=8) == first
    # prefix 单操作数纯转置（flowed_seq 的 tambn->abmnt）跳过双精度转置段。
    flow_shapes = [(6, 2, 21, 8, 8), (6, 4, 4, 4, 8)]
    rng = np.random.default_rng(31)
    flow_ops = [rng.standard_normal(s) + 1j * rng.standard_normal(s)
                for s in flow_shapes]
    flow_ref = _api.contract("tSLnp,tambn->SLpamb", *flow_ops,
                             kernel_force="generic", optimize="greedy",
                             profile=False)
    flow_got = _mixed.contract_mixed("tSLnp,tambn->SLpamb", flow_ops,
                                     optimize="greedy", cache=False)
    flow_rec = _mixed.last_mixed()
    assert (flow_rec and flow_rec["mode"] == "prefix"
            and flow_rec["first_permutation_skipped"] is True
            and flow_rec["low_eq"] == "tSLnp,tambn->SLpamb"), flow_rec
    assert _rel(flow_got, flow_ref) < 1e-4, _rel(flow_got, flow_ref)
    # 显式取值与环境变量仍优先。
    assert _mixed.resolve_low_kernel(REST_EQUATION, [], "dedicated",
                                     shapes=rest_shapes) == "dedicated"
    assert _mixed.resolve_low_kernel(plan["second_eq"], [], "generic",
                                     shapes=engine_shapes) == "generic"
    # 分块触发含"中间体 ≥ 输入总元素数的 25%"：高精度模式下 production 第二段
    # （中间体 92 MB vs 输入 4.1 GB）不触发（否则选到慢块计划），distill6 rest
    # （768 MB vs 199 MB）仍触发。
    with _block_env("auto"):
        prod_stage = ([PRODUCTION_SHAPES[i] for i in plan["rest_index"]]
                      + [tuple(plan["mid_shape"])])
        assert _mixed.block_plan(plan["second_eq"], tuple(map(tuple, prod_stage)),
                                 np.dtype("complex128"), optimize="greedy",
                                 cache=False) is None
        assert _mixed.block_plan(REST_EQUATION, tuple(map(tuple, rest_shapes)),
                                 np.dtype("complex128"), optimize="greedy",
                                 cache=False) is not None


def test_double_precision_mode_keeps_machine_accuracy():
    """``PYQCD_EINSUM_MIXED_PRECISION=double``：不降精度，rel 达机器精度。"""
    with _precision_env(None):
        assert _mixed.mixed_precision_mode() == "single"
    with _precision_env("double"):
        assert _mixed.mixed_precision_mode() == "double"
    with _block_env("off"):
        shapes = _distill_shapes(20)
        rng = np.random.default_rng(23)
        ops = [rng.standard_normal(s) + 1j * rng.standard_normal(s) for s in shapes]
        ref = _api.contract(DISTILL_EQUATION, *ops, kernel_force="generic",
                            optimize="greedy", profile=False)
        with _precision_env("double"):
            got = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                                optimize="greedy", profile=False)
            record = _mixed.last_mixed()
        rel = _rel(got, ref)
        assert record is not None and record["precision"] == "double", record
        assert record["low_dtype"] == "complex128", record
        assert rel < 1e-12, rel
        # 缺省 single 模式记为 single。
        got_single = _api.contract(DISTILL_EQUATION, *ops, kernel_force="mixed",
                                   optimize="greedy", profile=False)
        assert _mixed.last_mixed()["precision"] == "single"
        assert _rel(got_single, ref) > 1e-9, _rel(got_single, ref)


# ── 4. 低精度 dtype 映射 ───────────────────────────────────────────────────
def test_low_dtype_for_contracts():
    assert _mixed.low_dtype_for(np.dtype("complex128")) == np.dtype("complex64")
    assert _mixed.low_dtype_for(np.dtype("float64")) == np.dtype("float32")
    try:
        _mixed.low_dtype_for(np.dtype("complex64"))
    except ValueError as exc:
        message = str(exc)
    else:
        raise AssertionError("单精度输入调用 low_dtype_for 必须抛 ValueError")
    assert "complex64" in message and "mixed" in message, message


def test_blocked_contract_accumulates_fixed_labels_absent_from_output():
    """固定标签不在输出里时（如 spin2_c2 的 f），各块必须累加而不是覆盖。"""
    eq = "ab,bc->ac"
    rng = np.random.default_rng(20261215)
    ops = [np.ascontiguousarray(rng.standard_normal((3, 4)) + 1j * rng.standard_normal((3, 4))),
           np.ascontiguousarray(rng.standard_normal((4, 5)) + 1j * rng.standard_normal((4, 5)))]
    low = np.dtype("complex64")
    expected = _mixed._cast(ops[0], low) @ _mixed._cast(ops[1], low)
    expected = np.asarray(expected, dtype=np.complex128)
    for labels in (("b",), ("a",)):
        got = _mixed._blocked_contract(
            eq, ops, low, engine="generic", optimize="greedy", cache=False,
            plan={"labels": labels})
        rel = _rel(np.asarray(got, dtype=np.complex128), expected)
        assert rel < 1e-5, (labels, rel)
    # 非输出标签的分块结果旧实现在 multi-chunk 时会覆盖只剩最后一块（rel≈1）。
    got_b = _mixed._blocked_contract(
        eq, ops, low, engine="generic", optimize="greedy", cache=False,
        plan={"labels": ("b",)})
    assert _rel(np.asarray(got_b, dtype=np.complex128), expected) < 1e-5




def test_chunked_low_fallback_splits_huge_operand():
    """CPU 低精度段巨大操作数按非输出标签分块 cast+收缩，结果与整式一致。"""
    eq = "ab,bc->ac"
    rng = np.random.default_rng(20261215)
    ops = [np.ascontiguousarray(rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3))),
           np.ascontiguousarray(rng.standard_normal((3, 5)) + 1j * rng.standard_normal((3, 5)))]
    old_huge = _mixed.FUSED_GPU_MIN_ELEMENTS
    old_target = _mixed.CHUNKED_LOW_TARGET_ELEMENTS
    _mixed.FUSED_GPU_MIN_ELEMENTS = 10
    _mixed.CHUNKED_LOW_TARGET_ELEMENTS = 4
    try:
        got = _mixed._low_contract(
            eq, ops, np.dtype("complex64"), np.dtype("complex128"),
            engine="generic", optimize="greedy", cache=False)
        info = _mixed._LAST_CHUNKED
    finally:
        _mixed.FUSED_GPU_MIN_ELEMENTS = old_huge
        _mixed.CHUNKED_LOW_TARGET_ELEMENTS = old_target
    assert info is not None and info["split_label"] == "b", info
    assert info["chunks"] >= 2, info
    expected = ops[0].astype(np.complex64) @ ops[1].astype(np.complex64)
    rel = _rel(np.asarray(got, dtype=np.complex128), np.asarray(expected, dtype=np.complex128))
    assert rel < 1e-5, rel





def test_declined_small_output_reduction_detection():
    """GPU declined 小输出归约走 backend 的判据：corr_overlap 命中，basis_vertex 不命中。"""
    ops_corr = [np.zeros((64, 16, 8, 8, 3), dtype=np.complex128)] * 2
    assert _mixed._small_output_reduction("nzyxc,mzyxc->nm", ops_corr)
    ops_basis = [np.zeros((16, 16, 16, 3, 3), dtype=np.complex128),
                 np.zeros((400, 16, 16, 16, 3), dtype=np.complex128)]
    assert not _mixed._small_output_reduction("zyxcd,nzyxd->nzyxc", ops_basis)





def test_gpu_prefix_engine_selection():
    """GPU prefix 默认 generic（缓存 opt 表达式）；会触发分块的形状保留 dedicated。"""
    with patch("pyqcd.einsum._mixed._array_family", lambda _ops: "cupy"):
        with patch("pyqcd.einsum._mixed._planned_stats",
                   return_value=(1000.0, 16, 16)):
            assert _mixed._gpu_prefix_prefers_generic(
                "uv,vw->uw", [(4, 4), (4, 4)], [object()], 8.0) is True
            assert _mixed.resolve_low_kernel(
                "ab,bc->ac", [object()], "auto", shapes=[(4, 4), (4, 4)],
                itemsize=8.0, prefix=True) == "generic"
        # 128 MiB 中间体（≥64 MiB）且 16M ≥ 25%×4M → 触发分块 → dedicated。
        with patch("pyqcd.einsum._mixed._planned_stats",
                   return_value=(9.0e9, 16_000_000, 4_000_000)):
            assert _mixed._gpu_prefix_prefers_generic(
                "uv,vw->uw", [(4, 4), (4, 4)], [object()], 8.0) is False
            assert _mixed.resolve_low_kernel(
                "cd,de->ce", [object()], "auto", shapes=[(4, 4), (4, 4)],
                itemsize=8.0, prefix=True) == "dedicated"
        # 中间体够大但低于输入 25% 比例 → 不分块 → 仍 generic。
        with patch("pyqcd.einsum._mixed._planned_stats",
                   return_value=(9.0e9, 8_500_000, 100_000_000)):
            assert _mixed._gpu_prefix_prefers_generic(
                "uv,vw->uw", [(4, 4), (4, 4)], [object()], 8.0) is True
    with patch("pyqcd.einsum._mixed._array_family", lambda _ops: "numpy"):
        assert not _mixed._gpu_prefix_prefers_generic(
            "uv,vw->uw", [(4, 4), (4, 4)], [object()], 8.0)


def test_default_route_mixed_dp_warns_once():
    """tune=false 未指定 kernel_force：默认 mixed+dp；首进程调用警告一次并介绍四内核。"""
    from ..einsum import _specialize, contract

    rng = np.random.default_rng(20261216)
    ops = [np.ascontiguousarray(rng.standard_normal((4, 4))
                                + 1j * rng.standard_normal((4, 4)))
           for _ in range(2)]
    _api._reset_default_mixed_notice()
    saved_lang = _specialize.set_language("zh")
    captured: dict[str, object] = {}
    original_mixed = _mixed.contract_mixed

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return original_mixed(*args, **kwargs)

    try:
        with patch.dict(os.environ, {_specialize.NOTICE_ENV: "1"}), \
                patch.object(_mixed, "contract_mixed", side_effect=spy):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                contract("ij,jk->ik", *ops, kernel_force="generic",
                         profile=False)
                assert not caught, [str(item.message) for item in caught]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                contract("ij,jk->ik", *ops, profile=False)
                first_count = len(caught)
                message = str(caught[0].message) if caught else ""
                contract("ij,jk->ik", *ops, profile=False)
                second_count = len(caught)
            # 警告不受 PYQCD_EINSUM_NOTICE=0 静音（可用 Python warnings 过滤）。
            _api._reset_default_mixed_notice()
            with patch.dict(os.environ, {_specialize.NOTICE_ENV: "0"}):
                with warnings.catch_warnings(record=True) as caught_off:
                    warnings.simplefilter("always")
                    contract("ij,jk->ik", *ops, profile=False)
            assert len(caught_off) == 1, [str(item.message) for item in caught_off]
        # 英文提示同口径。
        _specialize.set_language("en")
        _api._reset_default_mixed_notice()
        with patch.dict(os.environ, {_specialize.NOTICE_ENV: "1"}):
            with warnings.catch_warnings(record=True) as caught_en:
                warnings.simplefilter("always")
                contract("ij,jk->ik", *ops, profile=False)
        en_message = str(caught_en[0].message) if caught_en else ""
        for token in ("precision-loss warning", "tune=false", "optimize=dp",
                      "low", "mixed", "high", "original"):
            assert token in en_message, (token, en_message)
        # 资格判定缓存：同 (方程/形状/dtype) 第二次命中缓存，不再解析方程。
        _api._DEFAULT_ROUTE_CACHE.clear()
        assert _api._default_route_allowed("ij,jk->ik", ops)
        with patch.object(_mixed, "default_route_supported",
                          side_effect=AssertionError("cache miss")):
            assert _api._default_route_allowed("ij,jk->ik", ops)
    finally:
        _specialize.set_language(saved_lang)
        _api._reset_default_mixed_notice()

    assert _api.last_kernel()["ran"] == "mixed", _api.last_kernel()
    assert captured.get("optimize") == "dp", captured
    assert first_count == 1 and second_count == 1, (first_count, second_count)
    for token in ("精度损失", "tune=false", "optimize=dp", "low", "mixed",
                  "high", "original"):
        assert token in message, (token, message)


def test_batched_basis_contract_plan_detection():
    """批处理色基收缩形态识别（basis_vertex 命中，归约/错布局返回 None）。"""
    a = np.zeros((16, 16, 16, 3, 3), dtype=np.complex128)
    b = np.zeros((400, 16, 16, 16, 3), dtype=np.complex128)
    plan = _mixed._batched_basis_contract_plan("zyxcd,nzyxd->nzyxc", [a, b])
    assert plan is not None, plan
    assert (plan["a_index"], plan["b_index"], plan["batch"], plan["m"],
            plan["n"], plan["k"]) == (0, 1, 4096, 3, 400, 3), plan
    assert plan["out_shape"] == (400, 16, 16, 16, 3), plan
    swapped = _mixed._batched_basis_contract_plan("nzyxd,zyxcd->nzyxc", [b, a])
    assert swapped is not None and swapped["a_index"] == 1, swapped
    small = np.zeros((2, 3, 3), dtype=np.complex128)
    small_b = np.zeros((5, 2, 3), dtype=np.complex128)
    assert _mixed._batched_basis_contract_plan("zcd,nzd->nzc",
                                               [small, small_b]) is not None
    assert _mixed._batched_basis_contract_plan(
        "nzyxc,mzyxc->nm",
        [np.zeros((4, 2, 2, 3), dtype=np.complex128),
         np.zeros((4, 2, 2, 3), dtype=np.complex128)]) is None
    assert _mixed._batched_basis_contract_plan(
        "ij,jk->ii", [np.zeros((2, 2)), np.zeros((2, 2))]) is None
    # numpy（非 GPU）不触发融合核，保持 generic/declined 原路径。
    assert _mixed._fused_batched_basis_contract(
        "zyxcd,nzyxd->nzyxc", [a, b], np.dtype(np.complex128)) is None
    # declined 不降精度：complex128 记账 precision='double'（不再是 low_dtype 的 single）。
    rng = np.random.default_rng(7)
    x = (rng.standard_normal((2, 3, 3)) + 1j * rng.standard_normal((2, 3, 3)))
    y = (rng.standard_normal((5, 2, 3)) + 1j * rng.standard_normal((5, 2, 3)))
    _mixed.contract_mixed("zcd,nzd->nzc", [x, y], optimize="greedy", cache=False)
    rec = _mixed.last_mixed()
    assert rec and rec["mode"] == "declined" and rec["precision"] == "double", rec
    # 非 GPU（numpy）不走 opt_einsum 低精度段快路径。
    assert _mixed._opt_expression_contract(
        "ab,bc->ac", [np.ones((2, 3)), np.ones((3, 4))], optimize="greedy") is None


def test_batched_basis_contract_cuda():
    """CUDA 批处理色基 c128 融合核：直接调用 + ``_declined`` 接线（无卡跳过）。"""
    try:
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device unavailable")
    except ImportError:
        raise unittest.SkipTest("torch unavailable")
    from ..einsum import _kernel_cuda
    dev = torch.device("cuda")
    a = torch.randn((2, 4, 3), dtype=torch.complex128, device=dev)
    b = torch.randn((5, 2, 3), dtype=torch.complex128, device=dev)
    out = torch.empty((5, 2, 4), dtype=torch.complex128, device=dev)
    assert _kernel_cuda.batched_basis_c128_contract(a, b, out, 2, 4, 5, 3)
    torch.cuda.synchronize()
    ref = torch.einsum("zcd,nzd->nzc", a, b)
    rel = float((out - ref).abs().norm() / ref.abs().norm())
    assert rel < 1e-12, rel
    cached = _mixed._fused_batched_basis_contract("zcd,nzd->nzc", [a, b],
                                                  torch.complex128)
    assert cached is not None, "GPU 融合批处理色基核未命中"
    torch.cuda.synchronize()
    rel2 = float((cached - ref).abs().norm() / ref.abs().norm())
    assert rel2 < 1e-12, rel2
    # GPU generic 低精度段走 opt_einsum 预编译表达式快路径。
    assert _mixed._opt_expression_contract("ab,bc->ac",
                                           [np.ones((2, 3)), np.ones((3, 4))],
                                           optimize="greedy") is None
    x = torch.randn((4, 5), dtype=torch.complex128, device=dev)
    y = torch.randn((5, 3), dtype=torch.complex128, device=dev)
    low_out = _mixed._low_contract("ab,bc->ac", [x, y], torch.complex64,
                                   torch.complex128, engine="generic",
                                   optimize="greedy", cache=False)
    torch.cuda.synchronize()
    assert low_out.dtype == torch.complex64
    assert _mixed._LAST_LOW_IMPL == "opt_expression", _mixed._LAST_LOW_IMPL
    low_ref = x.to(torch.complex64) @ y.to(torch.complex64)
    rel3 = float((low_out - low_ref).abs().norm() / low_ref.abs().norm())
    assert rel3 < 1e-5, rel3
    # GPU c128 重叠内积融合核：C = A @ B^T（nzyxc,mzyxc->nm 形态）。
    ia = torch.randn((3, 5), dtype=torch.complex128, device=dev)
    ib = torch.randn((4, 5), dtype=torch.complex128, device=dev)
    inner = _mixed._fused_inner_contract("ab,cb->ac", [ia, ib],
                                         torch.complex128)
    assert inner is not None, "GPU 内积融合核未命中"
    torch.cuda.synchronize()
    inner_ref = torch.einsum("ab,cb->ac", ia, ib)
    rel4 = float((inner - inner_ref).abs().norm() / inner_ref.abs().norm())
    assert rel4 < 1e-12, rel4
    plan_inner = _mixed._inner_contract_plan(
        "nzyxc,mzyxc->nm",
        [np.zeros((4, 2, 2, 2, 3), dtype=np.complex128),
         np.zeros((5, 2, 2, 2, 3), dtype=np.complex128)])
    assert plan_inner is not None and plan_inner["rows_a"] == 4, plan_inner
    assert _mixed._inner_contract_plan(
        "zyxcd,nzyxd->nzyxc",
        [np.zeros((2, 2, 2, 3, 3), dtype=np.complex128),
         np.zeros((4, 2, 2, 2, 3), dtype=np.complex128)]) is None


TESTS = (
    test_split_equation_matches_the_task_example,
    test_split_equation_reconstructs_the_contraction,
    test_mixed_matches_double_precision_reference_complex128,
    test_mixed_matches_double_precision_reference_float64,
    test_single_precision_inputs_are_not_downcast,
    test_block_plan_skips_small_and_plans_large_shapes,
    test_blocked_low_contract_matches_unblocked,
    test_block_mode_env_parsing,
    test_mixed_accepts_torch_tensors_and_blocks,
    test_cost_model_and_engine_on_memory_bound_production,
    test_double_precision_mode_keeps_machine_accuracy,
    test_low_dtype_for_contracts,
    test_blocked_contract_accumulates_fixed_labels_absent_from_output,
    test_chunked_low_fallback_splits_huge_operand,
    test_declined_small_output_reduction_detection,
    test_gpu_prefix_engine_selection,
    test_default_route_mixed_dp_warns_once,
    test_batched_basis_contract_plan_detection,
    test_batched_basis_contract_cuda,
)


def test_einsum_mixed_contracts() -> None:
    """把本模块的 ``TESTS`` 逐条跑一遍；供 ``python -m pyqcd.testing`` 收录。"""
    passed = skipped = 0
    failures: list[str] = []
    for test in TESTS:
        try:
            test()
        except unittest.SkipTest:
            skipped += 1
        except AssertionError as exc:
            failures.append(f"{test.__name__}: {exc}")
        else:
            passed += 1
    if failures:
        raise AssertionError(
            f"{len(failures)} 条 mixed 契约失败：" + "; ".join(failures))
    if passed == 0:
        raise unittest.SkipTest(f"mixed contracts did not run ({skipped} skipped)")


def main() -> int:
    passed = skipped = failed = 0
    for test in TESTS:
        try:
            test()
        except unittest.SkipTest as exc:
            skipped += 1
            print(f"SKIP {test.__name__}: {exc}", flush=True)
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}", flush=True)
        except Exception as exc:                          # noqa: BLE001 - 报告用
            failed += 1
            print(f"ERROR {test.__name__}: {type(exc).__name__}: {exc}", flush=True)
        else:
            passed += 1
            print(f"PASS {test.__name__}", flush=True)
    print(f"{passed} passed, {skipped} skipped, {failed} failed", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
