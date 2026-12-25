"""Collision-resistant run-directory allocation for pipeline runs.

中文说明（模块级）
------------------
1. 模块定位
   本模块负责为每次管线运行原子地分配一个唯一输出目录名，避免并发/独立任务
   或同一秒启动的多进程选到同一候选目录。它是 ``pyqcd.pipeline`` 运行目录
   分配的唯一底层实现，被 ``_runner.make_run_dir`` 与 ``_steps.run_pipeline``
   （默认 ``run_dir=None`` 时）调用。

2. 背景与算法/约定
   - 命名格式：``output_<YYYYMMDD_HHMMSS>_<subsecond:09d>_p<PID>_<16hex>``，
     其中时间戳取自 ``time.time_ns()``，纳秒小数部分补 9 位，``16hex`` 为
     ``secrets.token_hex(8)``（64-bit 随机令牌）；可选 ``tag`` 以 ``_<tag>``
     追加在末尾，便于人工识别但仅允许单个路径分量。
   - 防碰撞机制：候选目录用 ``os.makedirs(run_dir, exist_ok=False)`` 原子创建，
     已存在则 ``FileExistsError`` 重试，最多 ``_MAX_RESERVATION_ATTEMPTS=16``
     次；创建成功即返回，不依赖事后覆盖或锁文件。
   - 安全校验：``tag`` 拒绝 NUL 字节、路径分隔符（``os.sep`` 与 ``os.altsep``）
     以及 ``os.path.basename(tag) != tag`` 的路径遍历/多级路径输入；
     ``tag=''`` 与 ``None`` 等价且不做后缀。
   - 路径根 ``output_root`` 会先 ``os.makedirs(..., exist_ok=True)`` 再分配。

3. 主要公开 API 一览
   - ``reserve_unique_run_dir(output_root, tag=None) -> str``：原子创建并返回
     唯一运行目录路径。
   - 内部 helper：``_validate_tag(tag)`` 校验并归一化显示标签。

4. 数据流 / 上下游
   上游：``pyqcd.pipeline._config.OUTPUT_DIR`` 或调用方显式 ``run_dir`` 父目录；
   下游：返回的 ``run_dir`` 交给 ``make_run_dir`` 创建 ``data/analysis/plots``
   子目录，或直接写入 ``run_config.json``、``data/conf{cid}`` 等产物。调用方为
   ``_runner.make_run_dir`` 与 ``_steps.run_pipeline``。

5. 最小使用示例
   ::

       from pyqcd.pipeline._run_dir import reserve_unique_run_dir
       run_dir = reserve_unique_run_dir('output', tag='test12')
       print(run_dir)  # output/output_YYYYMMDD_HHMMSS_xxxxxxxxx_pPID_xxxxxxxxxxxxxxxx_test12

6. 注意事项与边界
   - 重试耗尽会抛 ``FileExistsError``；16 次尝试在高并发下仍失败通常意味着
     目录权限/磁盘问题或极端坏的随机源。
   - 仅创建运行目录本身，不创建 ``data/``/``plots/`` 等子目录（由调用方负责）。
   - ``tag`` 非法（非 str 且非 None）会抛 ``ValueError``；注意 ``tag=0``/list
     等也会被拒绝，而空字符串允许且视为无标签。
   - 原子性依赖本地文件系统 ``mkdir`` 语义；在网络文件系统上需确认服务端
     ``exist_ok=False`` 的原子性。
"""

from __future__ import annotations

import os
import secrets
import time


_MAX_RESERVATION_ATTEMPTS = 16


def _validate_tag(tag: str | None) -> str | None:
    """Reject path-like display tags before any directory is created.

    目的
    ----
    在创建运行目录前校验人工可读标签 ``tag``，确保它至多是单个安全路径分量，
    防止目录穿越、NUL 注入或意外建出多层目录。

    参数
    ----
    tag : str or None
        用户提供的显示标签；``None`` 或空字符串 ``''`` 直接原样返回（表示无标签）。

    返回
    ----
    str or None
        校验通过的原始标签（不做内容改写）。

    异常
    ----
    ValueError
        - ``tag`` 非 ``str`` 且非 ``None``；
        - 含 NUL 字符 ``\\x00``；
        - ``os.path.basename(tag) != tag``（含 ``/`` 或绝对/相对层级路径）；
        - 平台存在 ``os.altsep`` 且标签中含该分隔符（如 Windows 反斜杠路径）。

    Notes
    -----
    ``tag=''`` 返回空字符串而非 ``None``，后续 ``if tag:`` 判定为假等价于无后缀。
    """
    # None/空串表示无标签，直接放行
    if tag is None or tag == '':
        return tag
    if not isinstance(tag, str):
        raise ValueError(f'tag must be a string or None, got {tag!r}')
    # 拒绝 NUL、路径分隔符与多级路径；tag 必须是单个路径分量
    if ('\x00' in tag or os.path.basename(tag) != tag
            or (os.path.altsep is not None and os.path.altsep in tag)):
        raise ValueError(f'tag must be a single path component, got {tag!r}')
    return tag


def reserve_unique_run_dir(output_root: str, tag: str | None = None) -> str:
    """Atomically reserve and return a unique default run directory.

    The human-readable second remains in the name, while nanoseconds, PID,
    and a 64-bit random token prevent independent jobs from selecting the
    same candidate.  ``exist_ok=False`` is the final race-free arbiter.

    目的
    ----
    为一次管线运行分配全局唯一、可读且并发安全的运行目录，供 data/plots/
    analysis 产物与配置/日志快照落盘。

    参数
    ----
    output_root : str
        运行目录父根（如仓库 ``output/``）；不存在会自动创建。
    tag : str or None, optional
        可选显示标签，校验规则见 :func:`_validate_tag`。

    返回
    ----
    str
        已原子创建成功的唯一目录路径
        ``<output_root>/output_<stamp>_<ns>_p<pid>_<16hex>[_<tag>]``。

    异常
    ----
    - ``ValueError``：``tag`` 非法（非字符串/路径注入/含分隔符）；
    - ``OSError``：``output_root`` 无法创建或权限/磁盘错误；
    - ``FileExistsError``：连续 16 次候选目录均已存在（极少见，可能随机源
      异常或目录竞争极端）；错误信息包含 ``output_root`` 与尝试次数。

    算法步骤
    --------
    1. 校验 ``tag`` 并确保 ``output_root`` 存在；
    2. 循环最多 ``_MAX_RESERVATION_ATTEMPTS``（16）次：
       a. 取 ``time.time_ns()``，按秒格式化 ``YYYYMMDD_HHMMSS``；
       b. 取纳秒模 1e9 补 9 位作为亚秒字段；
       c. 拼接进程号 ``p<PID>`` 与 64-bit 随机 hex token，可选追加 ``_<tag>``；
       d. 以 ``os.makedirs(run_dir, exist_ok=False)`` 原子抢占目录名；
       e. 命中 ``FileExistsError`` 则重试下一轮，成功立即返回；
    3. 尝试耗尽则抛 ``FileExistsError``。

    Notes
    -----
    - 名字保留人类可读秒级时间便于排序和日志辨认；真正唯一性来自纳秒+PID+
      64-bit 随机数以及服务端原子 ``mkdir``;
    - 不创建任何子目录（如 ``data/``），也不写任何配置文件；
    - 该函数是 ``_runner.make_run_dir`` 与 ``run_pipeline`` 默认目录分配的
      共同底层入口。
    """
    tag = _validate_tag(tag)
    os.makedirs(output_root, exist_ok=True)
    # 多次尝试：时间戳 + 纳秒 + PID + 64-bit 随机 token 组合降低碰撞概率
    for _ in range(_MAX_RESERVATION_ATTEMPTS):
        now_ns = time.time_ns()
        stamp = time.strftime(
            '%Y%m%d_%H%M%S', time.localtime(now_ns // 1_000_000_000))
        subsecond = now_ns % 1_000_000_000
        name = (
            f'output_{stamp}_{subsecond:09d}_p{os.getpid()}_'
            f'{secrets.token_hex(8)}'
        )
        if tag:
            name = f'{name}_{tag}'
        run_dir = os.path.join(output_root, name)
        # exist_ok=False 是最终竞态仲裁：目录已存在则换下一个随机名重试
        try:
            os.makedirs(run_dir, exist_ok=False)
        except FileExistsError:
            continue
        return run_dir

    raise FileExistsError(
        f'failed to reserve a unique run directory under {output_root!r} '
        f'after {_MAX_RESERVATION_ATTEMPTS} attempts')
