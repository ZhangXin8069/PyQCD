"""
管线数据守卫：原始数据齐全度 / 输入数组校验 / ETA 进度日志
============================================================

整合 data/from-logs/logs/test7、data/from-logs/logs/test8 的工程化前置检查（照抄其逻辑，
泛化为路径与形状参数化版本；不 import logs/）：

    - check_raw_data：三类蒸馏原始数据（eigensystem / perambulators /
      configurations lime）逐组态齐全度，bad_list 明细（makedata 前置守卫）；
    - check_input_arrays：分析链输入数组（corr_pp / ops 等）存在性 +
      形状 + 有限性逐项校验（run 前置守卫）；
    - ProgressLog：时间戳 + flush + ETA 的轻量进度日志（服务器 nohup/tee
      下实时落盘可调控，tlog 语义）。

约定：返回 (n_ok, bad_list)，bad_list 为空才允许继续后续步骤。

中文说明（模块级）
------------------
1. 模块定位
   ``pyqcd.pipeline._validate`` 是管线/分析/回归运行前的**数据与进度守卫层**：
   - 对原始三类格点数据做齐全度检查，提前拦截缺文件/目录（避免长跑后段才
     失败）；
   - 对分析输入数组做存在性、shape、有限性校验（支持 .h5/.npy/.npz 回退）；
   - 提供 tlog 风格的 ``progress_log`` 与 ``ProgressLog`` ETA 进度反馈。
   本模块只做检查与日志，不执行业务计算、不修改数据文件。

2. 背景与算法/约定
   - 原始数据约定（``check_raw_data``）：
     * ``<baseline>/eigensystem/<ens_name>/<conf_id>/`` 下以 ``eigvecs_t``
       开头的文件数须 ≥ ``nt``；
     * ``<baseline>/perambulators/<ens_name>/light/<conf_id>/`` 下以
       ``perams.<cid>.`` 开头的文件数须 ≥ ``n_peram_src * nt``
       （d=0..n_peram_src-1 共 n_peram_src 套 × nt 个时间片）；
     * ``<baseline>/configurations/CLOVER/<ens_name>/<ens_name>_cfg_<cid>.lime``
       必须为文件（``isfile``）。
     任一缺失/不足即向 ``bad`` 追加一条中文说明（含 conf_id/实际数量/期望）。
   - 输入数组校验（``check_input_arrays``）：
     * ``spec`` 为 dict：``conf_ids`` + 可选 ``layout``（默认
       ``<data_root>/conf<cid>``）+ ``items`` 列表；每个 item 为
       ``{'name': 模板（支持 format(cid=...)）, 'ext': '.h5'|'.npy'|'.npz'|'any',
       'shape': tuple 或 None, 'dataset': str 或 None}``；
     * ``ext='any'`` 依次探测 .h5/.npy/.npz；.h5 用
       ``load_tensor_h5(dataset or 'data')`` 并兼容 ``.get()``；.npy 用
       ``np.load``；.npz 优先 ``dataset`` 否则取第一个文件键；
     * 校验 array.shape == spec['shape']（None 跳过）及对浮点/复数 dtype
       （kind 为 'f'/'c'）校验全部有限（``np.isfinite``）；异常/失败条目追加
       到 ``bad``——实现是**逐 item** append，而 ``n_ok = len(conf_ids) -
       len(bad)``：若同一组态多个 item 失败，n_ok 会被多扣甚至为负；调用方
       应以 ``bad_list`` 为空作为通过判据（模块约定）。
   - 进度日志（``progress_log``/``ProgressLog``）：
     * ``progress_log(msg)`` 打印 ``[HH:MM:SS] msg`` 并 ``flush=True``；
     * ``ProgressLog(total,label,every,logger)`` 记录开始 ``time.perf_counter()``；
       ``step(n_done=None, extra='')`` 更新完成数（缺省自增），仅在
       ``n % every == 0 or n == total or n == 1`` 时打印：进度百分比、
       已用秒数、线性外推 ETA = elapsed/n*(total-n)，可附 extra。
   - 模板存在性检查（``check_files_existence``，整合 lqcddb write_date）：
     对 ``path_templates`` 中的占位符 ``<name>`` 用关键字传入的取值列表求
     **笛卡尔积**；单占位符时组合以裸值表示、多占位符时以 dict 表示；
     首个全部文件存在的组合的大小作为基准，之后同模板文件大小不一致者归入
     ``corrupted``；不存在组合归入 ``missing``；打印三类清单（缺文件/损坏/
     正常）并返回 ``(existing, missing + corrupted)``。

3. 主要公开 API 一览
   - ``progress_log(msg) -> None``：时间戳 + flush 的轻量打印。
   - ``ProgressLog(total, label='', every=10, logger=progress_log)``：
     分步进度/ETA 日志器；方法 ``step(n_done=None, extra='')``。
   - ``check_raw_data(conf_ids, baseline, ens_name, nt=72, n_peram_src=4,
     verbose=True, logger=progress_log) -> (n_ok, bad_list)``：
     原始三类数据齐全度。
   - ``check_input_arrays(data_root, spec, verbose=True,
     logger=progress_log) -> (n_ok, bad_list)``：
     分析输入数组存在性/shape/有限性校验。
   - ``check_files_existence(path_templates, **kwargs) -> (existing, bad)``：
     模板占位符组合式文件存在性 + 大小一致性检查。

4. 数据流 / 上下游
   上游：原始数据目录树（eigensystem/perambulators/CLOVER）或前序步骤产出的
   h5/npy/npz 文件；下游：被 ``pyqcd.testing`` 的 makedata/run 脚本、回归
   管线、以及 ``pyqcd.pipeline`` 的 preflight hook（``run_pipeline(preflight=...)``）
   调用；``ProgressLog`` 被 ``_steps``/``_tmd9`` 的组态循环用于进度打印。
   本模块不写文件、不修改数据、不依赖 GPU。

5. 最小使用示例
   ::

       from pyqcd.pipeline._validate import (
           check_raw_data, check_input_arrays, ProgressLog, progress_log)
       n_ok, bad = check_raw_data([6250], '/data/baseline',
                                  'beta6.20_mu-0.2770_ms-0.2400_L24x72')
       print(n_ok, bad)
       prog = ProgressLog(10, label='stage=2pt', every=1)
       for _ in range(10):
           prog.step()

6. 注意事项与边界
   - ``check_raw_data`` 只按文件名前缀计数，不校验文件内容/大小/能否读取，
     也不验证 eigvecs 大小与 Nev 一致；perams 检查按 ``n_peram_src * nt``
     总数，不验证 d 范围/时间片连续性（重复同名文件计数也可能虚高）。
   - ``check_input_arrays`` 当下嵌套 helper ``_read`` 只在 ``ext`` 非
     `.h5/.npy/.npz` 且非 'any' 时通过... 实际上 "any"/".h5"/".npy"/".npz"
     各自分支处理；对 ``ext='.npz'`` 且 ``dataset`` 为空取 ``z.files[0]``；
     对 ``ext='any'`` 会探测三种扩展名后加载（npz 分支取 dataset 或首键）。
   - ``n_ok = len(conf_ids) - len(bad)`` 在“单组态多个 item 失败”时会得到
     负数/偏小值；调用方应把 ``bad_list`` 是否为空作为准入条件，不要仅信
     ``n_ok``。
   - ``check_files_existence`` 必须至少传一个占位符关键字参数，否则抛
     ``ValueError``；它只比较文件大小（不校验内容校验和），且以**遍历顺序
     第一个全存在组合**为大小基准（而非预先指定），输出顺序依赖
     ``itertools.product`` 的输入顺序；大小不一致记为 corrupted 并混入返回
     bad 列表；``path_templates`` 为空列表时返回空 existing/bad（不报错）。
   - ``ProgressLog`` 在 ``total=0`` 时：百分比用 ``pct = ... if self.total
     else '?'`` 保护为 ``'?'``；``eta = ... if n else 0.0`` 在 n=0 时返回
     0.0。``every`` 已被 ``max(int(every),1)`` 保护，不会发生除零；调用方仍
     应传正整数 total。
   - 日志默认 ``logger=progress_log``（单参数可调用对象，接受 str）；若传
     ``logging.Logger`` 对象会因不可调用而报 TypeError（与 ``_steps._info``
     的兼容封装不同），需要时可传 ``lambda m: logger.info(m)`` 之类的包装。
   - 所有检查函数在失败时**不抛异常**，而是收集 bad_list 返回；仅参数/Spec
     结构性错误或读取时意料外错误才按源码抛出对应异常（如 spec 缺 keys、
     ``check_files_existence`` 缺 kwargs 抛 ValueError）。
"""
from __future__ import annotations

import os
import time
from datetime import datetime

import numpy as np


def progress_log(msg):
    """tlog 语义：[HH:MM:SS] + 立即 flush。

    目的
    ----
    tlog（终端日志）风格的轻量进度打印：在服务器 ``nohup``/重定向文件或
    ``tee`` 管道场景下立即落盘，避免缓冲导致长时间看不到进度。

    参数
    ----
    msg : object
        日志消息（通常为 str；f-string 已格式化），由 ``print`` 转为字符串。

    返回
    ----
    None

    异常
    ----
    ``print`` 编码/IO 错误（如非 UTF-8 终端写入代理字符）可能抛出。

    Notes
    -----
    - 时间戳为本地时间 ``HH:MM:SS``（不含日期/时区）；
    - 使用 ``flush=True`` 保证行缓冲立即写出；
    - 同时被 ``ProgressLog`` 默认作为 logger 回调使用。
    """
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class ProgressLog:
    """分步进度日志器：每 k 步打印 时间戳/进度/已用/ETA。

    目的
    ----
    面向多组态/多步骤循环的轻量进度与 ETA 跟踪器：记录开始时间，每次
    ``step`` 更新完成计数，在特定节点输出 ``label n/total (pct) 已用 Xs
    ETA Ys [| extra]``，帮助长跑监控与日志审计（test7/test8 tlog 语义）。

    构造参数
    --------
    total : int
        总步数/总组态数（会 ``int(total)``；应为正整数，0 时百分比用 '?'）。
    label : str, optional
        进度前缀标签（如 ``"原始数据检查"`` 或 ``"stage=vertex"``）。
    every : int, optional
        打印间隔步数（默认 10；内部 ``max(int(every), 1)`` 防 0/负数导致
        ``% 0``）；无论间隔如何，第 1 步与最后一步（n==total）都会打印。
    logger : callable, optional
        单参数日志回调，默认 :func:`progress_log`；``_steps._new_stage_progress``
        会传适配后的 lambda 把消息转给 ``_info``。

    属性
    ----
    total, label, every, logger, t0, done
        分别保存总数、标签、间隔、回调、起始 ``time.perf_counter()`` 与当前
        完成计数（初始 0）。

    Notes
    -----
    - 计时用单调时钟 ``perf_counter``（不受系统时间调整影响）；
    - 非线程安全：多个线程共用实例会产生竞态；
    - ETA 为线性外推 ``elapsed/n*(total-n)``，不反映后续步骤真实耗时差异；
    - 不检查 n 是否超过 total（若 n>total ETA 为负但百分比 >100%，调用方应
      按顺序推进）。
    """

    def __init__(self, total, label="", every=10, logger=progress_log):
        """初始化进度器并记录起始时间。

        参数：``total`` 总步数（int 化）；``label`` 前缀；``every`` 打印间隔
        （强制至少 1）；``logger`` 单参回调（默认 progress_log）。
        返回：None。
        异常：``total/every`` 无法 int 转换时抛 TypeError/ValueError。
        Notes：只初始化状态，不打印；``t0`` 立即取 perf_counter，初始化本身
        耗时不计入后续 ETA 问题可忽略；初始 done=0。
        """
        self.total = int(total)
        self.label = label
        self.every = max(int(every), 1)
        self.logger = logger
        self.t0 = time.perf_counter()
        self.done = 0

    def step(self, n_done=None, extra=""):
        """推进到第 n_done 步（缺省自增 1）；每逢 every 打印 ETA。

        目的
        ----
        更新进度计数并在间隔/首步/末步打印含百分比、已用时间与线性 ETA 的
        进度消息，供长跑任务监控与日志审计。

        参数
        ----
        n_done : int or None, optional
            当前完成步数；``None`` 时 ``self.done += 1``，否则直接设为
            ``int(n_done)``（可跳步/回退，不校验单调性）。
        extra : str, optional
            附加信息，非空时以 ``" | <extra>"`` 追加到日志末尾（如耗时/
            组态号）。

        返回
        ----
        None

        异常
        ----
        ``n_done`` 不可 int 转换抛 TypeError/ValueError；日志回调异常透传。

        算法与打印条件
        --------------
        - n = self.done（自增或赋值后）；
        - 仅当 ``n % every == 0`` 或 ``n == total`` 或 ``n == 1`` 时打印；
        - elapsed = perf_counter() - t0；
        - ETA = elapsed/n*(total-n)（n==0 时取 0.0，避免除零）；
        - 百分比 = ``n/total*100:.0f%``（total==0 时 ``'?'``）；
        - 消息格式 ``f"{label} {n}/{total} ({pct}) 已用 {el:.0f}s ETA {eta:.0f}s"``，
          extra 非空时追加 `` | extra``；
        - 调用 ``self.logger(msg)``。

        Notes
        -----
        - 第 1 步即使不符合 every 也会打印（给首条进度反馈）；
        - total==0 时 n 若仍为 1 则 ``n % every == 0 or n == total or n == 1``
          仍成立，pct='?'，ETA 仍按 n 计算；
        - 间隔离散步长（如跳步）只在命中条件时输出，不会补打印中间值；
        - ``n_done`` 若小于 0 也会被接受，ETA 可能为负/异常但代码不拦截。
        """
        if n_done is None:
            self.done += 1
        else:
            self.done = int(n_done)
        n = self.done
        if not (n % self.every == 0 or n == self.total or n == 1):
            return
        el = time.perf_counter() - self.t0
        # 线性外推剩余耗时；n=0 时避免除零
        eta = el / n * (self.total - n) if n else 0.0
        pct = f"{n / self.total * 100:.0f}%" if self.total else "?"
        msg = (f"{self.label} {n}/{self.total} ({pct}) "
               f"已用 {el:.0f}s ETA {eta:.0f}s")
        if extra:
            msg += f" | {extra}"
        self.logger(msg)


def check_raw_data(conf_ids, baseline, ens_name, nt=72, n_peram_src=4,
                   verbose=True, logger=progress_log):
    """三类原始数据组态齐全度检查（test7/test8 泛化版）：

      eigensystem/{ens}/{conf_id}/          eigvecs_t{t:03d}_… × Nt
      perambulators/{ens}/light/{conf_id}/  perams.{cid}.{d}.{t}（d=0..3 × Nt）
      configurations/CLOVER/{ens}/          {ens}_cfg_{cid}.lime

    Args:
        conf_ids: 组态号列表。
        baseline: 数据源根目录。
        ens_name: 系综目录名（如 beta6.20_mu-0.2770_ms-0.2400_L24x72）。
        nt: 时间格点数（eigvecs/perams 数量基准）。
        n_peram_src: 传播子源数（perams.{cid}.{d}.{t} 的 d 范围）。
    Returns:
        (n_ok, bad_list)——bad_list 空才允许继续 makedata。

    目的
    ----
    在 makedata/蒸馏任务启动前逐组态检查三类原始数据（本征矢、传播子、
    ILDG 规范组态）是否齐全；用文件计数与路径存在性拦截明显缺失，尽早失败
    避免算到后段才发现缺文件。

    参数补充
    --------
    conf_ids : iterable[int|str]
        组态号序列；逐项按 ``str(cid)`` 构造路径/消息（但消息中 ``conf{cid}``
        原样格式化）。
    baseline : str or os.PathLike
        原始数据根目录，其下应有 ``eigensystem/``、``perambulators/``、
        ``configurations/CLOVER/`` 三个子树。
    ens_name : str
        系综目录名（嵌入 eigensystem/perambulators/configurations 路径与
        ``.lime`` 文件名前缀）。
    nt : int, optional
        时间片数（默认 72）；eigvecs 文件计数需 ≥nt，perams 需
        ≥n_peram_src*nt。
    n_peram_src : int, optional
        每个时间片的传播子源文件数（默认 4，对应 d=0..3）。
    verbose : bool, optional
        为 True（默认）时用 ``logger`` 输出最终通过/异常汇总摘要。
    logger : callable, optional
        单参日志回调，默认 ``progress_log``；同时传给 ProgressLog 做逐组态
        进度（每 10 个组态打印一次，以及第 1/最后）。

    返回
    ----
    tuple[int, list[str]]
        ``(n_ok, bad_list)``：``n_ok = len(conf_ids) - len(bad_list)``；
        ``bad_list`` 每条是一条异常描述（一个组态可能产生多条：本征矢、
        perams、lime 各一条），为空表示全部通过。

    异常
    ----
    - ``OSError``：``os.listdir``/目录 stat 因权限等异常（非“不存在”场景）
      向上传播；通常先 ``os.path.isdir`` 拦截；
    - ``TypeError``：conf_ids 不可迭代/logger 不可调用等。

    算法步骤
    --------
    1. 构造 ``ProgressLog(len(conf_ids), label="原始数据检查", every=10)``；
    2. 对每个 cid：
       a. eigensystem 目录 ``<baseline>/eigensystem/<ens>/<cid>`` 不存在 →
          append 缺失；存在则统计文件名以 ``eigvecs_t`` 开头的数量，<nt →
          append 不全；
       b. perambulators 目录 ``<baseline>/perambulators/<ens>/light/<cid>``
          不存在 → append；存在则统计以 ``perams.<cid>.`` 开头的文件数，
          < n_peram_src*nt → append 不全（消息含 d/t 范围）；
       c. 规范组态 ``<baseline>/configurations/CLOVER/<ens>/<ens>_cfg_<cid>.lime``
          非文件 → append 缺失；
       d. ``prog.step()``；
    3. ``n_ok = len(conf_ids) - len(bad)``；
    4. verbose 时输出汇总（全通过时附 ``✓``，否则提示详见 bad_list）；
    5. 返回 (n_ok, bad)。

    Notes
    -----
    - 只检查存在性与按前缀计数，不验证文件内容/大小/是否可读，也不检查
      eigvecs 的 Nev 或 perams 的 d/t 连续性（计数可能被额外同名文件虚高）；
    - 一个组态多个异常会产生多条 bad，因此 ``n_ok`` 并非严格“通过组态数”，
      应以 ``bad_list`` 为空作为准入判据；
    - ``conf_ids`` 可为空，此时循环不执行、``n_ok=0``、输出 ``0/0``；
    - 路径使用 ``os.path.join``，兼容 str/PathLike；不修改任何数据。
    """
    bad = []
    prog = ProgressLog(len(conf_ids), label="原始数据检查", every=10,
                       logger=logger)
    for cid in conf_ids:
        # 1) 本征矢目录及文件计数（以 eigvecs_t 开头）
        ed = os.path.join(baseline, 'eigensystem', ens_name, str(cid))
        if not os.path.isdir(ed):
            bad.append(f'conf{cid}: eigensystem 目录缺失 {ed}')
        else:
            n_eig = sum(1 for f in os.listdir(ed)
                        if f.startswith('eigvecs_t'))
            if n_eig < nt:
                bad.append(f'conf{cid}: eigvecs 不全 {n_eig}/{nt}')

        # 2) 传播子目录及 4×Nt 个 perams 片段计数
        pd_ = os.path.join(baseline, 'perambulators', ens_name,
                           'light', str(cid))
        if not os.path.isdir(pd_):
            bad.append(f'conf{cid}: perambulators 目录缺失 {pd_}')
        else:
            n_perm = sum(1 for f in os.listdir(pd_)
                         if f.startswith(f'perams.{cid}.'))
            if n_perm < n_peram_src * nt:
                bad.append(f'conf{cid}: perams 不全 {n_perm}/'
                           f'{n_peram_src * nt}（需 d=0..{n_peram_src - 1}'
                           f' × t=0..{nt - 1}）')

        # 3) CLOVER 规范组态 .lime 文件存在性
        cf = os.path.join(baseline, 'configurations', 'CLOVER', ens_name,
                          f'{ens_name}_cfg_{cid}.lime')
        if not os.path.isfile(cf):
            bad.append(f'conf{cid}: gauge 配置缺失 {cf}')
        prog.step()
    n_ok = len(conf_ids) - len(bad)
    if verbose:
        logger(f"原始数据检查完成: 通过 {n_ok}/{len(conf_ids)}，"
               f"异常 {len(bad)}"
               + ("（全部通过 ✓）" if not bad else "（详见 bad_list）"))
    return n_ok, bad


def check_input_arrays(data_root, spec, verbose=True,
                       logger=progress_log):
    """输入数组校验：存在性 + 形状 + 有限性（test7 check_input_data 泛化版）。

    Args:
        data_root: 数据根目录（每组态子目录 data/conf{cid} 风格由 spec 决定）。
        spec: 校验清单 dict：
            {
              'conf_ids': [...],
              'layout': callable(cid) -> 目录（默认 data_root/conf{cid}）,
              'items': [
                  {'name': 'corr_pp_P0_{cid}', 'ext': '.npy',
                   'shape': (72,), 'dataset': None},     # npy/h5 自动回退
                  {'name': 'ops_mu0_nu1_dz24_{cid}', 'ext': '.npz',
                   'shape': (24, 72), 'dataset': 'ops'},
                  {'name': 'corr_pp_P200_{cid}', 'ext': 'any',
                   'shape': (72,)},                      # any=.h5|.npy|.npz
              ],
            }
    Returns:
        (n_ok, bad_list)——按组态计（任一 item 异常即该组态记 bad）。

    目的
    ----
    在分析/复算运行前，对每组态的输入数组文件（h5/npy/npz）逐项检查是否存在、
    形状是否符合预期、浮点/复数数据是否全部有限（无 NaN/Inf），防止坏输入
    进入拟合/作图层导致难排查的数值错误。

    参数补充
    --------
    data_root : str or os.PathLike
        数据根目录；仅当 spec 未提供 ``layout`` 时用于默认
        ``<data_root>/conf<cid>`` 目录。
    spec : dict
        校验清单，必须含 ``'conf_ids'``（序列）与 ``'items'``（列表）；可选：
        - ``'layout'``：``callable(cid) -> str`` 组态目录函数；缺省
          ``lambda cid: os.path.join(data_root, f'conf{cid}')``；
        - 每个 item：``'name'`` 文件名模板（``str.format(cid=cid)``）、
          ``'ext'``（默认 ``'any'``，可 ``'.h5'/.npy/.npz'``）、
          ``'shape'``（期望 tuple 或 None 表示只查有限性）、
          ``'dataset'``（h5 dataset 名，默认 'data'；npz 选择键，缺省取首键）。
    verbose : bool, optional
        为 True 时用 ``logger`` 报汇总，并把前 20 条 bad 以 ``[BAD]`` 打印到
        stdout（其余注明省略），完成日志也走 logger。
    logger : callable, optional
        单参日志回调，默认 ``progress_log``；ProgressLog 每 10 组态/首末打印。

    返回
    -------
    tuple[int, list[str]]
        ``(n_ok, bad_list)``，``n_ok = len(conf_ids) - len(bad)``。注意若同一
        组态多个 item 失败，bad 会多条而 n_ok 会因此被多扣（可能负数），
        准入判断应以 bad_list 为空为准。

    异常
    ----
    结构性错误不经捕获直接抛出：
    - ``KeyError``：spec 缺少 ``conf_ids``/``items``，或 item 缺少 ``name``，
      或 npz 指定 dataset 不存在；
    - ``ValueError``：name 模板 format 字段错误、np.load 解析失败等（在
      try 块**外**的 spec 字段访问会直接抛出；item 内读取异常在 try 中被
      收集为 bad）；
    - 目录缺失/读取失败/形状或有限性异常都被 ``except Exception`` 捕获并
      追加 bad（含异常消息）。

    算法步骤
    --------
    1. 延迟 import ``load_tensor_h5``；读取 spec 的 conf_ids/layout/items；
    2. 定义 ``_read(path_no_ext, dataset)``：按 .h5→.npy→.npz 顺序回退加载，
       找不到抛 FileNotFoundError；
    3. 对每个 cid：
       a. d = layout(cid)；目录不存在 → append 缺失并 prog.step() 后 continue；
       b. 对每个 item：格式化 name 得 base；按 ext：
          - ``'any'``：依次探测 base+.h5/.npy/.npz，存在则 break，否则抛
            FileNotFoundError(base)；
          - 其他 ext：要求 base+ext 存在，否则抛 FileNotFoundError；
          然后按 ext 加载：
          - ``'.npy'``：np.load(base+'.npy')
          - ``'.npz'``：np.load；arr = z[ds] if ds else z[z.files[0]]
          - ``'.h5'``：load_tensor_h5(dataset=ds or 'data')，兼容返回 .get()
          - 其他（如 any 或未知标签）：调 ``_read(base, ds)`` 按 h5/npy/npz
            自动回退；
       c. 形状校验 ``want = it.get('shape')``：None 或 tuple(arr.shape)==
          tuple(want)；
       d. 有限性：仅当 ``arr.dtype.kind in 'fc'``（浮点/复数）时
          ``np.isfinite(np.asarray(arr)).all()``，否则 True；
       e. 任一不满足 append 含 shape/有限性中文说明；任何异常（读取、键、
          属性错误等）append ``异常 <消息>``；
       f. prog.step()；
    4. ``n_ok = len(conf_ids) - len(bad)``；
    5. verbose 时 logger 汇总 + 前 20 条 bad 打印；返回 (n_ok, bad)。

    Notes
    -----
    - 有限性检查使用全量 ``np.isfinite(...).all()``，对超大数组会临时分配
      布尔数组（本模块未分块）；h5 返回数组默认经 load_tensor_h5 为 numpy；
    - ``_read`` 内部对 h5 的 dataset 默认 'data'，对 npz 的 dataset 默认取
      第一个键；
    - ext='.npz' 分支未使用 ``_read`` 的存在性回退（直接 np.load base+'.npz'）；
    - ext='any' 在加载阶段走 else → `_read`，它按相同 h5→npy→npz 顺序回退；
    - ``n_ok`` 的偏差如上；请以 ``bad_list`` 判空。
    """
    from ..tools._io import load_tensor_h5

    conf_ids = spec['conf_ids']
    layout = spec.get('layout', lambda cid: os.path.join(data_root,
                                                         f'conf{cid}'))
    items = spec['items']

    def _read(path_no_ext, dataset):
        """按 .h5 → .npy → .npz 优先顺序读取数组（仅 .npz 需 dataset 键）。

        参数：path_no_ext 无扩展名基路径；dataset 指定 h5 dataset（缺省
        'data'）或 npz 键（缺省首键）。
        返回：numpy 数组（h5 返回若带 .get() 会被调用）。
        异常：三种扩展均不存在抛 FileNotFoundError(path_no_ext)。
        """
        h5p = path_no_ext + '.h5'
        if os.path.exists(h5p):
            arr = load_tensor_h5(h5p, dataset=dataset or 'data')
            return arr.get() if hasattr(arr, 'get') else np.asarray(arr)
        p = path_no_ext + '.npy'
        if os.path.exists(p):
            return np.load(p)
        p = path_no_ext + '.npz'
        if os.path.exists(p):
            z = np.load(p)
            return z[dataset] if dataset else z[z.files[0]]
        raise FileNotFoundError(path_no_ext)

    bad = []
    prog = ProgressLog(len(conf_ids), label="输入检查", every=10,
                       logger=logger)
    for cid in conf_ids:
        d = layout(cid)
        if not os.path.isdir(d):
            bad.append(f'conf{cid}: 目录缺失 {d}')
            prog.step()
            continue
        for it in items:
            fname = it['name'].format(cid=cid)
            base = os.path.join(d, fname)
            ext = it.get('ext', 'any')
            try:
                # 存在性检查：'any' 依次探测 h5/npy/npz，其余要求确切扩展名
                if ext == 'any':
                    for e in ('.h5', '.npy', '.npz'):
                        if os.path.exists(base + e):
                            break
                    else:
                        raise FileNotFoundError(base)
                elif not os.path.exists(base + ext):
                    raise FileNotFoundError(base + ext)
                ds = it.get('dataset')
                # 按扩展名加载（.h5 需 dataset 名；npz 缺省取第一个键）
                if ext == '.npy':
                    arr = np.load(base + '.npy')
                elif ext == '.npz':
                    z = np.load(base + '.npz')
                    arr = z[ds] if ds else z[z.files[0]]
                elif ext == '.h5':
                    a = load_tensor_h5(base + '.h5', dataset=ds or 'data')
                    arr = a.get() if hasattr(a, 'get') else np.asarray(a)
                else:
                    # ext='any'（或未知扩展名）走多格式回退读取
                    arr = _read(base, ds)
                want = it.get('shape')
                ok_shape = want is None or tuple(arr.shape) == tuple(want)
                # 仅浮点/复数检查有限性；整数/布尔/字符串视作有限
                ok_fin = (np.isfinite(np.asarray(arr)).all()
                          if getattr(arr.dtype, 'kind', '') in 'fc' else True)
                if not (ok_shape and ok_fin):
                    bad.append(f'conf{cid}: {fname} shape={arr.shape}'
                               f"（需 {want}）有限={ok_fin}")
            except Exception as e:      # noqa: BLE001——校验层收集一切异常
                bad.append(f'conf{cid}: {fname} 异常 {e}')
        prog.step()
    n_ok = len(conf_ids) - len(bad)
    if verbose:
        logger(f"输入检查完成: 通过 {n_ok}/{len(conf_ids)} 条目级异常 "
               f"{len(bad)}")
        # 仅直接打印前 20 条明细，避免长列表刷屏（其余汇总省略）
        for b in bad[:20]:
            print(f"  [BAD] {b}", flush=True)
        if len(bad) > 20:
            print(f"  ... 其余 {len(bad) - 20} 条异常略", flush=True)
    return n_ok, bad


# ═══════════════════════════════════════════════════════════════════
# 模板组合式存在性+大小一致性守卫（整合 lqcddb io/write_date.py）
# ═══════════════════════════════════════════════════════════════════

def check_files_existence(path_templates, **kwargs):
    """检查占位符替换后所有模板文件的存在性与大小一致性
    （照抄 lqcddb io/write_date.check_files_existence）。

    以第一个全存在组合的各文件大小为基准，后续同种文件大小不一致者
    记为 corrupted（存储错误），与 missing 一并归入缺失返回。

    Args:
        path_templates: 含 '<name>' 占位符的路径模板列表，
            如 ['<exp>/<run>/file']。
        **kwargs: 占位符名 → 取值列表（求笛卡尔积）。
    Returns:
        (existing, bad)：existing 为正常组合列表（单占位符时直接存取值，
        多占位符时存 dict）；bad = missing + corrupted。

    目的
    ----
    对成组的模板文件（如多个检查点/产物由同一套占位符展开）做“笛卡尔积
    全存在 + 同模板文件大小一致”校验，用于快速判定归档数据是否完整且未被
    截断（lqcddb io/write_date 逻辑）。

    参数
    ----
    path_templates : list[str]
        路径模板列表，占位符写作 ``<name>``，如
        ``['<exp>/<run>/file1', '<exp>/<run>/file2']``；按字符串 ``replace``
        替换所有占位符。
    **kwargs : mapping[str, iterable]
        每个占位符名对应一个取值序列；函数对值列表求
        ``itertools.product`` 笛卡尔积。至少提供一个占位符参数，否则抛
        ``ValueError``。

    返回
    -------
    tuple[list, list]
        ``(existing, bad)``：
        - ``existing``：所有模板文件均存在且大小与基准一致（首个全存在组合）
          的组合列表；单占位符时为原始值对象（``values[0]``），多占位符时
          为 ``{name: value}`` dict；
        - ``bad``：``missing + corrupted``，缺失组合在前、大小不一致组合在
          后（各自保持 product 遍历顺序）。

    异常
    ----
    - ``ValueError``：未提供任何关键字占位符参数；
    - ``KeyError``：多占位符时 ``combo[p]`` 缺失（正常不会发生，keys 来自
      kwargs）；
    - ``OSError``：``os.path.getsize`` 对已存在文件失败（并发删除/权限）；
    - 非字符串模板在 ``fp.replace`` 处抛 AttributeError。

    算法步骤
    --------
    1. 取出占位符名列表与对应取值列表（保持 kwargs 插入顺序）；
    2. 遍历 ``itertools.product(*value_lists)``：
       a. 构造 combo（单占位符裸值；多占位符 dict）；
       b. ``_resolve_paths(combo)``：把模板中 ``<p>`` 逐一替换为 ``str(v)``
          得到全部目标路径；
       c. 只要存在任一不存在的路径 → ``missing.append(combo)`` 并跳过；
       d. 若尚未建立 ``reference_sizes``：以本组合各文件 ``getsize`` 列表作为
          基准并 ``existing.append(combo)``；
       e. 否则逐文件比较大小与基准（按模板顺序索引）：全部相等 →
          ``existing.append(combo)``，任一不同 → ``corrupted.append(combo)``；
    3. 用 print 输出 existing/corrupted/missing 三行统计与列表；
    4. 返回 ``(existing, missing + corrupted)``。

    Notes
    -----
    - 基准大小来自遍历顺序中**第一个全部文件存在的组合**；如果第一个存在的
      组合本身被截断，后续正常大小的组合会被误判为 corrupted；
    - 只比较文件大小，不校验内容/哈希；同一模板不同组合大小不同即视为异常；
    - 输出直接 print 到 stdout，不走 logger；
    - ``path_templates`` 为空时每个组合 paths=[]，``all([])`` 为 True，首个
      组合 reference_sizes=[]，后续也全部 existing（都视为正常）；不会报错；
    - 占位符名若互为前缀（如 ``<a>`` 与 ``<ab>``），替换顺序可能影响结果
      （简单 str.replace），调用方命名应避免歧义；
    - 组合中的值可为任意对象，existing 保留原值，路径替换使用 str(v)。
    """
    import itertools

    if not kwargs:
        raise ValueError("至少需要提供一个占位符参数，例如 run_id=[...]")

    placeholders = list(kwargs.keys())
    value_lists = [kwargs[p] for p in placeholders]

    existing, missing, corrupted = [], [], []

    def _resolve_paths(combo):
        """把 combo 中的占位符值替换进所有路径模板。

        参数：combo 为单占位符时的裸值，或多占位符时的 dict。
        返回：list[str] 各模板展开后的路径（保持模板顺序）。
        异常：模板非 str/值不可 str 时抛异常。
        """
        if len(placeholders) == 1:
            mapping = {f"<{p}>": str(combo) for p in placeholders}
        else:
            mapping = {f"<{p}>": str(combo[p]) for p in placeholders}
        paths = []
        for template in path_templates:
            fp = template
            for tag, val in mapping.items():
                fp = fp.replace(tag, val)
            paths.append(fp)
        return paths

    def _make_combo(values):
        """把 product 产出的值元组包装成对外暴露的组合表示。

        参数：values 为当前组合各占位符取值 tuple。
        返回：单占位符时返回 values[0] 裸值；多占位符时返回 dict。
        Notes：保持参考 lqcddb 对单占位符组合的裸值语义。
        """
        if len(placeholders) == 1:
            return values[0]
        return dict(zip(placeholders, values))

    reference_sizes = []
    for values in itertools.product(*value_lists):
        combo = _make_combo(values)
        paths = _resolve_paths(combo)

        # 任一模板文件不存在即归入 missing
        if not all(os.path.exists(fp) for fp in paths):
            missing.append(combo)
            continue

        if not reference_sizes:
            # 首个全存在组合作为各文件大小基准
            reference_sizes = [os.path.getsize(fp) for fp in paths]
            existing.append(combo)
        else:
            if all(os.path.getsize(fp) == reference_sizes[i]
                   for i, fp in enumerate(paths)):
                existing.append(combo)
            else:
                corrupted.append(combo)

    print(f"文件正常且存在 (len={len(existing)}): {existing}")
    print(f"文件异常但存在 (len={len(corrupted)}): {corrupted}")
    print(f"文件不存在 (len={len(missing)}): {missing}")
    return existing, missing + corrupted
