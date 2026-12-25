"""运行环境快照（整合蒸馏回归入口的 dump_env 约定）。

记录时间/主机/Python/关键包版本/xelatex/git 状态/GPU 信息/命令行，
供长跑产物自证可复现环境。纯标准库 + 可选探测，任何缺失项记 None/'n/a'。

中文说明（模块级）
------------------
1. 模块定位
   本模块提供 ``dump_env(path, root=None, extra_packages=...)``，把一次运行的
   环境信息写为 JSON 快照（env.json），用于蒸馏回归/全量管线等长跑产物的
   环境自证与复现排查。它只采集元信息，不做计算、不修改任何配置、不依赖
   numpy/h5py 等重型包（仅用标准库 + 可选包版本探测）。

2. 背景与算法/约定
   - 采集字段：``time``（``YYYY-MM-DD HH:MM:SS`` 本地时间）、``hostname``、
     ``python`` 版本、``extra_packages`` 中每个包的 ``__version__``（默认
     numpy/scipy/matplotlib/cupy/lsqfit/gvar；导入失败记 ``None``）、
     ``xelatex`` 可执行路径（``shutil.which``）、git 信息（``git_branch``、
     ``git_head``：用 ``subprocess.run(['git','-C',root,...])`` 查询，失败
     保留 ``'n/a'``）、``cmdline``（``sys.argv`` 空格拼接）、``gpu``
     （``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader``
     成功且 returncode=0 时取 stdout.strip()，否则 ``'n/a'``）。
   - 输出格式：JSON，``indent=2``、默认 ``ensure_ascii=True``；父目录不存在
     时自动 ``os.makedirs``。
   - 失败策略：每一步都 best-effort；缺失/异常不抛错而记 ``None`` 或 ``'n/a'``；
     但 JSON 写文件本身的 IO 异常会向上传播。

3. 主要公开 API 一览
   - ``dump_env(path, root=None, extra_packages=('numpy','scipy',
     'matplotlib','cupy','lsqfit','gvar')) -> dict``：采集并写 JSON 快照，
     返回写出的 info 字典。

4. 数据流 / 上下游
   上游：OS/平台信息、git 仓库、nvidia-smi、已安装 Python 包；
   下游：调用方将返回 dict 合并进报告/汇总（如 ``pyqcd.pipeline._steps``
   的 ``env`` 步写 ``<run_dir>/env.json`` 并补充 conf_ids/precision 等字段；
   ``pyqcd.testing.regression.distillation`` 亦消费）；不读取业务数据。

5. 最小使用示例
   ::

       from pyqcd.tools import dump_env
       info = dump_env('/tmp/run/env.json', root='/path/to/repo')
       print(info['python'], info['git_branch'], info['gpu'])

6. 注意事项与边界
   - ``root`` 缺省为当前工作目录；若不在 git 仓库内，git 字段为 ``'n/a'``。
   - 探测包版本会真正 import 每个包（可能较慢/触发 GPU 初始化，如 cupy），
     高频调用场景应只在运行开始/结束时执行一次。
   - ``nvidia-smi`` 依赖 PATH 与驱动，缺失/失败记 ``'n/a'``；不设置超时
     （极端驱动挂起时可能阻塞，环境快照通常只在启动/结束执行一次）。
   - ``time`` 用本地时区且不含时区偏移；跨时区比较请结合主机信息。
   - ``path`` 为空目录名时 ``os.path.dirname(path)`` 为空串，代码用条件
     ``if parent:`` 避免 ``makedirs('')`` 报错。
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime


def dump_env(path, root=None, extra_packages=('numpy', 'scipy',
                                               'matplotlib', 'cupy',
                                               'lsqfit', 'gvar')):
    """写环境快照 JSON 并返回 info dict（照抄 test0/main.py dump_env）。

    Args:
        path: 输出 JSON 路径（目录不存在则创建）。
        root: git 仓库根（None 时用当前工作目录）。
        extra_packages: 额外探测版本的包名列表。
    Returns:
        info dict。

    目的
    ----
    采集当前运行环境的关键指纹（时间、主机、Python、关键包版本、xelatex、
    git 分支/最新提交、GPU 型号显存、命令行），写入 JSON 文件供长跑结果追溯
    与复现审计。

    参数
    ----
    path : str or os.PathLike
        输出 JSON 文件路径；父目录不存在会自动创建（``exist_ok=True``）。
        传入空父路径（如 ``'env.json'``）时不会尝试创建空目录。
    root : str or os.PathLike or None, optional
        git 仓库工作目录；``None`` 时用 ``os.getcwd()``。git 命令通过
        ``git -C <root> ...`` 执行，不切换进程 cwd。
    extra_packages : iterable[str], optional
        需要探测 ``__version__`` 的模块名列表，默认
        ``('numpy','scipy','matplotlib','cupy','lsqfit','gvar')``。模块导入
        失败时字段值为 ``None``，不中断流程。

    返回
    -------
    dict
        写出的环境信息字典，键至少包含：
        - ``time``：本地时间字符串 ``YYYY-MM-DD HH:MM:SS``；
        - ``hostname``：``platform.node()``；
        - ``python``：``platform.python_version()``；
        - ``<pkg>``：``extra_packages`` 各包的 ``__version__`` 或 ``None``；
        - ``xelatex``：``shutil.which('xelatex')``（未安装为 ``None``）；
        - ``git_branch`` / ``git_head``：分支名与最近提交 oneline，失败 ``'n/a'``；
        - ``cmdline``：``' '.join(sys.argv)``；
        - ``gpu``：``nvidia-smi`` 第一行/多行输出字符串，失败 ``'n/a'``。

    异常
    ----
    - ``OSError``：父目录创建失败或 ``open(path,'w')``/``json.dump`` 写失败；
      这些 IO 错误不被捕获，直接向上传播以便调用方感知落盘失败。
    - 除上述 IO 外，git/包版本/xelatex/nvidia-smi 探测均内部捕获异常降级。

    关键步骤
    --------
    1. ``root = root or os.getcwd()``；
    2. 执行两条 git 命令获取分支名与 HEAD oneline，异常或空输出回退 ``'n/a'``；
    3. 定义 ``_ver(m)`` 通过 ``importlib.import_module`` 取 ``__version__``，
       失败返回 ``None``；
    4. 组装基础 info 字典（time/hostname/python/包版本/xelatex/git/cmdline）；
    5. 调用 ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader``，
       returncode==0 用 ``stdout.strip()`` 否则 ``'n/a'``；进程启动失败也置
       ``'n/a'``；
    6. 创建父目录（若非空）、以 ``indent=2`` 写 JSON 并返回 info。

    Notes
    -----
    - 本函数会真实 import 可选包（可能触发 torch/cupy 等初始化开销）；
    - 不含超时参数：git/nvidia-smi 在异常环境下可能较慢；
    - ``cmdline`` 是空格拼接，参数含空格时不分隔（仅作展示用途）；
    - 子进程输出捕获为文本（``text=True``），调用环境需有 UTF-8 可解码输出。
    """
    root = root or os.getcwd()
    git_branch = git_head = 'n/a'
    try:
        # 查询当前分支名；空输出（detached 以外异常情况）回退 'n/a'
        git_branch = subprocess.run(
            ['git', '-C', root, 'rev-parse', '--abbrev-ref', 'HEAD'],
            capture_output=True, text=True).stdout.strip() or 'n/a'
        # 最近一次提交的简短摘要
        git_head = subprocess.run(
            ['git', '-C', root, 'log', '-1', '--oneline'],
            capture_output=True, text=True).stdout.strip() or 'n/a'
    except Exception:
        pass

    import importlib

    def _ver(m):
        """Best-effort 读取模块 __version__（失败返回 None）。"""
        try:
            return importlib.import_module(m).__version__
        except Exception:
            return None

    info = {
        'time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'hostname': platform.node(),
        'python': platform.python_version(),
        **{m: _ver(m) for m in extra_packages},
        'xelatex': shutil.which('xelatex'),
        'git_branch': git_branch,
        'git_head': git_head,
        'cmdline': ' '.join(sys.argv),
    }
    try:
        # GPU 名称与总显存（nvidia-smi 原生查法）；失败保留 'n/a'
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total',
             '--format=csv,noheader'], capture_output=True, text=True)
        info['gpu'] = out.stdout.strip() if out.returncode == 0 else 'n/a'
    except Exception:
        info['gpu'] = 'n/a'

    # 仅在父目录非空时创建，避免对当前目录写 'env.json' 时 makedirs('') 报错。
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(info, f, indent=2)
    return info
