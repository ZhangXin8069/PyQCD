"""z=0 ratio 拟合和画图参数.

Z0_PARAMS[conf_short][p] 记录:
    fit_dt: z=0 ratio 拟合的 dt 总窗口, 端点均包含.
    plot_dt: z=0 ratio 画图使用的 tsep 区间, 记作 (t_start, t_end).
    nex: z=0 ratio 拟合使用的 nex 列表.

z=0 不做 FH 拟合, FH 的 nex 和拟合区间见 fit_ranges.py.
"""

# para: [conf_short], [p]
Z0_PARAMS = {
    "c24p29": {
        0: {"fit_dt": (9, 18), "plot_dt": (7, 19), "nex": [2, 3]},
        2: {"fit_dt": (9, 14), "plot_dt": (7, 15), "nex": [2, 3]},
        3: {"fit_dt": (7, 11), "plot_dt": (5, 12), "nex": [2, 3]},
        4: {"fit_dt": (6, 9), "plot_dt": (4, 10), "nex": [2, 3]},
    },
    "c32p29": {
        0: {"fit_dt": (8, 19), "plot_dt": (6, 19), "nex": [2, 3]},
        2: {"fit_dt": (7, 17), "plot_dt": (5, 18), "nex": [2, 3]},
        3: {"fit_dt": (7, 12), "plot_dt": (5, 13), "nex": [2, 3]},
        4: {"fit_dt": (7, 11), "plot_dt": (5, 12), "nex": [2, 3]},
    },
    "e32p29": {
        0: {"fit_dt": (8, 19), "plot_dt": (6, 19), "nex": [2, 3]},
        2: {"fit_dt": (7, 19), "plot_dt": (5, 19), "nex": [2, 3]},
        3: {"fit_dt": (9, 12), "plot_dt": (7, 13), "nex": [2, 3]},
        4: {"fit_dt": (7, 10), "plot_dt": (5, 11), "nex": [2, 3]},
    },
    "f32p30": {
        0: {"fit_dt": (8, 19), "plot_dt": (6, 19), "nex": [2, 3]},
        2: {"fit_dt": (8, 17), "plot_dt": (6, 18), "nex": [2, 3]},
        3: {"fit_dt": (7, 13), "plot_dt": (5, 14), "nex": [2, 3]},
        4: {"fit_dt": (7, 11), "plot_dt": (5, 12), "nex": [2, 3]},
    },
    "h48p32": {
        0: {"fit_dt": (7, 19), "plot_dt": (5, 19), "nex": [2, 3]},
        2: {"fit_dt": (9, 19), "plot_dt": (7, 19), "nex": [2, 3]},
        3: {"fit_dt": (9, 19), "plot_dt": (7, 19), "nex": [2, 3]},
        4: {"fit_dt": (9, 13), "plot_dt": (7, 14), "nex": [2, 3]},
    },
}
