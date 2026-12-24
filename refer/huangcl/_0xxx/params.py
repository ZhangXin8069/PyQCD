"""ratio 计算与画图参数.

PARAMS[conf_short][p] 记录:
    z_turn: ratio 转折点.
    dt_list: ratio 画图使用的 tsep 列表.
"""

# para: [conf_short], [p]
PARAMS = {
    "c24p29": {
        0: {"z_turn": 0, "dt_list": list((8, 17))},
        2: {"z_turn": 10, "dt_list": list(range(5, 10))},
        3: {"z_turn": 7, "dt_list": list(range(5, 10))},
        4: {"z_turn": 8, "dt_list": list(range(3, 8))},
    },
    "c32p29": {
        0: {"z_turn": 5, "dt_list": list(range(5, 10))},
        2: {"z_turn": 6, "dt_list": list(range(5, 10))},
        3: {"z_turn": 9, "dt_list": list(range(5, 10))},
        4: {"z_turn": 9, "dt_list": list(range(0, 4))},
    },
    "e32p29": {
        0: {"z_turn": 0, "dt_list": list(range(5, 10))},
        2: {"z_turn": 10, "dt_list": list(range(5, 10))},
        3: {"z_turn": 11, "dt_list": list(range(5, 10))},
        4: {"z_turn": 10, "dt_list": list(range(5, 10))},
    },
    "f32p30": {
        0: {"z_turn": 6, "dt_list": list(range(5, 10))},
        2: {"z_turn": 11, "dt_list": list(range(5, 10))},
        3: {"z_turn": 11, "dt_list": list(range(5, 10))},
        4: {"z_turn": 10, "dt_list": list(range(7, 13))},
    },
    "h48p32": {
        0: {"z_turn": 3, "dt_list": list(range(5, 10))},
        2: {"z_turn": 11, "dt_list": list(range(5, 10))},
        3: {"z_turn": 11, "dt_list": list(range(9, 19))},
        4: {"z_turn": 11, "dt_list": list(range(9, 19))},
    },
}
