"""正式分析使用的组态和动量参数."""

FH_PARAMS = {
    "c32p29": {
        0: {
            "z_turn": 6,
            "nex": 3,
            "fit_range": [11, 15],
            "z0_nex": 4,
            "z0_fit_range": [11, 14],
        },
        2: {
            "z_turn": 7,
            "nex": 1,
            "fit_range": [7, 10],
            "z0_nex": 1,
            "z0_fit_range": [7, 11],
        },
        3: {
            "z_turn": 7,
            "nex": 0,
            "fit_range": [5, 9],
            "z0_nex": 1,
            "z0_fit_range": [7, 10],
        },
        4: {
            "z_turn": 8,
            "nex": 1,
            "fit_range": [7, 10],
            "z0_nex": 1,
            "z0_fit_range": [7, 11],
        },
    },
    "e32p29": {
        0: {
            "z_turn": 6,
            "nex": 4,
            "fit_range": [10, 13],
            "z0_nex": 1,
            "z0_fit_range": [8, 11],
        },
        2: {
            "z_turn": 6,
            "nex": 1,
            "fit_range": [7, 10],
            "z0_nex": 1,
            "z0_fit_range": [8, 11],
        },
        3: {
            "z_turn": 6,
            "nex": 1,
            "fit_range": [5, 8],
            "z0_nex": 1,
            "z0_fit_range": [7, 9],
        },
        4: {
            "z_turn": 6,
            "nex": 1,
            "fit_range": [6, 8],
            "z0_nex": 0,
            "z0_fit_range": [6, 8],
        },
    },
    "f32p30": {
        0: {
            "z_turn": 4,
            "nex": 4,
            "fit_range": [11, 14],
            "z0_nex": 0,
            "z0_fit_range": [10, 14],
        },
        2: {
            "z_turn": 7,
            "nex": 1,
            "fit_range": [7, 10],
            "z0_nex": 0,
            "z0_fit_range": [9, 12],
        },
        3: {
            "z_turn": 7,
            "nex": 1,
            "fit_range": [6, 8],
            "z0_nex": 0,
            "z0_fit_range": [8, 10],
        },
        4: {
            "z_turn": 7,
            "nex": 1,
            "fit_range": [5, 7],
            "z0_nex": 0,
            "z0_fit_range": [7, 9],
        },
    },
    "h48p32": {
        0: {
            "z_turn": 4,
            "nex": 4,
            "fit_range": [12, 15],
            "z0_nex": 1,
            "z0_fit_range": [9, 13],
        },
        2: {
            "z_turn": 7,
            "nex": 2,
            "fit_range": [10, 13],
            "z0_nex": 1,
            "z0_fit_range": [14, 17],
        },
        3: {
            "z_turn": 7,
            "nex": 2,
            "fit_range": [9, 12],
            "z0_nex": 1,
            "z0_fit_range": [13, 15],
        },
        4: {
            "z_turn": 7,
            "nex": 2,
            "fit_range": [9, 12],
            "z0_nex": 1,
            "z0_fit_range": [10, 13],
        },
    },
}

FH_MOM_PARAMS = {
    conf_short: {
        mom: {
            "z_turn": params["z_turn"],
            "max_nex": max(params["nex"], params["z0_nex"]),
        }
        for mom, params in mom_params.items()
    }
    for conf_short, mom_params in FH_PARAMS.items()
}

HBP_PARAMS = {
    conf_short: [[mom, params["z_turn"]] for mom, params in mom_params.items()]
    for conf_short, mom_params in FH_PARAMS.items()
}
