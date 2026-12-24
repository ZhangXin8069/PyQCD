def reorder_bi(data, kind, exact, N_extract):
    """返回重排副本。C24P29 的 exact=50，F32P30 的 exact=100。
    原始 BI 每组有 20 个矢量。N_extract 为每组的子块大小列表，
    例如 [10, 10, 10, 10, 10]，这两套数据也可直接传 10。
    """
    from numbers import Integral

    if kind == "vector":
        axes = (-5,) if data.ndim >= 5 else (0,)  # (..., Nev, Nz, Ny, Nx, Nc)
    elif kind == "peram":
        axes = (-2, -1)  # sink, source
    elif kind == "gen":
        axes = (-1,)     # source
    else:
        raise ValueError("kind 必须是 'vector'、'peram' 或 'gen'")

    if isinstance(N_extract, Integral):
        N_extract = [N_extract] * 5
    if not isinstance(exact, Integral) or exact < 0 or len(N_extract) == 0:
        raise ValueError("exact 必须是非负整数，N_extract 不能为空")

    first, rest = [], []
    stop = exact
    for width in N_extract:
        if not isinstance(width, Integral) or width <= 0 or 20 % width:
            raise ValueError("每组的 N_extract 必须是 20 的正整数因子")
        for start in range(stop, stop + 20, width):
            first.append(start)
            rest.extend(range(start + 1, start + width))
        stop += 20

    if data.ndim < len(axes) or any(data.shape[axis] < stop for axis in axes):
        raise ValueError("本征矢轴未包含完整的 BI 区间")

    order = first + rest
    out = data.copy()
    for axis in axes:
        view = out.swapaxes(0, axis)
        view[exact:stop] = view[order]
    return out
