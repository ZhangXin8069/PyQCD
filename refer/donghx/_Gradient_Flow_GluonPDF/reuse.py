"""Reuse one sink's H and pack both line orientations from positive J."""
from functools import lru_cache
from pathlib import Path

from cuda_contractions import Insertion, spectator_matrix


def vertices(xp, basis, gauge, second, product, nz):
    """Build one positive transport per right time and displacement.

    The complex64 local vertex follows the original ordered multiplication.
    Nonzero displacement uses the complex128 gauge transport as in production.
    """
    nt, nv = len(basis), basis[0].shape[0]
    result = xp.empty((nt, nt, nz, nv, nv), dtype=xp.complex64)
    flat = [b.reshape(nv, -1) for b in basis]
    left = [b.conj() for b in flat]
    link = gauge[2]
    wilson = xp.broadcast_to(xp.eye(3, dtype=gauge.dtype), (*link.shape[:3], 3, 3)).copy()
    for z in range(nz):
        if z:
            wilson = wilson @ xp.roll(link, 1-z, axis=0)
        for ib, right in enumerate(basis):
            transported = (xp.einsum("zyxcd,nzyxd->nzyxc", wilson, xp.roll(right, -z, axis=1),
                                     optimize=True).reshape(nv, -1) if z else flat[ib])
            for ia, bra in enumerate(left):
                block = bra @ transported.T
                # Production first stores the local GEMM in a complex128 array.
                weight = second if ia == ib else product
                result[ia, ib, z] = block.astype(xp.complex128, copy=False) * weight
        if z in (0, 5, 10, 15, nz-1):
            print("COMPACT_J_DISPLACEMENT", z, flush=True)
    return result


def expand_j(xp, positive):
    negative = positive.transpose(1, 0, 2, 4, 3).conj()
    negative[:, :, 0] = positive[:, :, 0]
    return xp.stack((negative, positive), axis=2)


def pack_compact(xp, positive, ib, packed):
    nt, _, nz, nv, _ = positive.shape
    if xp.__name__ == "numpy":
        packed[...] = expand_j(xp, positive)[:, ib].transpose(0, 3, 1, 2, 4).reshape(packed.shape)
    else:
        kernel = compact_kernel(xp)
        kernel(((packed.size + 255)//256,), (256,), (
            positive, packed, xp.int64(packed.size), xp.int32(nt), xp.int32(ib),
            xp.int32(nv), xp.int32(nz)))


@lru_cache(maxsize=1)
def compact_kernel(xp):
    return xp.RawModule(code=Path(__file__).with_name("pack_positive.cu").read_text()).get_function("pack_positive")


def sink_h(xp, sequential, j, compact):
    if compact:
        nt, _, nz, nv, _ = j.shape
        _, a, m, ne, _ = sequential.shape
        left = xp.ascontiguousarray(sequential.transpose(2, 1, 3, 0, 4)).reshape(m*a*ne, nt*nv)
        right = xp.empty((nt*nv, 2*nz*nv), xp.complex128)

        def contract(ib):
            pack_compact(xp, j, ib, right)
            return left @ right
    else:
        insertion = Insertion(xp, sequential, j)
        nt, _, _, nz, nv, _ = j.shape
        m, a, ne = insertion.spin_shape
        contract = insertion.h_matrix
    out = xp.empty((nt, 2*nz*m*a*ne, nv), dtype=xp.complex128)
    for ib in range(nt):
        out[ib] = contract(ib).reshape(m*a*ne, 2*nz, nv).transpose(1, 0, 2).reshape(out.shape[1:])
    return out


def c3_from_h(h, b, p, vvs, vvr, g, q, con, nz):
    xp = con.xp
    a, k, ne, nell = p.shape
    m, o = 4, b.shape[1]
    # Do not overlap the large Wick workspaces with the two bridge layouts.
    spectator = spectator_matrix(p, vvs, vvr, g, q, con)
    if xp.__name__ == "cupy":
        xp.get_default_memory_pool().free_all_blocks()
    source = xp.ascontiguousarray(b.transpose(0, 3, 1, 2, 4), dtype=xp.complex128)
    accumulated = xp.empty((h.shape[1], o*k*nell), xp.complex128)
    if xp.__name__ == "cupy":
        from cupy.cublas import gemm
    for ib, rhs in enumerate(source):
        rhs = rhs.reshape(h.shape[2], -1)
        if xp.__name__ == "cupy":
            gemm("N", "N", h[ib], rhs, out=accumulated, beta=float(ib != 0))
        elif ib == 0:
            accumulated[...] = h[ib] @ rhs
        else:
            accumulated += h[ib] @ rhs
    bridge = xp.ascontiguousarray(
        accumulated.reshape(2, nz, m, a, ne, o, k, nell).transpose(0, 1, 2, 5, 3, 4, 6, 7))
    del accumulated, source, rhs
    values = (bridge.reshape(2*nz*m*o, -1) @ spectator.T).reshape(2, nz, m, o, 6, q.shape[0], len(vvs))
    return values.transpose(4, 0, 5, 6, 1, 2, 3)
