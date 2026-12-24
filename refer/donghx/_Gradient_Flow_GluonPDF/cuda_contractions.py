"""Complex128 cuBLAS contractions for the production C2 and six C3 Wick terms."""
from functools import lru_cache
from math import prod
from pathlib import Path

import opt_einsum as oe

from spin2_contractions import SPECS, external_perambulators, parity_basis, reduced_projectors


@lru_cache(maxsize=None)
def binary_plan(equation, shapes):
    # opt_einsum is used as a shape-only planner, never to execute a contraction.
    _, info = oe.contract_path(equation, *shapes, shapes=True, optimize="dp")
    return tuple((indices, subscripts) for indices, _, subscripts, _, _ in info.contraction_list)


def pair_gemm(xp, equation, left, right):
    inputs, output = equation.split("->")
    la, lb = inputs.split(",")
    batch = "".join(c for c in output if c in la and c in lb)
    common = "".join(c for c in la if c in lb and c not in output)
    rows = "".join(c for c in output if c in la and c not in lb)
    cols = "".join(c for c in output if c in lb and c not in la)

    def pack(value, old, new):
        summed = tuple(i for i, c in enumerate(old) if c not in new)
        if summed:
            value = value.sum(axis=summed)
            old = "".join(c for c in old if c in new)
        dims = dict(zip(old, value.shape))
        return value.transpose(tuple(old.index(c) for c in new)), dims

    left, ld = pack(left, la, batch + rows + common)
    right, rd = pack(right, lb, batch + common + cols)
    row_shape = tuple(ld[c] for c in rows)
    col_shape = tuple(rd[c] for c in cols)
    k = prod(ld[c] for c in common)
    if any(ld[c] != rd[c] for c in common):
        raise ValueError(f"Incompatible contracted extents in {equation}")
    a = left.reshape(*(ld[c] for c in batch), prod(row_shape), k)
    b = right.reshape(*(rd[c] for c in batch), k, prod(col_shape))
    result = a @ b
    shape = result.shape[:-2] + row_shape + col_shape
    layout = batch + rows + cols
    return result.reshape(shape).transpose(tuple(layout.index(c) for c in output))


class GemmContractor:
    def __init__(self, xp, *, cache=True):
        self.xp = xp
        self.plan = binary_plan if cache else binary_plan.__wrapped__
        self.plans = {}

    def __call__(self, equation, *operands):
        key = equation, tuple(a.shape for a in operands)
        if key not in self.plans:
            self.plans[key] = self.plan(*key)
        arrays = list(operands)
        for indices, subscripts in self.plans[key]:
            args = [arrays.pop(i) for i in indices]
            if len(args) == 1:
                arrays.append(self.xp.einsum(subscripts, args[0]))
            else:
                arrays.append(pair_gemm(self.xp, subscripts, *args))
        return arrays[0]


def c2_reusing_spin(p, vvs, vvr, g, q, con):
    basis = parity_basis(con.xp)
    left, right, both = external_perambulators(p, basis, con)
    q2 = reduced_projectors(q, basis, con)
    # Keep the spin transforms outside the momentum loop.
    gl = con("mo,rmbn->orbn", g, left)
    gr = con("ce,csdh->esdh", g, right)
    gp = con("ce,eofp->cofp", g, p)
    pg = con("mo,cmdn->ocdn", g, p)
    return con.xp.concatenate([
        con("orbn,esdh,eofp,Mbdf,Mnph,Psr->PM", gl, gr, p, vs, vr, q2)
        - con("cofp,ocdn,rsbh,Mbdf,Mnph,Psr->PM", gp, pg, both, vs, vr, q2)
        for vs, vr in zip(vvs, vvr)
    ], axis=1)


class Insertion:
    """Pack the sequential leg once and stream one original right time at a time."""
    def __init__(self, xp, sequential, vertices):
        self.xp = xp
        self.vertices = xp.ascontiguousarray(vertices)
        nt, a, m, b, n = sequential.shape
        self.spin_shape = (m, a, b)
        self.signs, self.nz, self.nv = vertices.shape[2], vertices.shape[3], vertices.shape[-1]
        self.left = xp.ascontiguousarray(sequential.transpose(2, 1, 3, 0, 4)).reshape(m*a*b, nt*n)
        assert self.left.dtype == xp.complex128
        self.right = xp.empty((nt*n, self.signs*self.nz*self.nv), dtype=xp.complex128)
        self.pack = None
        if xp.__name__ == "cupy":
            source = Path(__file__).with_name("pack_j.cu").read_text()
            self.pack = xp.RawModule(code=source).get_function("pack_j")

    def h_matrix(self, ib):
        if self.pack is None:
            self.right[...] = self.vertices[:, ib].transpose(0, 3, 1, 2, 4).reshape(self.right.shape)
        else:
            xp = self.xp
            nt, _, _, _, nv_left, nv_right = self.vertices.shape
            assert self.vertices.dtype == xp.complex64
            count = self.right.size
            self.pack(((count + 255)//256,), (256,), (
                self.vertices, self.right, xp.int64(count), xp.int32(nt), xp.int32(ib),
                xp.int32(nv_left), xp.int32(nv_right), xp.int32(self.right.shape[1])))
        return self.left @ self.right

    def h(self, ib):
        m, a, b = self.spin_shape
        return self.h_matrix(ib).reshape(m, a, b, self.signs, self.nz, self.nv).transpose(3, 4, 5, 1, 0, 2)[None]

    def sum_with_source(self, b):
        """Sum H(S,L,p,a,m,b) B(o,k,p,l) over p and every original right time."""
        xp = self.xp
        m, a, ne = self.spin_shape
        _, o, k, nv, ell = b.shape
        rows = self.signs*self.nz*m*a*ne
        out = xp.empty((rows, o*k*ell), dtype=xp.complex128)
        source = xp.ascontiguousarray(b.transpose(0, 3, 1, 2, 4), dtype=xp.complex128)
        if xp.__name__ == "cupy":
            from cupy.cublas import gemm
        for ib in range(len(source)):
            h = self.h_matrix(ib).reshape(m*a*ne, self.signs*self.nz, nv)
            h = xp.ascontiguousarray(h.transpose(1, 0, 2)).reshape(rows, nv)
            rhs = source[ib].reshape(nv, o*k*ell)
            if xp.__name__ == "cupy":
                gemm("N", "N", h, rhs, out=out, beta=float(ib != 0))
            elif ib == 0:
                out[...] = h @ rhs
            else:
                out += h @ rhs
        # Matrix rows retain sign, z and both current spins. Columns are the
        # source/sink spin and mode indices common to all six Wick topologies.
        return xp.ascontiguousarray(
            out.reshape(self.signs, self.nz, m, a, ne, o, k, ell).transpose(0, 1, 2, 5, 3, 4, 6, 7)
        ).reshape(self.signs*self.nz*m*o, a*ne*k*ell)


def spectator_matrix(p, vvs, vvr, g, q, con):
    """Form the six spectator contractions with the insertion leg left open."""
    xp = con.xp
    basis = parity_basis(xp)
    pl, pr, pb = external_perambulators(p, basis, con)
    q2 = reduced_projectors(q, basis, con)
    q_full = con("ks,Psr,ar->Pka", basis, q2, basis.conj())
    # Labels here follow each frozen right-hand Wick equation. Each transformed
    # result is then placed in order P,M,a,b,k,l, shared by the final GEMM.
    cores = ("Mbl", "Mbsgh", "McdPsl", "cMPdgh", "eMPfij", "eMPfij")
    spin, n_spin, n_sink, n_source = p.shape
    output = xp.empty((6, q.shape[0], len(vvs), spin, n_sink, n_spin, n_source),
                      dtype=xp.complex128)
    for im, (vs, vr) in enumerate(zip(vvs, vvr)):
        arrays = dict(p=p, pl=pl, pr=pr, pb=pb, g=g, q=q2, vs=vs, vr=vr)
        for it, (_, _, _, eq, keys, _, _) in enumerate(SPECS):
            inputs = eq.split("->")[0].split(",")
            keep = [(label, arrays[key]) for label, key in zip(inputs, keys) if key not in ("b", "br")]
            labels, values = zip(*keep)
            core = con(",".join(labels) + "->" + cores[it], *values)
            if it == 0:
                end = con("Mbl,Pka->PMabkl", core, q_full)
            elif it == 1:
                end = con("Mbsgh,Psr,ar->PMabgh", core, q2, basis.conj())
            elif it == 2:
                end = con("McdPsl,ks->PMcdkl", core, basis)
            else:
                end = core.transpose(2, 1, 0, 3, 4, 5)
            output[it, :, im] = end[:, 0]
    return output.reshape(6*q.shape[0]*len(vvs), -1)


def c3_reusing_insertion(insertion, b, p, vvs, vvr, g, q, con):
    bridge = insertion.sum_with_source(b)
    spectator = spectator_matrix(p, vvs, vvr, g, q, con)
    m = insertion.spin_shape[0]
    values = (bridge @ spectator.T).reshape(insertion.signs, insertion.nz, m, b.shape[1],
                                             6, q.shape[0], len(vvs))
    return values.transpose(4, 0, 5, 6, 1, 2, 3)


def vvv_z_batch(xp, phases_z, eig):
    """Reuse the one ordered-color product per z for every Pz and permutation."""
    ne, nz, ny, nx, _ = eig.shape
    eig = xp.ascontiguousarray(eig.transpose(1, 4, 0, 2, 3), dtype=xp.complex128)
    ordered = xp.empty((nz, ne**3), dtype=xp.complex128)
    for z in range(nz):
        u, v, w = eig[z].reshape(3, ne, ny*nx)
        uv = (u[:, None, :] * v[None, :, :]).reshape(ne*ne, ny*nx)
        ordered[z] = (uv @ w.T).reshape(-1)
    t = (phases_z @ ordered).reshape(len(phases_z), ne, ne, ne)
    args = (t, t.transpose(0, 3, 1, 2), t.transpose(0, 2, 3, 1),
            t.transpose(0, 1, 3, 2), t.transpose(0, 3, 2, 1), t.transpose(0, 2, 1, 3))
    if xp.__name__ == "cupy":
        antisym = xp.ElementwiseKernel(
            "complex128 a, complex128 b, complex128 c, complex128 d, complex128 e, complex128 f",
            "complex128 out", "out = a + b + c - d - e - f", "vvv_color_antisym")
        return antisym(*args)
    a, b, c, d, e, f = args
    return a + b + c - d - e - f
