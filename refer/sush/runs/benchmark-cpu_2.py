import opt_einsum
import pyqcd.einsum
import time
# import cupy as xp
import numpy as xp
# dtype = xp.complex128
dtype = xp.complex64
A1 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A2 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A3 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A4 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A5 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A6 = (xp.random.random(([4, 4, 100, 100])) + 1j *
      xp.random.random(([4, 4, 100, 100]))).astype(dtype=dtype)/1e1
A7 = (xp.random.random(([4, 4])) + 1j *
      xp.random.random(([4, 4]))).astype(dtype=dtype)/1e1
A8 = (xp.random.random(([4, 4, 4])) + 1j *
      xp.random.random(([4, 4, 4]))).astype(dtype=dtype)/1e1
A9 = (xp.random.random(([4, 4, 4])) + 1j *
      xp.random.random(([4, 4, 4]))).astype(dtype=dtype)/1e1
A10 = (xp.random.random(([4, 4])) + 1j *
       xp.random.random(([4, 4]))).astype(dtype=dtype)/1e1
A11 = (xp.random.random(([4, 4])) + 1j *
       xp.random.random(([4, 4]))).astype(dtype=dtype)/1e1
A12 = (xp.random.random(([1, 100, 100, 100])) + 1j *
       xp.random.random(([1, 100, 100, 100]))).astype(dtype=dtype)/1e1
A13 = (xp.random.random(([1, 100, 100])) + 1j *
       xp.random.random(([1, 100, 100]))).astype(dtype=dtype)/1e1
A14 = (xp.random.random(([1, 100, 100])) + 1j *
       xp.random.random(([1, 100, 100]))).astype(dtype=dtype)/1e1
A15 = (xp.random.random(([1, 100, 100])) + 1j *
       xp.random.random(([1, 100, 100]))).astype(dtype=dtype)/1e1
A16 = (xp.random.random(([1, 100, 100, 100])) + 1j *
       xp.random.random(([1, 100, 100, 100]))).astype(dtype=dtype)/1e1
print('pyqcd')
print(pyqcd.__path__)
print(pyqcd.__version__)
print(A1.dtype)
for i in range(10):
    if xp.__name__ == 'cupy':
        xp.cuda.runtime.deviceSynchronize()
    A = time.perf_counter()
    pycr = pyqcd.einsum.contract("ekfl,oupv,iwjx,ambn,cgdh,qsrt,ce,Gmo,Ggi,kq,su,Kbdf,Nnp,Nhj,Mlr,Mtvx->awGKNM", A1, A2,
                                 A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16)
    if xp.__name__ == 'cupy':
        xp.cuda.runtime.deviceSynchronize()
    B = time.perf_counter()
    print(B - A)
print('lqcddb_new')

for i in range(10):
    if xp.__name__ == 'cupy':
        xp.cuda.runtime.deviceSynchronize()
    A = time.perf_counter()
    opcr = opt_einsum.contract("ekfl,oupv,iwjx,ambn,cgdh,qsrt,ce,Gmo,Ggi,kq,su,Kbdf,Nnp,Nhj,Mlr,Mtvx->awGKNM", A1,
                               A2, A3, A4, A5, A6, A7, A8, A9, A10, A11, A12, A13, A14, A15, A16, optimize='dp', use_blas=True)
    if xp.__name__ == 'cupy':
        xp.cuda.runtime.deviceSynchronize()
    B = time.perf_counter()
    print(B - A)
print(xp.linalg.norm(xp.array(pycr)))
print(xp.linalg.norm(xp.array(opcr)))
print(xp.linalg.norm(xp.array(pycr)-xp.array(opcr)))
print(xp.linalg.norm(xp.array(pycr)-xp.array(opcr)) /
      xp.linalg.norm(xp.array(opcr)))
