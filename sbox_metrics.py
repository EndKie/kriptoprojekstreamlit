"""Metrik 1: kualitas S-box 8x8 (bijektif, NL, SAC, BIC, DAP/DU, LAP, fixed point)."""
import numpy as np

def _hadamard(n):
    H = np.array([[1]])
    for _ in range(n):
        H = np.block([[H, H], [H, -H]])
    return H

H256 = _hadamard(8)
H32 = H256.astype(np.float32)
PAR = np.array([bin(i).count("1") & 1 for i in range(256)], dtype=np.int64)
MASKS = np.arange(1, 256)
IDX = np.outer(MASKS, np.ones(256, dtype=np.int64))
X = np.arange(256)

def walsh(sbox):
    s = np.asarray(sbox, dtype=np.int64)
    F = (1 - 2 * PAR[IDX & s[None, :]]).astype(np.float32)
    return F @ H32          # (255 mask output, 256 mask input)

def is_bijective(sbox):
    return len(set(int(v) for v in sbox)) == 256

def is_balanced(sbox):
    s = np.asarray(sbox, dtype=np.int64)
    return bool((PAR[IDX & s[None, :]].sum(1) == 128).all())

def nonlinearity(sbox):
    return int(128 - int(np.abs(walsh(sbox)).max()) // 2)

def lap(sbox):
    return float(np.abs(walsh(sbox)).max() / 2 / 256)

def ddt(sbox):
    s = np.asarray(sbox, dtype=np.int64)
    T = np.zeros((256, 256), dtype=np.int64)
    for dx in range(1, 256):
        T[dx] = np.bincount(s[X] ^ s[X ^ dx], minlength=256)
    return T

def sac_matrix(sbox):
    s = np.asarray(sbox, dtype=np.int64)
    M = np.zeros((8, 8))
    for i in range(8):
        d = s[X] ^ s[X ^ (1 << i)]
        for j in range(8):
            M[i, j] = ((d >> j) & 1).mean()
    return M

def bic(sbox):
    s = np.asarray(sbox, dtype=np.int64)
    nl_min, sac_vals = 256, []
    for j in range(8):
        for k in range(j + 1, 8):
            f = ((s >> j) ^ (s >> k)) & 1
            W = H256 @ (1 - 2 * f)
            nl_min = min(nl_min, 128 - int(np.abs(W).max()) // 2)
            for i in range(8):
                sac_vals.append((f ^ f[X ^ (1 << i)]).mean())
    return int(nl_min), float(np.mean(sac_vals))

def evaluate_sbox(sbox) -> dict:
    s = np.asarray(sbox, dtype=np.int64)
    sac = sac_matrix(s)
    bnl, bsac = bic(s)
    du = int(ddt(s)[1:].max())
    return dict(
        bijective=is_bijective(s), balanced=is_balanced(s),
        nl=nonlinearity(s), sac_mean=float(sac.mean()),
        sac_max_err=float(np.abs(sac - 0.5).max()),
        bic_nl=bnl, bic_sac=bsac, du=du, dap=du / 256,
        lap=lap(s), fixed_points=int((s == X).sum()),
    )
