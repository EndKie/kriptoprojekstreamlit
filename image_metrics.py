"""Metrik 2 (entropi, histogram + chi-square) dan Metrik 3 (NPCR, UACI, NBCR)."""
import numpy as np
from aes_cipher import AES128, encrypt_image, decrypt_image

IDEAL_NPCR, IDEAL_UACI, IDEAL_NBCR = 99.6094, 33.4635, 50.0
CHI2_CRIT_005 = 293.2478   # chi-square, dof=255, alpha=0.05
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

def entropy(a):
    p = np.bincount(np.asarray(a).ravel(), minlength=256) / np.asarray(a).size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())

def chi_square(a):
    c = np.bincount(np.asarray(a).ravel(), minlength=256).astype(np.float64)
    e = c.sum() / 256
    return float(((c - e) ** 2 / e).sum())

def npcr(c1, c2):
    return float((c1 != c2).mean() * 100)

def uaci(c1, c2):
    return float((np.abs(c1.astype(np.int64) - c2.astype(np.int64)) / 255).mean() * 100)

def nbcr(c1, c2):
    return float(_POP[c1 ^ c2].sum() / (c1.size * 8) * 100)

def correlation(a, n=4000, seed=0):
    """Koefisien korelasi piksel bertetangga (H, V, D) pada kanal gabungan."""
    g = np.asarray(a, dtype=np.float64).mean(axis=2) if a.ndim == 3 else np.asarray(a, dtype=np.float64)
    r = np.random.default_rng(seed)
    H, W = g.shape
    out = {}
    for name, (dy, dx) in {"Horizontal": (0, 1), "Vertikal": (1, 0), "Diagonal": (1, 1)}.items():
        ys = r.integers(0, H - dy, n); xs = r.integers(0, W - dx, n)
        u, v = g[ys, xs], g[ys + dy, xs + dx]
        out[name] = float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else 0.0
    return out

def evaluate_image_security(plain, sbox, mode, key, iv, flip_xy=None, channel=0, bit=0):
    """Enkripsi citra, ubah 1 bit di 1 piksel (default piksel terakhir), hitung semua metrik."""
    aes = AES128(key, sbox)
    h, w, _ = plain.shape
    fx, fy = (w - 1, h - 1) if flip_xy is None else flip_xy
    cipher = encrypt_image(plain, aes, mode, iv)
    p2 = plain.copy()
    p2[fy, fx, channel] ^= (1 << bit)
    cipher2 = encrypt_image(p2, aes, mode, iv)
    lossless = bool(np.array_equal(decrypt_image(cipher, aes, mode, iv), plain))
    return dict(
        cipher=cipher, cipher2=cipher2, lossless=lossless,
        entropy_plain=entropy(plain), entropy_cipher=entropy(cipher),
        chi2_plain=chi_square(plain), chi2_cipher=chi_square(cipher),
        npcr=npcr(cipher, cipher2), uaci=uaci(cipher, cipher2), nbcr=nbcr(cipher, cipher2),
        corr_plain=correlation(plain), corr_cipher=correlation(cipher),
    )
