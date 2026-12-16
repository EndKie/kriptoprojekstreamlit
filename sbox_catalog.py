"""Katalog S-box: S-box ML (citra mandrill) dan baseline AES (FIPS-197)."""
import numpy as np

ML_SBOX = [
     65,  64, 242,  55, 141,  80, 133,  70, 150,  34, 209,   8, 142,  72, 199, 205,
    196, 161,  92, 210,  33, 169,  29, 130, 100,  12, 246,  47,  86,  24, 165, 203,
      5,  98,  17,  68,  84,  16,  59,  62, 175,  40, 107, 192, 127, 206, 139, 176,
    239, 222,  93,  83, 220, 219, 143, 120,  36, 195, 221, 254, 182,   0,  99, 193,
     87,  82, 231, 122, 132, 223, 230,  79, 123, 108,  61, 171, 115, 146, 189, 104,
     27, 148,  51,  46, 250, 194, 191,  39,   7, 201, 247,   2,  20,  31,  30,  50,
    152, 103,  32, 147,   1,  78,  67,   6,  48, 198,  85, 136,  38, 236,  43,  35,
    119, 249, 190, 225, 232, 118,  71,  13,  52, 172,  44,  96, 235, 227,  57, 124,
     26, 207, 200,  73,  89, 162, 174, 212,  63,   9, 253, 164, 197, 181, 183, 224,
     14,  56, 153, 158, 241, 204,  66, 128, 218,  60, 106, 138, 167, 144, 117, 178,
     81,  15, 245,  45,  74, 112, 105, 185,  37,  75, 135, 229, 255, 216,  25,  90,
    215,  77,  21, 109,  28, 179,  41,  19, 217,  54,   4, 159, 129, 111, 160, 214,
    248,  97, 234, 156, 208, 226, 134, 252,  53, 244, 154, 211, 116, 101, 166, 157,
    140,  76,  42,  95, 233, 126,  49, 121,  69,  11,  23, 184, 102, 240, 251, 137,
    114,  94, 188, 177, 145, 243, 170,  18, 110,  10, 113, 228, 155,  58, 151,  22,
     88, 163, 238, 180, 202,  91, 149, 213,   3, 131, 125, 187, 237, 173, 186, 168
]

def _gmul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = ((a << 1) ^ 0x11B) & 0xFF if a & 0x80 else a << 1
        b >>= 1
    return r

def aes_sbox() -> np.ndarray:
    """Bangkitkan S-box AES: invers di GF(2^8) (poli 0x11B) + transformasi affine."""
    inv = [0] * 256
    for a in range(1, 256):
        for b in range(1, 256):
            if _gmul(a, b) == 1:
                inv[a] = b
                break
    out = []
    for x in range(256):
        b = inv[x]
        s = b
        for k in range(1, 5):
            s ^= ((b << k) | (b >> (8 - k))) & 0xFF
        out.append(s ^ 0x63)
    return np.array(out, dtype=np.uint8)

def is_permutation(sbox) -> bool:
    return sorted(int(v) for v in sbox) == list(range(256))

def parse_uploaded_sbox(file) -> np.ndarray:
    """Terima .npy / .txt / .csv berisi 256 nilai (desimal atau hex 0xNN)."""
    name = getattr(file, "name", "").lower()
    if name.endswith(".npy"):
        arr = np.load(file, allow_pickle=False).astype(np.int64).ravel()
    else:
        text = file.read().decode("utf-8", errors="ignore")
        toks = [t for t in text.replace(",", " ").replace(";", " ").split() if t]
        arr = np.array([int(t, 16) if t.lower().startswith("0x") else int(t) for t in toks], dtype=np.int64)
    if arr.size != 256 or not is_permutation(arr):
        raise ValueError("S-box harus berisi permutasi 0-255 (256 nilai unik).")
    return arr.astype(np.uint8)

def load_catalog() -> dict:
    return {
        "S-box ML (Mandrill)": np.array(ML_SBOX, dtype=np.uint8),
        "AES (FIPS-197)": aes_sbox(),
    }
