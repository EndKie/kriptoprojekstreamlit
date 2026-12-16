"""AES-128 dengan S-box kustom + mode ECB / CBC / CBC2, serta enkripsi citra.

S-box kustom dipakai di SubBytes dan di key schedule (SubWord).
CBC2 = CBC maju lalu CBC mundur, sehingga perubahan 1 bit di piksel mana pun
menyebar ke seluruh blok (difusi penuh).
"""
import hashlib
from math import gcd
import numpy as np

def _xtime(a):
    return ((a << 1) ^ 0x1B) & 0xFF if a & 0x80 else a << 1

def _mul(a, b):
    r = 0
    while b:
        if b & 1:
            r ^= a
        a = _xtime(a)
        b >>= 1
    return r

MUL = {k: np.array([_mul(x, k) for x in range(256)], dtype=np.uint8) for k in (9, 11, 13, 14)}
RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
INV_SHIFT = np.array([4 * ((c - r) % 4) + r for c in range(4) for r in range(4)])
MODES = ("ECB", "CBC", "CBC2")

def _rotr8(w):
    return ((w >> 8) | (w << 24)) & 0xFFFFFFFF

class AES128:
    def __init__(self, key: bytes, sbox):
        if len(key) != 16:
            raise ValueError("Kunci harus 16 byte.")
        self.S = [int(v) for v in sbox]
        self.inv = np.zeros(256, dtype=np.uint8)
        for i, v in enumerate(self.S):
            self.inv[v] = i
        S = self.S
        te0 = []
        for x in range(256):
            s = S[x]
            te0.append((_xtime(s) << 24) | (s << 16) | (s << 8) | (_xtime(s) ^ s))
        self.te0 = te0
        self.te1 = [_rotr8(w) for w in te0]
        self.te2 = [_rotr8(w) for w in self.te1]
        self.te3 = [_rotr8(w) for w in self.te2]
        w = [int.from_bytes(key[4 * i:4 * i + 4], "big") for i in range(4)]
        for i in range(4, 44):
            t = w[i - 1]
            if i % 4 == 0:
                t = ((t << 8) & 0xFFFFFFFF) | (t >> 24)
                t = (S[t >> 24] << 24) | (S[(t >> 16) & 255] << 16) | (S[(t >> 8) & 255] << 8) | S[t & 255]
                t ^= RCON[i // 4 - 1] << 24
            w.append(w[i - 4] ^ t)
        self.rk = w
        self.rkb = np.frombuffer(b"".join(x.to_bytes(4, "big") for x in w), dtype=np.uint8).reshape(11, 16)

    # ---- enkripsi satu blok (python, T-table) ----
    def _enc(self, a, b, c, d):
        rk, S = self.rk, self.S
        t0, t1, t2, t3 = self.te0, self.te1, self.te2, self.te3
        a ^= rk[0]; b ^= rk[1]; c ^= rk[2]; d ^= rk[3]
        for r in range(1, 10):
            k = 4 * r
            a, b, c, d = (
                t0[a >> 24] ^ t1[(b >> 16) & 255] ^ t2[(c >> 8) & 255] ^ t3[d & 255] ^ rk[k],
                t0[b >> 24] ^ t1[(c >> 16) & 255] ^ t2[(d >> 8) & 255] ^ t3[a & 255] ^ rk[k + 1],
                t0[c >> 24] ^ t1[(d >> 16) & 255] ^ t2[(a >> 8) & 255] ^ t3[b & 255] ^ rk[k + 2],
                t0[d >> 24] ^ t1[(a >> 16) & 255] ^ t2[(b >> 8) & 255] ^ t3[c & 255] ^ rk[k + 3],
            )
        return (
            ((S[a >> 24] << 24) | (S[(b >> 16) & 255] << 16) | (S[(c >> 8) & 255] << 8) | S[d & 255]) ^ rk[40],
            ((S[b >> 24] << 24) | (S[(c >> 16) & 255] << 16) | (S[(d >> 8) & 255] << 8) | S[a & 255]) ^ rk[41],
            ((S[c >> 24] << 24) | (S[(d >> 16) & 255] << 16) | (S[(a >> 8) & 255] << 8) | S[b & 255]) ^ rk[42],
            ((S[d >> 24] << 24) | (S[(a >> 16) & 255] << 16) | (S[(b >> 8) & 255] << 8) | S[c & 255]) ^ rk[43],
        )

    # ---- dekripsi banyak blok sekaligus (numpy) ----
    def _dec_blocks(self, blocks):
        inv, rkb = self.inv, self.rkb
        st = blocks ^ rkb[10]
        for r in range(9, 0, -1):
            st = inv[st[:, INV_SHIFT]] ^ rkb[r]
            cols = st.reshape(-1, 4, 4)
            a0, a1, a2, a3 = cols[:, :, 0], cols[:, :, 1], cols[:, :, 2], cols[:, :, 3]
            out = np.empty_like(cols)
            out[:, :, 0] = MUL[14][a0] ^ MUL[11][a1] ^ MUL[13][a2] ^ MUL[9][a3]
            out[:, :, 1] = MUL[9][a0] ^ MUL[14][a1] ^ MUL[11][a2] ^ MUL[13][a3]
            out[:, :, 2] = MUL[13][a0] ^ MUL[9][a1] ^ MUL[14][a2] ^ MUL[11][a3]
            out[:, :, 3] = MUL[11][a0] ^ MUL[13][a1] ^ MUL[9][a2] ^ MUL[14][a3]
            st = out.reshape(-1, 16)
        return inv[st[:, INV_SHIFT]] ^ rkb[0]

    def encrypt(self, data: bytes, mode: str, iv: bytes) -> bytes:
        if len(data) % 16:
            raise ValueError("Panjang data harus kelipatan 16 byte.")
        w = np.frombuffer(data, dtype=">u4").tolist()
        n = len(w) // 4
        enc = self._enc
        out = [0] * len(w)
        if mode == "ECB":
            for i in range(0, 4 * n, 4):
                out[i:i + 4] = enc(w[i], w[i + 1], w[i + 2], w[i + 3])
        else:
            p = list(np.frombuffer(iv, dtype=">u4").tolist())
            for i in range(0, 4 * n, 4):
                p = enc(w[i] ^ p[0], w[i + 1] ^ p[1], w[i + 2] ^ p[2], w[i + 3] ^ p[3])
                out[i:i + 4] = p
            if mode == "CBC2":
                p = list(np.frombuffer(iv[::-1], dtype=">u4").tolist())
                for i in range(4 * (n - 1), -1, -4):
                    p = enc(out[i] ^ p[0], out[i + 1] ^ p[1], out[i + 2] ^ p[2], out[i + 3] ^ p[3])
                    out[i:i + 4] = p
        return np.array(out, dtype=">u4").tobytes()

    def decrypt(self, data: bytes, mode: str, iv: bytes) -> bytes:
        if len(data) % 16:
            raise ValueError("Panjang data harus kelipatan 16 byte.")
        blocks = np.frombuffer(data, dtype=np.uint8).reshape(-1, 16)
        ivb = np.frombuffer(iv, dtype=np.uint8)[None, :]
        if mode == "ECB":
            return self._dec_blocks(blocks).tobytes()
        if mode == "CBC2":
            iv2 = np.frombuffer(iv[::-1], dtype=np.uint8)[None, :]
            blocks = self._dec_blocks(blocks) ^ np.vstack([blocks[1:], iv2])
        prev = np.vstack([ivb, blocks[:-1]])
        return (self._dec_blocks(blocks) ^ prev).tobytes()

# ---------------- kunci ----------------
def derive_key_iv(password: str):
    d = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"cryptoml-sbox-mandrill", 100_000, 32)
    return d[:16], d[16:]

# ---------------- citra ----------------
MAGIC = b"SBX1"

def encrypt_image(arr: np.ndarray, aes: AES128, mode: str, iv: bytes) -> np.ndarray:
    """arr: (H,W,3) uint8 -> citra sandi (rows,W,3). Header 16 byte memuat ukuran asli."""
    h, w, _ = arr.shape
    header = MAGIC + h.to_bytes(4, "big") + w.to_bytes(4, "big") + bytes(4)
    body = header + arr.tobytes()
    m = 16 * (3 * w) // gcd(16, 3 * w)
    total = -(-len(body) // m) * m
    body += bytes(total - len(body))
    ct = aes.encrypt(body, mode, iv)
    return np.frombuffer(ct, dtype=np.uint8).reshape(total // (3 * w), w, 3).copy()

def decrypt_image(carr: np.ndarray, aes: AES128, mode: str, iv: bytes) -> np.ndarray:
    data = carr.tobytes()
    if len(data) % 16:
        raise ValueError("Bukan citra sandi yang valid (ukuran bukan kelipatan 16 byte).")
    pt = aes.decrypt(data, mode, iv)
    if pt[:4] != MAGIC:
        raise ValueError("Dekripsi gagal: kunci/mode salah, atau citra bukan hasil enkripsi aplikasi ini "
                         "(pastikan file PNG tidak diubah).")
    h = int.from_bytes(pt[4:8], "big"); w = int.from_bytes(pt[8:12], "big")
    if h * w * 3 + 16 > len(pt):
        raise ValueError("Header tidak valid.")
    return np.frombuffer(pt[16:16 + h * w * 3], dtype=np.uint8).reshape(h, w, 3).copy()
