"""CryptoML S-box — dashboard evaluasi S-box (ML, citra Mandrill) + alat enkripsi/dekripsi citra."""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from aes_cipher import AES128, MODES, decrypt_image, derive_key_iv, encrypt_image
from image_metrics import (CHI2_CRIT_005, IDEAL_NBCR, IDEAL_NPCR, IDEAL_UACI,
                           evaluate_image_security)
from sbox_catalog import load_catalog, parse_uploaded_sbox
from sbox_metrics import ddt, evaluate_sbox, sac_matrix

ROOT = Path(__file__).resolve().parent
MANDRILL = next((p for p in (ROOT / "data" / "mandrill.png", ROOT / "mandrill.png") if p.exists()),
                ROOT / "data" / "mandrill.png")
MAX_PIXELS = 4_000_000
DEMO_KEY, DEMO_IV = b"MandrillSBoxKey!", b"MandrillSBox-IV!"
ACCENT, AMBER, GREY = "#0F5C5C", "#8A4307", "#90A2B2"

st.set_page_config(page_title="CryptoML S-box", page_icon="🔐", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 2.2rem;}
div[role="radiogroup"] {gap: .4rem; flex-wrap: wrap;}
h1, h2, h3 {letter-spacing: -0.02em;}
.small {font-size:.92rem; color:#465664;}
</style>""", unsafe_allow_html=True)

PAGES = ["Overview", "Metrik 1 · S-box", "Metrik 2 & 3 · Citra Mandrill", "Enkripsi / Dekripsi"]

# ------------------------------------------------------------------ cache
@st.cache_data(show_spinner=False)
def c_metrics(sb: bytes) -> dict:
    return evaluate_sbox(np.frombuffer(sb, dtype=np.uint8))

@st.cache_data(show_spinner=False)
def c_sac(sb: bytes):
    return sac_matrix(np.frombuffer(sb, dtype=np.uint8))

@st.cache_data(show_spinner=False)
def c_ddt(sb: bytes):
    return ddt(np.frombuffer(sb, dtype=np.uint8))

@st.cache_data(show_spinner=False)
def mandrill(max_dim: int) -> np.ndarray:
    img = Image.open(MANDRILL).convert("RGB")
    if max(img.size) > max_dim:
        img = img.resize((max_dim, max_dim), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)

@st.cache_data(show_spinner="Menjalankan AES-128 pada citra Mandrill ...")
def c_image_eval(sb: bytes, mode: str, max_dim: int, flip_last: bool, fx: int, fy: int) -> dict:
    plain = mandrill(max_dim)
    flip = None if flip_last else (min(fx, plain.shape[1] - 1), min(fy, plain.shape[0] - 1))
    r = evaluate_image_security(plain, np.frombuffer(sb, dtype=np.uint8), mode, DEMO_KEY, DEMO_IV, flip_xy=flip)
    r["plain"] = plain
    return r

# ------------------------------------------------------------------ helpers
def hex_grid(sbox) -> pd.DataFrame:
    g = np.asarray(sbox).reshape(16, 16)
    df = pd.DataFrame([[f"{v:02X}" for v in row] for row in g],
                      index=[f"{i:X}" for i in range(16)], columns=[f"{i:X}" for i in range(16)])
    return df

def clean(ax):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

def show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

def sbox_catalog() -> dict:
    cat = load_catalog()
    up = st.sidebar.file_uploader("S-box kustom (opsional)", type=["npy", "txt", "csv"],
                                  help="256 nilai unik 0–255 (desimal atau 0xNN).")
    if up is not None:
        try:
            cat["S-box kustom (upload)"] = parse_uploaded_sbox(up)
            st.sidebar.success("S-box kustom dimuat.")
        except Exception as e:
            st.sidebar.error(f"Gagal: {e}")
    return cat

def metrics_table(cat: dict) -> pd.DataFrame:
    rows = []
    for name, s in cat.items():
        m = c_metrics(s.tobytes())
        rows.append({"S-box": name, "Bijektif": "Ya" if m["bijective"] else "Tidak",
                     "Balanced": "Ya" if m["balanced"] else "Tidak", "NL": m["nl"],
                     "SAC": round(m["sac_mean"], 5), "SAC max err": round(m["sac_max_err"], 5),
                     "BIC-NL": m["bic_nl"], "BIC-SAC": round(m["bic_sac"], 5),
                     "DU": m["du"], "DAP": round(m["dap"], 5), "LAP": round(m["lap"], 5),
                     "FP": m["fixed_points"]})
    return pd.DataFrame(rows)

def hist_fig(plain, cipher):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.0), dpi=130)
    for ax, arr, title in [(axes[0], plain, "Histogram citra asli"), (axes[1], cipher, "Histogram citra sandi")]:
        for ch, col in enumerate(["#C0392B", "#1E8449", "#2471A3"]):
            cnt = np.bincount(arr[:, :, ch].ravel(), minlength=256)
            ax.plot(range(256), cnt, color=col, lw=1, alpha=.85, label="RGB"[ch])
        ax.set_xlim(0, 255); ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_xlabel("Intensitas"); ax.set_ylabel("Frekuensi"); ax.legend(frameon=False, fontsize=8); clean(ax)
    fig.tight_layout()
    return fig

# ------------------------------------------------------------------ pages
def page_overview(cat):
    st.title("🔐 CryptoML S-box")
    st.markdown("Konstruksi **S-box berbasis machine learning** dari dataset citra **Mandrill**, "
                "dievaluasi dengan 3 kelompok metrik dan dipakai untuk **AES-128 termodifikasi** "
                "(S-box kustom di SubBytes & key schedule) pada enkripsi citra.")
    name = "S-box ML (Mandrill)"
    m = c_metrics(cat[name].tobytes())
    r = c_image_eval(cat[name].tobytes(), "CBC2", 128, True, 0, 0)
    c = st.columns(4)
    c[0].metric("Nonlinearity", m["nl"], help="AES = 112")
    c[1].metric("SAC (rata-rata)", f"{m['sac_mean']:.4f}", help="Ideal 0,5")
    c[2].metric("DAP", f"{m['dap']:.4f}", help="AES = 0,0156")
    c[3].metric("LAP", f"{m['lap']:.4f}", help="AES = 0,0625")
    c = st.columns(4)
    c[0].metric("Entropi citra sandi", f"{r['entropy_cipher']:.4f}", help="Ideal ≈ 8")
    c[1].metric("NPCR (%)", f"{r['npcr']:.3f}", help=f"Ideal ≈ {IDEAL_NPCR}")
    c[2].metric("UACI (%)", f"{r['uaci']:.3f}", help=f"Ideal ≈ {IDEAL_UACI}")
    c[3].metric("NBCR (%)", f"{r['nbcr']:.3f}", help=f"Ideal ≈ {IDEAL_NBCR}")
    st.caption("Angka enkripsi: Mandrill 128×128, AES-128 mode CBC2, 1 bit pada piksel terakhir diubah.")

    st.subheader("Alur sistem")
    a, b, d = st.columns(3)
    a.markdown("**1 · Dataset & ML**\n\nCitra Mandrill dipecah menjadi patch 8×8. Autoencoder dilatih pada patch, "
               "lalu aktivasi latennya di-`argsort` menjadi permutasi 0–255 (bijektif).")
    b.markdown("**2 · Optimasi & Metrik 1**\n\nHill-climbing (swap) menurunkan cost Walsh spectrum. "
               "Kualitas diukur: NL, SAC, BIC, DAP, LAP, bijektif.")
    d.markdown("**3 · Enkripsi citra**\n\nS-box dipasang pada AES-128 (ECB / CBC / CBC2). "
               "Hasil dinilai dengan entropi, histogram, NPCR, UACI, NBCR.")

    st.subheader("Pratinjau enkripsi Mandrill")
    p, q = st.columns(2)
    p.image(r["plain"], caption="Citra asli (128×128)", use_container_width=True)
    q.image(r["cipher"], caption="Citra sandi (AES-128 CBC2 + S-box ML)", use_container_width=True)

    st.subheader("S-box ML (heksadesimal)")
    st.dataframe(hex_grid(cat[name]), use_container_width=True)

def page_metrik1(cat):
    st.header("Metrik 1 — Kualitas S-box")
    df = metrics_table(cat)
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.caption("Acuan AES: NL 112 · SAC ≈ 0,5 · BIC-NL 112 · DU 4 (DAP 0,0156) · LAP 0,0625 · FP 0. "
               "NL, BIC-NL lebih besar lebih baik; SAC max err, DU/DAP, LAP lebih kecil lebih baik.")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.0 + 0.5 * len(df)), dpi=130)
    cols = [GREY if "AES" in n else ACCENT for n in df["S-box"]]
    for ax, key, title in [(axes[0], "NL", "Nonlinearity (↑ lebih baik)"),
                           (axes[1], "SAC max err", "Deviasi maks. SAC |P−0,5| (↓ lebih baik)")]:
        vals = df[key].to_numpy(dtype=float)
        bars = ax.barh(range(len(df)), vals, color=cols, height=.55)
        ax.set_yticks(range(len(df))); ax.set_yticklabels(df["S-box"], fontsize=9); ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold"); clean(ax)
        ax.set_xlim(0, vals.max() * 1.2)
        for b_, v in zip(bars, vals):
            ax.text(v + vals.max() * .02, b_.get_y() + b_.get_height() / 2, f"{v:g}", va="center", fontsize=8.5)
    fig.tight_layout(); show(fig)

    st.subheader("Inspeksi detail")
    name = st.selectbox("Pilih S-box", list(cat), key="m1_sel")
    sb = cat[name].tobytes()
    left, right = st.columns([1, 1])
    with left:
        sac = c_sac(sb)
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=130)
        vmax = max(0.065, float(np.abs(sac - .5).max()))
        im = ax.imshow(sac, cmap="BrBG", vmin=.5 - vmax, vmax=.5 + vmax)
        ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels([f"b{i}" for i in range(8)], fontsize=8); ax.set_yticklabels([f"in{i}" for i in range(8)], fontsize=8)
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{sac[i, j]:.3f}", ha="center", va="center", fontsize=7,
                        color="w" if abs(sac[i, j] - .5) > vmax * .58 else "k")
        ax.set_title("Matriks SAC (ideal 0,500)", fontsize=10, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04); fig.tight_layout(); show(fig)
    with right:
        T = c_ddt(sb)
        fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=130)
        im = ax.imshow(T[1:], cmap="magma", aspect="auto")
        ax.set_title(f"Tabel DDT (maks = {int(T[1:].max())})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Δy"); ax.set_ylabel("Δx"); fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        fig.tight_layout(); show(fig)
    st.dataframe(hex_grid(cat[name]), use_container_width=True)
    st.download_button("⬇️ Unduh S-box (.npy)", _npy_bytes(cat[name]), file_name="sbox.npy")

def _npy_bytes(a) -> bytes:
    buf = io.BytesIO(); np.save(buf, np.asarray(a, dtype=np.uint8)); return buf.getvalue()

def page_citra(cat):
    st.header("Metrik 2 & 3 — Citra Mandrill")
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Mode AES-128", MODES, index=2,
                        help="CBC2 = CBC maju + mundur → perubahan di piksel mana pun menyebar ke seluruh citra.")
    size = c2.select_slider("Ukuran citra uji", [64, 128, 192, 256, 384, 512], value=128)
    flip_last = c3.checkbox("Ubah 1 bit di piksel terakhir", value=True)
    fx = fy = 0
    if not flip_last:
        fx = int(st.number_input("x piksel", 0, size - 1, 0)); fy = int(st.number_input("y piksel", 0, size - 1, 0))
    if mode != "CBC2":
        st.warning("Pada ECB/CBC, perubahan 1 piksel tidak menyebar ke seluruh citra, sehingga NPCR/UACI/NBCR "
                   "akan rendah (terutama bila yang diubah piksel terakhir). Itu sifat mode, bukan kelemahan S-box.")

    res = {n: c_image_eval(s.tobytes(), mode, size, flip_last, fx, fy) for n, s in cat.items()}
    rows = []
    for n, r in res.items():
        rows.append({"S-box": n, "Entropi asli": round(r["entropy_plain"], 4),
                     "Entropi sandi": round(r["entropy_cipher"], 4),
                     "χ² sandi": round(r["chi2_cipher"], 1),
                     "Uji χ²": "Lolos" if r["chi2_cipher"] < CHI2_CRIT_005 else "Gagal",
                     "NPCR (%)": round(r["npcr"], 4), "UACI (%)": round(r["uaci"], 4),
                     "NBCR (%)": round(r["nbcr"], 4), "Dekripsi lossless": "Ya" if r["lossless"] else "Tidak"})
    rows.append({"S-box": "Nilai ideal", "Entropi asli": "-", "Entropi sandi": "≈ 8",
                 "χ² sandi": f"< {CHI2_CRIT_005:.1f}", "Uji χ²": "-", "NPCR (%)": IDEAL_NPCR,
                 "UACI (%)": IDEAL_UACI, "NBCR (%)": IDEAL_NBCR, "Dekripsi lossless": "Ya"})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Uji χ² memakai α = 0,05 (dof 255, batas 293,25): histogram sandi dianggap seragam bila χ² di bawah batas. "
               "NPCR/UACI/NBCR: dua citra sandi dari plaintext yang berbeda 1 bit, kunci & IV sama.")

    names = list(res)
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.6), dpi=130)
    for ax, key, ideal, title in [(axes[0], "npcr", IDEAL_NPCR, "NPCR (%)"),
                                  (axes[1], "uaci", IDEAL_UACI, "UACI (%)"),
                                  (axes[2], "nbcr", IDEAL_NBCR, "NBCR (%)")]:
        vals = [res[n][key] for n in names]
        ax.bar(range(len(names)), vals, color=[GREY if "AES" in n else ACCENT for n in names], width=.55)
        ax.axhline(ideal, color=AMBER, ls="--", lw=1.2)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.split(" (")[0] for n in names], fontsize=8, rotation=15)
        ax.set_title(f"{title} — ideal {ideal}", loc="left", fontsize=9.5, fontweight="bold"); clean(ax)
    fig.tight_layout(); show(fig)

    st.subheader("Visual & histogram")
    name = st.selectbox("Pilih S-box", names, key="img_sel")
    r = res[name]
    a, b = st.columns(2)
    a.image(r["plain"], caption=f"Citra asli ({r['plain'].shape[1]}×{r['plain'].shape[0]})", use_container_width=True)
    b.image(r["cipher"], caption=f"Citra sandi · {mode} · {name}", use_container_width=True)
    show(hist_fig(r["plain"], r["cipher"]))
    corr = pd.DataFrame({"Arah": list(r["corr_plain"]),
                         "Korelasi asli": [round(v, 4) for v in r["corr_plain"].values()],
                         "Korelasi sandi": [round(v, 4) for v in r["corr_cipher"].values()]})
    st.markdown("**Korelasi piksel bertetangga** (sandi yang baik mendekati 0)")
    st.dataframe(corr, hide_index=True, use_container_width=True)

def page_tool(cat):
    st.header("Enkripsi / Dekripsi Citra")
    st.caption("AES-128 dengan S-box pilihan Anda. Simpan hasil enkripsi sebagai **PNG** dan jangan diubah/dikompres, "
               "karena dekripsi memerlukan byte yang persis sama.")
    op = st.radio("Operasi", ["Enkripsi", "Dekripsi"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    name = c1.selectbox("S-box", list(cat))
    mode = c2.selectbox("Mode", MODES, index=2, key="tool_mode")
    password = c3.text_input("Password", type="password", help="Kunci & IV diturunkan dari password (PBKDF2).")
    up = st.file_uploader("Upload citra" if op == "Enkripsi" else "Upload citra sandi (PNG)",
                          type=["png", "jpg", "jpeg", "bmp", "webp"] if op == "Enkripsi" else ["png", "bmp"])
    if up is None or not password:
        st.info("Pilih file dan isi password untuk memulai.")
        return
    img = Image.open(up)
    if "A" in img.mode:
        st.warning("Kanal transparansi dibuang; citra diproses sebagai RGB.")
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    if h * w > MAX_PIXELS:
        st.error(f"Citra terlalu besar ({w}×{h}); maksimum {MAX_PIXELS:,} piksel.")
        return
    if st.button(f"🚀 Jalankan {op.lower()}", type="primary"):
        key, iv = derive_key_iv(password)
        aes = AES128(key, cat[name])
        try:
            with st.spinner("Memproses ..."):
                out = encrypt_image(arr, aes, mode, iv) if op == "Enkripsi" else decrypt_image(arr, aes, mode, iv)
        except ValueError as e:
            st.session_state.pop("tool_result", None)
            st.error(str(e))
            return
        buf = io.BytesIO(); Image.fromarray(out).save(buf, format="PNG")
        st.session_state["tool_result"] = dict(op=op, inp=arr, out=out, png=buf.getvalue())
    res = st.session_state.get("tool_result")
    if res and res["op"] == op:
        a, b = st.columns(2)
        a.image(res["inp"], caption="Masukan", use_container_width=True)
        b.image(res["out"], caption="Hasil " + op.lower(), use_container_width=True)
        st.download_button("⬇️ Unduh hasil (PNG)", res["png"],
                           file_name="terenkripsi.png" if op == "Enkripsi" else "hasil_dekripsi.png", mime="image/png")
        from image_metrics import entropy
        m1, m2 = st.columns(2)
        m1.metric("Entropi masukan", f"{entropy(res['inp']):.4f}")
        m2.metric("Entropi hasil", f"{entropy(res['out']):.4f}")
        if op == "Enkripsi":
            st.caption(f"Citra sandi berukuran {res['out'].shape[1]}×{res['out'].shape[0]} (ada tambahan baris untuk "
                       "header ukuran asli & padding blok 16 byte).")

# ------------------------------------------------------------------ main
catalog = sbox_catalog()
page = st.radio("Halaman", PAGES, horizontal=True, label_visibility="collapsed")
st.divider()
{PAGES[0]: page_overview, PAGES[1]: page_metrik1, PAGES[2]: page_citra, PAGES[3]: page_tool}[page](catalog)
