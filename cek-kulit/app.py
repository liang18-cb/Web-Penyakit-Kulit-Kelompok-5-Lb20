"""Web lokal Cek Penyakit Kulit. Jalankan dengan: streamlit run app.py"""
from __future__ import annotations

from html import escape
from pathlib import Path

import streamlit as st

import inferensi as inf

FOLDER_APP = Path(__file__).parent

CSS_DASAR = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=Public+Sans:wght@400;500;600&display=swap');
.stApp,.stApp p,.stApp li,.stApp label,.stApp button,.stApp input,.stApp textarea{font-family:'Public Sans',system-ui,-apple-system,'Segoe UI',sans-serif}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
header[data-testid="stHeader"]{background:transparent;height:0}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--mist)!important;color:var(--ink)}
.stApp::before{content:"";position:fixed;top:0;left:0;right:0;height:5px;background:var(--aksen);z-index:1000}
.block-container{max-width:1080px;padding-top:2.6rem;padding-bottom:3rem}
.judul{font-family:'Bricolage Grotesque','Public Sans',system-ui,sans-serif;font-weight:700;letter-spacing:-.02em;color:var(--ink);line-height:1.05;margin:0}
.judul--app{font-size:clamp(2rem,4.6vw,3.1rem)}
.lede{color:var(--ink2);font-size:1.05rem;line-height:1.55;max-width:60ch;margin:.7rem 0 1.6rem}
.stTabs [data-baseweb="tab-list"]{gap:1.6rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:auto;padding:.55rem 0;background:transparent}
[data-testid="stTab"],[data-testid="stTab"] *{color:var(--ink2)!important}
[data-testid="stTab"][aria-selected="true"],[data-testid="stTab"][aria-selected="true"] *{color:var(--ink)!important}
[data-testid="stTab"] p{font-weight:600;font-size:1rem}
.react-aria-SelectionIndicator,[data-baseweb="tab-highlight"]{background:var(--aksen)!important;height:4px!important}
label:has(input[role="switch"]:checked)>span+div{background-color:var(--aksen)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--paper);border:1.5px dashed var(--mid);border-radius:10px;padding:1.8rem 1.2rem}
[data-testid="stFileUploaderDropzone"] *{color:var(--ink2)}
[data-testid="stCameraInput"] video,[data-testid="stCameraInput"] img{border-radius:10px}
.stButton>button,[data-testid="stFileUploaderDropzone"] button{border-radius:8px;border:1.5px solid var(--ink);background:var(--paper);color:var(--ink);font-weight:600}
.stButton>button p{color:inherit}
.stButton>button:hover,[data-testid="stFileUploaderDropzone"] button:hover{background:var(--aksen);color:#141414;border-color:var(--aksen)}
.stButton>button:hover p{color:#141414}
[data-testid="stToggle"] p,[data-testid="stExpander"] summary p{color:var(--ink)}
.tips{display:grid;grid-template-columns:repeat(3,1fr);gap:1.4rem;margin-top:1.8rem;padding-top:1.2rem;border-top:1px solid var(--line)}
.tips p{margin:0;color:var(--ink2);font-size:.93rem;line-height:1.5}
.tips b{display:block;color:var(--ink);font-size:.98rem;margin-bottom:.15rem}
[data-testid="stImage"]{background:var(--frame);padding:10px;border-radius:12px}
[data-testid="stImage"] img{border-radius:6px}
.cap{color:var(--ink2);font-size:.86rem;line-height:1.45;margin:.55rem 0 .9rem}
.stApp .probs,.stApp .kandidat{padding-left:0!important;margin-left:0!important}
.stApp .probs li,.stApp .kandidat li{margin-left:0!important}
.alert{background:var(--alert-bg);border-left:6px solid var(--aksen);border-radius:8px;padding:.95rem 1.1rem;margin-bottom:1rem}
.alert h3{font-family:'Bricolage Grotesque',sans-serif;font-size:1.12rem;color:var(--aksen-teks);margin:0 0 .25rem;font-weight:700}
.alert p{margin:0;color:var(--alert-text);font-size:.95rem;line-height:1.5}
.note{background:var(--note-bg);border-radius:8px;padding:.75rem 1rem;margin-bottom:1rem;color:var(--ink);font-size:.92rem;line-height:1.5}
.note p{margin:0 0 .25rem;color:var(--ink)}.note p:last-child{margin:0}
.verdict{background:var(--k-bg);border:1px solid var(--k-line);border-radius:12px;padding:1.3rem 1.4rem 1.2rem;margin-bottom:1rem}
.verdict h2{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:clamp(1.45rem,2.6vw,1.95rem);line-height:1.12;letter-spacing:-.015em;color:var(--k-ink);margin:0 0 .4rem}
.verdict .sub{color:var(--k-ink2);font-size:.98rem;margin:0 0 .9rem;line-height:1.45}
.verdict .desc{color:var(--k-ink);font-size:.97rem;line-height:1.55;margin:.9rem 0 0}
.meter{position:relative;height:10px;background:var(--k-track);border-radius:6px}
.meter span{display:block;height:100%;width:var(--w);background:var(--aksen);border-radius:6px}
.meter i{position:absolute;top:-5px;bottom:-5px;width:2px;background:var(--k-ink2)}
.meter-cap{color:var(--k-ink2);font-size:.8rem;margin:.4rem 0 0}
@media (prefers-reduced-motion:no-preference){.meter span{animation:isi .8s ease-out}@keyframes isi{from{width:0}}}
.kandidat{list-style:none;padding:0;margin:.2rem 0 0}
.kandidat li{display:flex;justify-content:space-between;gap:1rem;padding:.45rem 0;border-top:1px solid var(--k-line);font-size:.95rem;color:var(--k-ink)}
.kandidat li:first-child{border-top:0}
.probs{list-style:none;padding:0;margin:.3rem 0 0}
.probs li{display:block;padding:.6rem 0;border-top:1px solid var(--line)}
.probs li:first-child{border-top:0}
.probs .r{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1fr) 3.2rem;align-items:center;gap:.8rem;font-size:.92rem;color:var(--ink2)}
.probs li.top .r{color:var(--ink);font-weight:600}
.probs .ket{margin:.3rem 0 0;font-size:.86rem;line-height:1.5;color:var(--ink2);max-width:62ch}
.probs .b{height:7px;background:var(--note-bg);border-radius:4px;overflow:hidden}
.probs .b i{display:block;height:100%;background:var(--mid);border-radius:4px}
.probs li.top .b i{background:var(--aksen)}
.probs .v{text-align:right;font-variant-numeric:tabular-nums}
.sec{font-family:'Bricolage Grotesque',sans-serif;font-weight:700;font-size:1.05rem;color:var(--ink);margin:1.3rem 0 .2rem}
.legal{color:var(--ink2);font-size:.84rem;line-height:1.5;margin-top:2rem;padding-top:1rem;border-top:1px solid var(--line);max-width:80ch}
@media (max-width:760px){.tips{grid-template-columns:1fr;gap:.8rem}.probs .r{grid-template-columns:minmax(0,1.4fr) minmax(0,1fr) 2.8rem}}
</style>
"""


WARNA_TERANG = (":root{color-scheme:light;--ink:#141414;--ink2:#5A5A56;--mist:#F3F3F2;--paper:#FFFFFF;--line:#DCDCD9;"
                "--mid:#9B9B96;--note-bg:#E9E9E6;--aksen:#F25C00;--aksen-teks:#A33F00;--alert-bg:#FFEFE3;--alert-text:#3B1B05;"
                "--frame:#000000;--k-bg:#141414;--k-ink:#F5F5F3;--k-ink2:#B9B9B4;--k-line:#333330;--k-track:#33332F}")
WARNA_GELAP = (":root{color-scheme:dark;--ink:#F3F3F1;--ink2:#B4B4AF;--mist:#0C0C0C;--paper:#171717;--line:#2D2D2B;"
               "--mid:#6F6F6A;--note-bg:#242422;--aksen:#FF7A1A;--aksen-teks:#FFA45E;--alert-bg:#2B1A0C;--alert-text:#FFD9B8;"
               "--frame:#000000;--k-bg:#1B1B1A;--k-ink:#F5F5F3;--k-ink2:#B9B9B4;--k-line:#343432;--k-track:#343431}")


def tema_gelap() -> bool:
    # Tema ditentukan oleh .streamlit/config.toml (theme.base). Pada pemuatan pertama,
    # st.context.theme hanya menebak dari mode gelap browser, sehingga bisa salah.
    dasar = st.get_option("theme.base")
    if dasar in ("light", "dark"):
        return dasar == "dark"
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def css_tema() -> str:
    palet = WARNA_GELAP if tema_gelap() else WARNA_TERANG
    return CSS_DASAR.replace("<style>", "<style>\n" + palet, 1)


def persen(p: float) -> str:
    return "<1%" if p < 0.005 else f"{p * 100:.0f}%"


@st.cache_resource(show_spinner="Memuat model, tunggu sebentar...")
def muat_model(folder: str) -> inf.Bundle:
    return inf.muat_bundle(Path(folder))


@st.cache_data(show_spinner=False, max_entries=16)
def analisis_cache(_bundle: inf.Bundle, versi: str, data: bytes) -> inf.Hasil:
    return inf.analisis(_bundle, data)


def tampilkan_gambar(img) -> None:
    try:
        st.image(img, width="stretch")
    except TypeError:  # Streamlit versi lama
        st.image(img, use_container_width=True)


def tampilkan_header() -> None:
    st.markdown(
        '<h1 class="judul judul--app">Cek penyakit kulit</h1>'
        '<p class="lede">Foto area kulit yang bermasalah, dekat dan terang. Model akan memberi '
        'perkiraan awal jenis penyakitnya, lengkap dengan penanda lokasinya.</p>',
        unsafe_allow_html=True,
    )


def tampilkan_tips() -> None:
    st.markdown(
        '<div class="tips">'
        '<p><b>Dekat dan fokus</b>Usahakan pakai mode makro atau ambil dari jarak sekitar 10 sampai 20 cm, satu area saja.</p>'
        '<p><b>Cahaya merata</b>Gunakan cahaya siang atau lampu terang. Hindari blitz langsung.</p>'
        '<p><b>Tanpa filter</b>Gunakan foto asli, tidak diedit, dan tidak diperkecil berlebihan.</p>'
        '</div>',
        unsafe_allow_html=True,
    )


def _ingat_sumber(nama: str) -> None:
    st.session_state["sumber"] = nama


def ambil_foto(n: int):
    """Tampilkan dua cara input. Mengembalikan (bytes, nama) atau (None, None)."""
    tab_folder, tab_kamera = st.tabs(["Pilih dari folder", "Foto dengan kamera"])
    with tab_folder:
        berkas = st.file_uploader(
            "Pilih foto", type=["jpg", "jpeg", "png", "webp"], key=f"unggah_{n}",
            on_change=_ingat_sumber, args=("unggah",), label_visibility="collapsed",
            help="Format JPG, PNG, atau WEBP.",
        )
        st.markdown('<p class="cap">Tarik foto ke kotak di atas atau klik Browse files. '
                    'Format JPG, PNG, atau WEBP.</p>', unsafe_allow_html=True)
    with tab_kamera:
        jepret = st.camera_input(
            "Ambil foto", key=f"kamera_{n}", on_change=_ingat_sumber, args=("kamera",),
            label_visibility="collapsed",
        )
        st.markdown('<p class="cap">Izinkan akses kamera saat browser menanyakannya.</p>',
                    unsafe_allow_html=True)

    pilihan = {"unggah": berkas, "kamera": jepret}
    terakhir = st.session_state.get("sumber")
    urutan = [terakhir] + [k for k in pilihan if k != terakhir] if terakhir in pilihan else list(pilihan)
    for kunci in urutan:
        f = pilihan[kunci]
        if f is not None:
            nama = getattr(f, "name", None) or "foto-kamera.jpg"
            return f.getvalue(), nama
    return None, None


def blok_peringatan_melanoma(b: inf.Bundle, h: inf.Hasil) -> str:
    pm = persen(h.p_mel)
    if h.top == b.idx_mel and h.status != "tidak_yakin":
        judul = f"Melanoma jadi kemungkinan utama ({pm})"
        isi = ("Melanoma bisa berbahaya bila terlambat ditangani. Segera periksakan ke dokter kulit, "
               "jangan menunggu hasil ini dipastikan.")
    else:
        judul = f"Ada peluang melanoma sebesar {pm}"
        isi = ("Melanoma bukan jawaban utama model, tetapi peluangnya melewati batas peringatan. "
               "Periksakan ke dokter, terutama bila lesi berubah bentuk, warna, atau ukuran.")
    return f'<div class="alert"><h3>{escape(judul)}</h3><p>{escape(isi)}</p></div>'


def blok_vonis(b: inf.Bundle, h: inf.Hasil) -> str:
    ambang_pct = b.ambang["kelas"] * 100
    if h.status == "kelas":
        meter = (f'<div class="meter" style="--w:{h.p_top * 100:.1f}%"><span></span>'
                 f'<i style="left:{ambang_pct:.0f}%"></i></div>'
                 f'<p class="meter-cap">Garis menandai batas yakin ({ambang_pct:.0f}%).</p>')
        return ('<div class="verdict">'
                f'<h2>{escape(b.nama[h.top])}</h2>'
                f'<p class="sub">Paling mirip menurut model, dengan keyakinan {persen(h.p_top)}.</p>'
                f'{meter}</div>')
    if h.status == "kelompok":
        urut = sorted(b.idx_grup, key=lambda i: -h.probs[i])
        baris = "".join(
            f'<li><span>{escape(b.nama[i])}</span><span>{persen(float(h.probs[i]))}</span></li>' for i in urut)
        return ('<div class="verdict">'
                '<h2>Mengarah ke radang atau infeksi kulit</h2>'
                f'<p class="sub">Model belum bisa memastikan jenisnya. Peluang gabungan empat kandidat ini {persen(h.p_grup)}.</p>'
                f'<ul class="kandidat">{baris}</ul>'
                '<p class="desc">Eksim, dermatitis atopik, psoriasis, dan infeksi jamur sering tampak mirip. '
                'Dokter perlu memeriksa langsung untuk memastikannya.</p></div>')
    return ('<div class="verdict">'
            '<h2>Belum bisa dipastikan</h2>'
            '<p class="sub">Model tidak cukup yakin pada foto ini.</p>'
            '<p class="desc">Coba foto ulang lebih dekat, lebih terang, dan fokus pada area yang bermasalah. '
            'Kulit normal juga biasanya berakhir di sini, karena model tidak punya kelas kulit sehat.</p></div>')


def blok_probabilitas(b: inf.Bundle, h: inf.Hasil) -> str:
    urut = sorted(range(len(b.nama)), key=lambda i: -h.probs[i])[:3]
    baris = []
    for rank, i in enumerate(urut):
        p = float(h.probs[i])
        kelas = ' class="top"' if rank == 0 else ""
        ket = f'<p class="ket">{escape(b.deskripsi[i])}</p>' if b.deskripsi[i] else ""
        baris.append(
            f'<li{kelas}><div class="r"><span>{escape(b.nama[i])}</span>'
            f'<span class="b"><i style="width:{p * 100:.1f}%"></i></span>'
            f'<span class="v">{persen(p)}</span></div>{ket}</li>')
    return f'<ul class="probs">{"".join(baris)}</ul>'


def keterangan_penanda(h: inf.Hasil, tampil: bool) -> str:
    if h.kotak is None:
        return "Tidak ada penanda: lesi tidak cukup jelas terpisah dari kulit di sekitarnya."
    if not tampil:
        return "Penanda disembunyikan."
    if h.sumber_kotak == "warna":
        tambahan = " Model sendiri belum yakin pada jenisnya." if h.status == "tidak_yakin" else ""
        return ("Penanda menunjukkan perkiraan lokasi lesi berdasarkan kontras warna dengan kulit "
                "sekitarnya." + tambahan)
    return ("Penanda ini perkiraan kasar dari area yang paling memengaruhi jawaban model (Grad-CAM). "
            "Bisa meleset, terutama bila di foto tidak ada lesi.")


def tampilkan_hasil(b: inf.Bundle, data: bytes, nama_berkas: str, n: int) -> None:
    try:
        img = inf.buka_gambar(data)
    except Exception:
        st.error("Berkas ini tidak bisa dibaca sebagai gambar. Pilih foto berformat JPG, PNG, atau WEBP.")
        return

    with st.spinner("Menganalisis foto..."):
        h = analisis_cache(b, b.versi, data)

    kiri, kanan = st.columns([1.1, 1], gap="large")
    with kiri:
        tampil = st.toggle("Tampilkan penanda area", value=True, key=f"penanda_{n}")
        ada_kotak = h.kotak is not None
        tampilkan_gambar(inf.gambar_penanda(img, h.kotak) if (tampil and ada_kotak) else img)
        st.markdown(f'<p class="cap">{escape(nama_berkas)}, {h.ukuran[0]} x {h.ukuran[1]} piksel.<br>'
                    f'{escape(keterangan_penanda(h, tampil))}</p>', unsafe_allow_html=True)
        if st.button("Hapus foto", key=f"hapus_{n}"):
            st.session_state["n"] = n + 1
            st.session_state.pop("sumber", None)
            st.rerun()

    with kanan:
        if h.peringatan_mel:
            st.markdown(blok_peringatan_melanoma(b, h), unsafe_allow_html=True)
        if h.catatan_foto:
            isi = "".join(f"<p>{escape(c)}</p>" for c in h.catatan_foto)
            st.markdown(f'<div class="note">{isi}</div>', unsafe_allow_html=True)
        st.markdown(blok_vonis(b, h), unsafe_allow_html=True)
        judul = "Tiga kemungkinan terdekat, hanya sebagai petunjuk" if h.status == "tidak_yakin" else "Tiga kemungkinan teratas"
        st.markdown(f'<p class="sec">{judul}</p>', unsafe_allow_html=True)
        st.markdown(blok_probabilitas(b, h), unsafe_allow_html=True)
        with st.expander("Detail teknis"):
            st.markdown(
                f"- Status: `{h.status}`\n"
                f"- Batas yakin kelas {b.ambang['kelas']}, kelompok {b.ambang['grup']}, melanoma {b.ambang['melanoma']}\n"
                f"- Sumber penanda: {h.sumber_kotak or 'tidak ada'}\n"
                f"- Waktu analisis: {h.detik:.1f} detik\n"
                f"- Model: EfficientNetV2-S, input {b.img_size} px")

    st.markdown(
        '<p class="legal">Alat ini dibuat untuk penelitian dan pembelajaran. Hasilnya perkiraan awal dari foto, '
        'bukan diagnosis medis. Untuk keluhan yang menetap, berubah, atau mengkhawatirkan, periksakan ke dokter.</p>',
        unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Cek penyakit kulit", page_icon="🩺", layout="wide")
    st.markdown(css_tema(), unsafe_allow_html=True)
    tampilkan_header()

    folder = inf.cari_folder_model(FOLDER_APP)
    if folder is None:
        st.error("File model belum ditemukan.")
        st.markdown(
            "Letakkan empat file ini di folder `model/` di samping `app.py`, lalu muat ulang halaman:\n"
            f"- `{inf.NAMA_MODEL}`\n- `ambang.json`\n- `class_names.json`\n- `config_v10.json`")
        st.stop()
    bundle = muat_model(str(folder))

    n = st.session_state.setdefault("n", 0)
    data, nama = ambil_foto(n)
    if data is None:
        tampilkan_tips()
        return
    tampilkan_hasil(bundle, data, nama, n)


if __name__ == "__main__":
    main()
