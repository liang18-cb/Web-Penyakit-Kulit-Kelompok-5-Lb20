# Cek penyakit kulit (localhost)

## Susunan folder

```
cek-kulit/
  app.py
  inferensi.py
  requirements.txt
  .streamlit/config.toml
  model/
    v10_320_degradasi.keras
    ambang.json
    class_names.json
    config_v10.json
```

Empat file di `model/` berasal dari `paket_web_final.zip` hasil Kaggle.

## Menjalankan di VS Code (Windows PowerShell)

Buka folder `cek-kulit` yang berisi `app.py`, buka terminal, lalu jalankan satu per satu:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Browser akan terbuka di http://localhost:8501.

## Catatan

- Muat model pertama kali butuh beberapa detik. Setelah itu cepat.
- Kamera berfungsi di localhost. Izinkan akses kamera saat browser menanyakannya.
- Warna hitam dan oranye. Tampilan mengikuti tema terang atau gelap yang aktif di Streamlit, dan keduanya tetap terbaca.
- Kalau model gagal dimuat karena versi, jalankan `.venv\Scripts\python.exe -m pip install keras==3.13.2`.
- Batas keyakinan ada di `model/ambang.json` (kelas 0,80, kelompok 0,85, melanoma 0,60). Simpan perubahan lalu muat ulang halaman.
- Penanda area selalu dicoba untuk setiap foto. Pertama dicari dari kontras warna lesi dengan kulit sekitarnya. Kalau tidak cukup jelas, dipakai Grad-CAM sebagai perkiraan kasar, termasuk saat model belum yakin.
