# Stadium CKD - AdaBoost

## Cara menjalankan (Windows)
Klik dua kali **jalankan.bat**. Pertama kali akan membuat lingkungan Python dan memasang library
(beberapa menit); setelah itu aplikasi langsung terbuka di browser (http://localhost:8501).

Lewat terminal VS Code:
```powershell
.\jalankan.bat
```
Manual (jika Python sudah ada di PATH):
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Isi folder
| File / folder | Fungsi |
|---|---|
| `jalankan.bat` | Peluncur sekali klik (membuat .venv, memasang library, menjalankan app) |
| `app.py` | Aplikasi Streamlit (7 menu: Dataset sampai Prediksi) |
| `updated_ckd_dataset_with_stages.csv` | Dataset contoh (pilih "Dataset contoh" di sidebar) |
| `analisis_ckd.py` | Kode analisis lengkap: EDA, preprocessing, AdaBoost, cross-validation (bertanda `# %%` per cell) |
| `output_ckd/` | Hasil jalankan `analisis_ckd.py`: grafik, data bersih, model, metrik |
| `requirements.txt` | Daftar library |
| `.streamlit/config.toml` | Tema aplikasi |

## Tampilan
- Latar animasi bertema data analytics: grid bergerak, widget grafik melayang (batang, garis, donat, regresi, histogram, heatmap, boxplot, tabel, jaringan simpul), simbol statistik yang naik pelan (μ, σ², R², p-value, AUC), dan aliran angka.
- Banner tiap halaman memuat grafik garis atau batang yang terus bergerak; pita stadium berpendar; ticker data di halaman Dataset menampilkan ringkasan dataset yang bergulir.
- Pengguna yang memilih mengurangi animasi di sistem operasinya (prefers-reduced-motion) otomatis mendapat tampilan statis.

- Evaluasi lengkap: confusion matrix, classification report, serta tabel TP, FP, FN, TN, sensitivitas, spesifisitas, presisi, dan NPV per stadium (one-vs-rest). Tabel yang sama disimpan skrip analisis di `output_ckd/tp_fp_fn_tn_per_kelas.csv`.

## Catatan
- `ckd_pred` dibuang otomatis (identik dengan `ckd_stage > 0`).
- Opsi **Buang fitur gfr** di sidebar: dengan `gfr` skor sangat tinggi, tanpa `gfr` turun tajam.
- Persentase hasil prediksi adalah skor relatif AdaBoost (tidak terkalibrasi): bandingkan antar stadium.
- Hasil prediksi bersifat edukasi, bukan diagnosis medis.
- Font Bricolage Grotesque dan Public Sans dimuat dari Google Fonts; tanpa internet dipakai font sistem.
