# Deteksi SMS Penipuan dan Promosi Berbahasa Indonesia

Final Project Machine Learning · Kelompok 15 · Informatika UPN “Veteran” Jawa Timur

| Anggota | NPM |
|---|---|
| Rico Satyadharma Putra Suryawan | 23081010257 |
| Muhamad Zaky Priambada Anugrah | 23081010004 |
| Thareeq Ziad Ramadhan | 23081010187 |

## Hasil eksperimen kelompok

K-NN mengklasifikasikan 218 dari 229 SMS uji dengan benar. Model ini memperoleh akurasi tertinggi (95,2%) dan F1-makro tertinggi (0,946) di antara empat model yang diuji.

Angka dan grafik di bawah berasal dari arsip eksperimen kelompok. Pada saat dokumentasi ini ditambahkan, modul evaluasi belum terhubung ke skrip pelatihan di cabang ini. Hasil tersebut belum direplikasi dari cabang ini.

| Model | Akurasi | Presisi makro | Recall makro | F1-makro | F1-makro validasi silang (rerata ± simpangan baku) |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes (implementasi mandiri) | 0,934 | 0,918 | 0,932 | 0,924 | 0,942 ± 0,019 |
| K-NN | 0,952 | 0,941 | 0,952 | 0,946 | 0,935 ± 0,011 |
| K-NN + SVD | 0,948 | 0,931 | 0,943 | 0,937 | 0,939 ± 0,017 |
| MLP | 0,934 | 0,923 | 0,928 | 0,925 | 0,945 ± 0,010 |

Pada uji McNemar dua sisi, perbedaan antara Naive Bayes dan masing-masing model pembanding tidak signifikan pada taraf 5% (K-NN, p = 0,2891, K-NN + SVD, p = 0,4531, dan MLP, p = 1,0000).

![Perbandingan F1-makro pada validasi silang dan data uji](results/figures/fig2_f1_comparison.png)

## Data dan rancangan pengujian

Dari 1.143 SMS, satu pesan duplikat dihapus. Data mencakup 568 SMS normal, 335 SMS penipuan, dan 239 SMS promosi. Pembagian terstratifikasi dengan seed 42 menghasilkan 913 SMS latih dan 229 SMS uji. Pencarian hiperparameter menggunakan GridSearchCV dengan validasi silang terstratifikasi lima lipatan pada data latih dan F1-makro sebagai kriteria pemilihan model.

## Menyiapkan data di macOS dan Linux

Jalankan perintah berikut dari direktori utama proyek.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.download_data
```

Lihat [keterangan dataset](data/README.md) untuk sumber dan pemeriksaan checksum. Perintah di atas hanya menyiapkan data. Untuk menguji apakah ketiga modul evaluasi dapat dimuat, jalankan perintah berikut.

```bash
python -c "from src.evaluation import evaluate, mcnemar; from src.visualization import save_figures; from src.error_analysis import save_errors"
```

## Berkas evaluasi

- [Metrik data uji](results/metrics_test.csv) dan [rincian eksperimen](results/metrics.json) memuat hasil per model, konfigurasi, dan perbandingan statistik.
- [Analisis kesalahan](results/error_analysis.csv) memuat label aktual dan prediksi untuk 20 SMS yang salah diklasifikasikan oleh setidaknya satu model. Teks asli SMS dihilangkan untuk menjaga privasi.
- [Distribusi kelas](results/figures/fig1_eda.png), [matriks kebingungan](results/figures/fig3_confusion.png), [pengaruh jumlah tetangga](results/figures/fig4_knn_k.png), [kurva pembelajaran](results/figures/fig5_learning_curve.png), dan [kurva loss MLP](results/figures/fig6_mlp_loss.png) melengkapi perbandingan model.

[Pembagian tugas kelompok](docs/pembagian_tugas.md)
