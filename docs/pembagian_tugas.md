# Pembagian Tugas dan Rencana Commit

| Anggota | Peran | Tanggung jawab | File/commit utama |
|---|---|---|---|
| Rico Satyadharma Putra Suryawan (23081010257) | Perancang eksperimen & pengelola data; penulis artikel (koordinator) | Studi literatur, pemilihan dataset & etika data, pra-pemrosesan, EDA, penyusunan artikel dan finalisasi | `src/config.py`, `src/download_data.py`, `src/preprocess.py`, `data/README.md`, bagian Pendahuluan & Metodologi |
| Muhamad Zaky Priambada Anugrah (23081010004) | Programmer model & pipeline Python | Implementasi Naive Bayes dari nol + unit test, pipeline K-NN/K-NN+SVD/MLP, tuning GridSearchCV | `src/naive_bayes_scratch.py`, `tests/`, `model_specs()` di `src/run_experiments.py`, Tinjauan Pustaka |
| Thareq Ziad Ramadhan (23081010187) | Penguji & evaluator | Metrik, confusion matrix, learning curve, uji McNemar, ablasi, analisis kesalahan, grafik, README & uji reprodusibilitas | bagian evaluasi/grafik di `src/run_experiments.py`, `results/`, `README.md`, Hasil & Pembahasan |

Semua anggota: membaca seluruh artikel sebelum dikumpulkan dan menulis laporan refleksi masing-masing.

## Urutan commit yang disarankan (agar riwayat kontribusi tercatat)
1. Rico — `chore: struktur repo, config, requirements, .gitignore`
2. Rico — `feat: unduh dataset dengan verifikasi checksum`
3. Rico — `feat: pra-pemrosesan teks SMS dan normalisasi kata tidak baku`
4. Zaky — `feat: Multinomial Naive Bayes dari nol`
5. Zaky — `test: bandingkan NB scratch dengan scikit-learn`
6. Zaky — `feat: pipeline dan grid tuning K-NN, K-NN+SVD, MLP`
7. Thareq — `feat: evaluasi metrik, confusion matrix, McNemar`
8. Thareq — `feat: learning curve, kurva loss MLP, analisis kesalahan`
9. Thareq — `docs: README dan hasil eksperimen`
10. Rico — `docs: tautan artikel dan pembagian tugas`

Setiap anggota melakukan commit dari akun GitHub masing-masing (bukan satu akun untuk semua).
