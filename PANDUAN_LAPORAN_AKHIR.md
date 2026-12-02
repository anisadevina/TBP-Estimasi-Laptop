# Panduan Penyusunan Laporan Akhir
## Proyek Data Mining: Estimasi Harga Laptop (Multiple Linear Regression, Decision Tree, Random Forest)

Dokumen ini berisi **poin wajib dan poin penting** yang harus tertulis di laporan akhir agar alur penelitian, penjelasan tiga algoritma, seluruh angka hasil, dan analisisnya konsisten dengan kode dan output proyek.

---

## 1. Peta Isi Laporan (Bab 1 s.d. Bab 5)

| Bab | Fokus Utama | File Pendukung yang Dipakai |
|---|---|---|
| **Bab 1. Pendahuluan** | Masalah variasi harga laptop, rumusan masalah (akurasi & algoritma terbaik), tujuan, batasan (920 baris, harga dalam INR) | `README.md` |
| **Bab 2. Tinjauan Pustaka** | Konsep Data Mining & CRISP-DM, regresi (*supervised learning*), teori 3 algoritma, metrik evaluasi (MAE, MSE, RMSE, R², MAPE) | — |
| **Bab 3. Metodologi** | Alur penelitian dari dataset sampai evaluasi, cleaning (27 koreksi), feature engineering (16 fitur), split 80:20, pipeline anti-*data leakage*, skenario tuning | `results/alur_metodologi.png`, `data/processed/cleaning_log.csv`, `data/processed/feature_lists.json` |
| **Bab 4. Hasil & Pembahasan** | Hasil tuning, perbandingan CV vs Data Test, pemilihan model terbaik, interpretasi fitur, analisis residual, error per segmen, contoh prediksi, & implementasi interface demo | `results/modeling/*.csv`, `results/modeling/best_params.json`, `results/modeling/figures/*.png`, `demo_prediksi.py` |
| **Bab 5. Kesimpulan & Saran** | Jawaban rumusan masalah, model terbaik + alasannya, keterbatasan penelitian, saran pengembangan | `DRAFT_BAB_4_MODELING_EVALUATION.md` |

---

## 2. Hal Penting yang Wajib Ditulis per Tahap

### A. Tahap Data & Preprocessing (untuk Bab 3)
Pastikan hal-hal berikut tertulis dengan angka yang tepat:
1. **Sumber & Target:** Dataset *Laptop Price and Specification Dataset* (Kaggle, Bera 2025) sebanyak **920 baris** dan **12 kolom awal**, dengan target **`Price` dalam Rupee India (INR)** (tidak dikonversi ke IDR).
2. **Alasan Fitur Dikeluarkan:**
   - `Model` tidak dipakai karena terlalu spesifik (terlalu banyak kategori unik) sehingga membuat model menghafal nama seri alih-alih pola spesifikasi.
   - `Rating` tidak dipakai karena banyak nilai kosong dan skalanya tidak seragam.
3. **Data Cleaning:** Ada **27 koreksi manual** yang terverifikasi dan tercatat di `cleaning_log.csv` (8 koreksi RAM/Storage/CPU/GPU, 5 pemulihan info GPU yang bergeser ke kolom `Display`, dan 14 perbaikan nilai `OS`). Outlier harga laptop mahal **tidak dihapus** karena merupakan data produk valid.
4. **Feature Engineering:** Teks spesifikasi dipecah menjadi **16 fitur input**:
   - **8 fitur numerik:** `RAM_GB`, `Storage_GB`, `CPU_Cores`, `CPU_Threads`, `VRAM_GB`, `Screen_Size`, `Touchscreen`, `Aspect_Ratio`.
   - **8 fitur kategorikal:** `RAM_Type`, `CPU_Brand`, `CPU_Class`, `GPU_Brand`, `GPU_Model`, `GPU_Type`, `OS`, `Warranty`.
   - Setelah *One-Hot Encoding*, 16 fitur menjadi **116 kolom fitur** angka.
5. **Pembagian Data & Anti-Data Leakage:**
   - Split **80:20** (`random_state=42`) → **736 baris data latih** dan **184 baris data uji**.
   - Imputer (median untuk numerik, modus untuk kategorikal), One-Hot Encoder, dan *StandardScaler* digabung dalam `Pipeline` dan **di-fit hanya pada data latih** (dan di-fit ulang di setiap fold CV).

> **Gambar yang dipasang di Bab 3:** `results/alur_metodologi.png`

---

### B. Penjelasan 3 Algoritma yang Wajib Ada (untuk Bab 2 & Bab 3)

Di laporan, tiap algoritma sebaiknya dijelaskan: **(1) cara kerja singkat, (2) perlakuan scaling, (3) hyperparameter yang dituning + hasil terbaiknya, dan (4) kelebihan/kekurangannya di data laptop.**

#### 1. Multiple Linear Regression (MLR) — *Baseline Model*
- **Cara kerja:** Memodelkan hubungan linier antara seluruh fitur input (`X`) dan target harga (`Price`) melalui persamaan garis hiperbidang dengan bobot koefisien di setiap fitur.
- **Perlu StandardScaler?** **Ya.** Karena rentang nilai fitur numerik sangat berbeda (misal `Storage_GB` ratusan/ribuan vs `Touchscreen` 0/1), scaling wajib agar koefisien stabil dan sebanding.
- **Tuning (`best_params.json`):** `fit_intercept: True` (sebagai baseline tanpa tuning kompleks).
- **Poin penting di hasil:**
  - *Overfitting gap* paling kecil (**0,0736**: Train R² `0,8898` vs Test R² `0,8162`).
  - Koefisiennya bisa diinterpretasikan langsung (file `koefisien_mlr.csv`), terlihat GPU kelas atas (seperti `RTX 3500`, `RTX 4090`, `RTX 3080 Ti`) memberi bobot positif paling besar.
  - **Kelemahan di kasus ini:** Gagal menangkap hubungan non-linier antar-komponen dan memiliki **MAPE tertinggi (20,57%)**, artinya kesalahan persentasenya cukup besar terutama di segmen harga murah–menengah.

#### 2. Decision Tree Regressor — *Model Non-Linear Tunggal*
- **Cara kerja:** Memecah data secara berulang menjadi cabang aturan (*if-then*) berdasarkan fitur yang paling mampu menurunkan variansi/error (MSE) harga.
- **Perlu StandardScaler?** **Tidak.** Model berbasis pohon hanya membandingkan ambang batas (*threshold*) nilai fitur sehingga tidak terpengaruh skala angka.
- **Ruang tuning & parameter terbaik (`best_params.json`):**
  - Diuji: `max_depth` `[3, 5, 7, 10, 15, None]`, `min_samples_split` `[2, 5, 10]`, `min_samples_leaf` `[1, 2, 4, 8]`.
  - Terpilih: `max_depth = 15`, `min_samples_leaf = 2`, `min_samples_split = 10`.
- **Poin penting di hasil:**
  - Paling lemah di validasi silang (**CV RMSE = 32.131,66 INR**, CV R² = `0,7505`) dan memiliki MAE data uji tertinggi (**17.516,70 INR**).
  - **Penyebab:** Satu pohon tunggal memiliki *high variance* (sensitif terhadap perubahan sampel data latih) dan pemecahannya kaku (prediksi berupa nilai rata-rata daun yang bertangga).

#### 3. Random Forest Regressor — *Model Ensemble Utama (Terpilih)*
- **Cara kerja:** Menggabungkan banyak pohon keputusan (*bagging / bootstrap aggregating*) yang dilatih pada sampel data acak dan subset fitur acak (`max_features`), lalu merata-ratakan hasil prediksinya.
- **Perlu StandardScaler?** **Tidak.**
- **Ruang tuning & parameter terbaik (`best_params.json`):**
  - Diuji: `n_estimators` `[200, 400]`, `max_depth` `[None, 15]`, `min_samples_leaf` `[1, 2, 4]`, `max_features` `[0.5, 'sqrt']`.
  - Terpilih: `n_estimators = 400`, `max_depth = 15`, `max_features = 'sqrt'`, `min_samples_leaf = 1`.
- **Poin penting di hasil:**
  - Mengatasi kelemahan Decision Tree tunggal sehingga **CV RMSE turun drastis dari 32.131 ke 27.460,39 INR**.
  - Menang di **CV RMSE (27.460,39)**, **Test MAE (16.067,54)**, dan **Test MAPE (17,22%)**.
  - Masih menunjukkan *overfitting gap* (`Train R² 0,9716` vs `Test R² 0,7405`) karena ukuran dataset hanya 920 baris dan ada laptop flagship yang harganya jauh di atas rata-rata.

---

## 3. Semua Angka Hasil yang Wajib Dimasukkan (untuk Bab 4)

### Tabel 1: Hasil 5-Fold Cross Validation (Dasar Pemilihan Model Terbaik)
*(Sumber: `results/modeling/model_cv_results.csv`)*

| Model | CV RMSE (INR) | Std Dev CV RMSE | CV R² | Peringkat CV |
|---|---:|---:|---:|---:|
| **Random Forest** | **27.460,39** | 5.555,61 | **0,8169** | **1 (Terpilih)** |
| Multiple Linear Regression | 28.956,73 | 5.155,75 | 0,7905 | 2 |
| Decision Tree | 32.131,66 | 6.289,78 | 0,7505 | 3 |

> **Kalimat penting yang wajib ditulis:** Pemilihan model terbaik ditentukan berdasarkan **CV RMSE terendah pada data latih (5-fold CV)**, bukan berdasarkan skor data uji, agar pemilihan model objektif dan tidak bias.

---

### Tabel 2: Hasil Evaluasi pada Data Uji (184 Baris) & Indikator Overfitting
*(Sumber: `results/modeling/model_evaluation.csv`)*

| Model | Train R² | Test MAE (INR) | Test MSE (INR²) | Test RMSE (INR) | Test R² | Test MAPE | Gap R² (Train−Test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0,9716 | **16.067,54** | 1.582.468.560,28 | 39.780,25 | 0,7405 | **17,22%** | 0,2311 |
| **Multiple Linear Regression** | 0,8898 | 16.887,96 | **1.121.020.478,16** | **33.481,64** | **0,8162** | 20,57% | **0,0736** |
| **Decision Tree** | 0,9225 | 17.516,70 | 1.403.504.936,52 | 37.463,38 | 0,7698 | 19,74% | 0,1527 |

---

### Analisis Wajib: Mengapa Pemenang per Metrik Berbeda? (Nilai Plus Saat Dinilai Dosen!)
*(Sumber: `results/modeling/pemenang_per_metrik.csv`)*

| Metrik | Model Pemenang | Nilai |
|---|---|---|
| **CV RMSE** | Random Forest | 27.460,39 INR |
| **Test MAE** | Random Forest | 16.067,54 INR |
| **Test MAPE** | Random Forest | 17,22% |
| **Test RMSE** | Multiple Linear Regression | 33.481,64 INR |
| **Test R²** | Multiple Linear Regression | 0,8162 |

**Yang wajib dijelaskan di laporan tentang perbedaan ini:**
1. **Random Forest** lebih unggul untuk rata-rata prediksi harian (**Test MAE** dan **Test MAPE** terkecil) serta paling stabil di validasi silang (**CV RMSE** terbaik).
2. **Multiple Linear Regression** unggul di **Test RMSE** dan **Test R²** karena metrik RMSE/MSE mengkuadratkan selisih error. Pada data uji terdapat beberapa laptop berharga sangat tinggi (ekstrem). Model berbasis pohon seperti Random Forest **tidak dapat melakukan ekstrapolasi** melampaui rentang nilai pada data latih, sehingga error besar pada sedikit laptop termahal tersebut langsung mengangkat nilai RMSE dan menurunkan R² Random Forest di data uji.

---

### Poin Analisis Lanjutan yang Harus Ada di Bab 4

1. **Fitur Paling Berpengaruh (*Permutation Feature Importance* — `feature_importance.csv`):**
   - Diukur dari seberapa besar **kenaikan RMSE** jika nilai suatu fitur diacak.
   - **Pada Random Forest (model terbaik):** Top 5 fitur terpenting adalah `RAM_GB` (+6.861), `CPU_Class` (+5.873), `GPU_Brand` (+3.565), `CPU_Cores` (+2.748), dan `GPU_Model` (+2.543).
   - **Pada Decision Tree:** `RAM_GB` (+29.812), `GPU_Brand` (+10.375), `VRAM_GB` (+8.995), `CPU_Cores` (+7.365).
   - **Pada MLR:** `GPU_Brand` (+37.840), `GPU_Model` (+22.908), `RAM_GB` (+8.022), `CPU_Class` (+7.654).
   - *Catatan:* Jelaskan bahwa *feature importance* menunjukkan seberapa besar model bergantung pada fitur tersebut untuk memprediksi, **bukan hubungan sebab-akibat langsung**.

2. **Analisis Error per Segmen Harga (`error_per_segmen.csv` — Model Terbaik Random Forest):**

   | Segmen | MAE (INR) | MAPE | Interpretasi Wajib |
   |---|---:|---:|---|
   | **Q1 (Termurah)** | 6.262,6 | 25,2% | Nominal selisih paling kecil, tapi persentase (MAPE) tinggi karena harga dasarnya murah. |
   | **Q2 (Menengah Bawah)** | 6.802,0 | 12,9% | Prediksi relatif stabil. |
   | **Q3 (Menengah Atas)** | 8.952,5 | **11,6%** | Segmen dengan akurasi persentase terbaik. |
   | **Q4 (Termahal/Flagship)** | **42.264,8** | 19,0% | Error nominal paling besar karena variasi harga laptop premium sangat lebar dan jumlah sampelnya sedikit. |

3. **Contoh Prediksi Nyata (`contoh_prediksi.csv`):**
   Sertakan minimal 3–5 contoh dari `contoh_prediksi.csv` (misalnya Laptop Core Ultra 7 / Intel Arc: aktual `174.490 INR`, prediksi `177.366 INR`, selisih hanya `1,6%`; serta kasus Core i5 / Iris Xe: aktual `59.900 INR`, prediksi `72.653 INR`, selisih `21,3%`) sebagai bukti bahwa model sudah bisa dipakai memprediksi data baru.

### C. Subbab Implementasi Interface Demonstrasi (`demo_prediksi.py`)
Untuk melengkapi tahap *Deployment* / demonstrasi di akhir **Bab 4** (atau subbab tersendiri **Implementasi Prototipe**), jelaskan aplikasi interaktif yang dibangun menggunakan **Streamlit**:
1. **Nama file & cara menjalankan:** `demo_prediksi.py`, dijalankan dengan perintah `streamlit run demo_prediksi.py`.
2. **Alur penggunaan (3 langkah):**
   - **Langkah 1 — Pilih Contoh Cepat atau Atur Spesifikasi:** tersedia 4 tombol preset (*Pelajar*, *Laptop Kerja*, *Gaming*, *Flagship*) untuk pengisian otomatis serta input manual spesifikasi utama dan detail lanjutan (CPU, RAM, Storage, GPU, Layar, OS, Garansi).
   - **Langkah 2 — Pilih Algoritma:** pengguna dapat memilih 1 model saja atau membandingkan **Random Forest**, **Multiple Linear Regression**, dan **Decision Tree** secara bersamaan.
   - **Langkah 3 — Jalankan Demo Prediksi:** hasil baru ditampilkan di panel hasil setelah tombol **Jalankan Demo Prediksi** ditekan agar pengguna tidak melewatkan perubahan input.
3. **Output yang ditampilkan di interface:**
   - Estimasi harga utama dalam **INR** (disertai opsi konversi referensi **IDR**).
   - Rentang estimasi berdasarkan **± MAE data uji** dan kategori segmen harga (**Q1–Q4**).
   - Grafik batang dan tabel perbandingan prediksi antar-algoritma beserta **R² uji**.
   - Daftar **3 laptop dengan spesifikasi paling mirip** dari dataset asli sebagai pembanding.
4. **Saran lampiran tangkapan layar (*screenshot*) di laporan:**
   - **Gambar 4.5 (Tampilan Pengaturan & Preset):** tangkapan layar saat salah satu tombol contoh (misalnya *Laptop Kerja*) dipilih.
   - **Gambar 4.6 (Hasil Estimasi & Perbandingan Algoritma):** tangkapan layar panel kanan setelah tombol *Jalankan Demo Prediksi* diklik, menampilkan estimasi harga dan grafik perbandingan 3 algoritma.

---

## 4. Daftar Gambar (`figures/`) & Rujukan Penempatannya

Setiap gambar di bawah ini **harus dirujuk di dalam paragraf** (misal: *"Seperti ditunjukkan pada Gambar 4.1..."*), jangan hanya ditempel tanpa penjelasan.

| No. Gambar | File Gambar | Merujuk ke Bagian / Tabel | Isi Grafik & Poin yang Wajib Dijelaskan |
|---|---|---|---|
| **Gambar 3.1** | `results/alur_metodologi.png` | **Bab 3 (Metodologi Penelitian)** | Diagram alur 9 langkah: dari 920 baris data → EDA → praproses & feature engineering → split 80:20 → pipeline → GridSearchCV 5-fold pada 3 model → pemilihan model terbaik → evaluasi uji → kesimpulan. |
| **Gambar 4.1** | `results/modeling/figures/aktual_vs_prediksi.png` | **Bab 4.2 (Evaluasi Model)** & **Tabel 4.2** | 3 *scatter plot* **Harga Aktual vs Harga Prediksi** dengan garis putus-putus ideal `y = x`. Jelaskan bahwa pada harga `< 150.000 INR` titik menempel rapat di garis `y = x`, sedangkan pada laptop ekstrem termahal (`~600.000 INR`) semua model memprediksi jauh di bawah harga asli (*underprediction*). |
| **Gambar 4.2** | `results/modeling/figures/perbandingan_model.png` | **Bab 4.3 (Perbandingan Model)** & **Tabel 4.2 / 4.3** | Terdiri dari 2 grafik: *(kiri)* perbandingan bar **MAE & RMSE** data uji dalam INR, dan *(kanan)* perbandingan **R²** data uji (`0,8162` MLR, `0,7698` DT, `0,7405` RF). Jelaskan bahwa MAE Random Forest paling rendah, tetapi RMSE & R² data test dimenangkan MLR. |
| **Gambar 4.3** | `results/modeling/figures/feature_importance.png` | **Bab 4.5.2 (Pengaruh Spesifikasi Hardware)** | 3 grafik batang horizontal **Permutation Importance** (kenaikan RMSE jika fitur diacak). Jelaskan bahwa **MLR** paling bergantung pada `GPU_Brand` dan `GPU_Model`, sedangkan **Decision Tree** dan **Random Forest** menempatkan `RAM_GB`, `CPU_Class`, `GPU_Brand`, dan `CPU_Cores` sebagai fitur teratas. |
| **Gambar 4.4** | `results/modeling/figures/residual.png` | **Bab 4.5.3 (Analisis Residual & Segmen Harga)** & **Tabel 4.4** | 3 plot **Residual (`prediksi − aktual`) terhadap Harga Aktual** dengan garis nol. Jelaskan bahwa error berkumpul dekat `0` pada laptop murah–menengah, lalu melebar negatif pada laptop mahal (`> 200.000 INR`), mencapai sekitar `-410.000 INR` pada outlier termahal di Random Forest. |

### Contoh Kalimat Rujukan Gambar Siap Pakai
- **Rujukan Gambar 3.1:** *"Tahapan penelitian secara keseluruhan dirangkum pada **Gambar 3.1**, mulai dari pengambilan dataset 920 baris hingga evaluasi model dan penarikan kesimpulan."*
- **Rujukan Gambar 4.1:** *"Berdasarkan plot sebaran aktual terhadap prediksi pada **Gambar 4.1**, seluruh model memprediksi dengan akurat pada rentang harga umum (`< 150.000 INR`), namun cenderung melakukan underprediction pada laptop flagship ekstrem (`600.000 INR`)."*
- **Rujukan Gambar 4.2:** *"Perbandingan visual metrik akurasi ketiga algoritma pada data uji disajikan pada **Gambar 4.2**, yang memperlihatkan Random Forest meraih MAE terkecil sementara Multiple Linear Regression unggul pada RMSE dan R²."*
- **Rujukan Gambar 4.3:** *"Hasil uji Permutation Importance pada **Gambar 4.3** menunjukkan bahwa kapasitas RAM (`RAM_GB`), kelas prosesor (`CPU_Class`), dan merek/model GPU (`GPU_Brand`, `GPU_Model`) merupakan penentu utama prediksi harga."*
- **Rujukan Gambar 4.4:** *"Pola sebaran kesalahan pada **Gambar 4.4** mengonfirmasi bahwa nilai residual stabil di sekitar nol pada segmen harga rendah–menengah dan melebar negatif pada segmen harga tinggi."*

---

## 5. Poin Wajib di Bab 5 (Kesimpulan & Saran)

### Kesimpulan (harus menjawab langsung Rumusan Masalah)
1. **Performa & Model Terbaik:** Dari tiga algoritma yang diuji, **Random Forest Regressor** adalah model terbaik berdasarkan **CV RMSE terendah (27.460,39 INR)**, **Test MAE terendah (16.067,54 INR)**, dan **Test MAPE terendah (17,22%)**, sementara **Multiple Linear Regression** tetap kompetitif dengan **Test R² tertinggi (0,8162)** dan overfitting terendah.
2. **Fitur Penentu Harga:** Spesifikasi hardware sangat berpengaruh terhadap harga, terutama **kapasitas RAM (`RAM_GB`)**, **kelas prosesor (`CPU_Class` / `CPU_Cores`)**, dan **spesifikasi GPU (`GPU_Brand`, `GPU_Model`, `VRAM_GB`)**.
3. **Pola Error:** Model paling akurat pada segmen laptop menengah (**Q2–Q3**, MAPE ~11,6%–12,9%) dan paling besar kesalahannya di segmen termahal (**Q4**, MAE 42.264,8 INR).

### Keterbatasan & Saran (Wajib Ditulis)
- **Keterbatasan:**
  1. Ukuran dataset kecil (**920 baris**) memicu *overfitting* pada model pohon (Train R² `0,97` vs Test R² `0,74`).
  2. Sampel laptop premium/flagship (Q4) terbatas sehingga akurasi di segmen harga tinggi menurun.
  3. Harga dalam **INR** (pasar India pada periode pengumpulan dataset), bukan harga pasar Indonesia terkini.
  4. Fitur penting di pasar nyata seperti merek laptop (*brand prestige*), kualitas layar (refresh rate/OLED), bahan bodi, atau tahun rilis belum tersedia sebagai kolom terstruktur.
- **Saran Pengembangan:**
  1. Menambah jumlah data khususnya pada segmen laptop kelas atas (Q4).
  2. Menambahkan fitur baru seperti *brand laptop*, generasi tahun rilis, atau *refresh rate* layar.
  3. Mencoba algoritma *gradient boosting* (seperti XGBoost / LightGBM) atau teknik regularisasi untuk menekan *overfitting*.
