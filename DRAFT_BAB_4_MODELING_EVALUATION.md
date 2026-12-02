# BAB IV: PEMODELAN DAN EVALUASI (MODELING & EVALUATION)

## 4.1 Tahap Pemodelan (Modeling)

Tahap pemodelan bertujuan untuk membangun model *machine learning* bertipe regresi yang mampu mengestimasi harga laptop berdasarkan spesifikasi perangkat keras (*hardware*). Proyek ini membandingkan tiga algoritma dengan karakteristik pendekatan yang berbeda:
1. **Multiple Linear Regression (MLR):** Digunakan sebagai model *baseline* (patokan dasar) yang mengasumsikan korelasi linier antara fitur input dan variabel target `Price`. Model ini membutuhkan proses standardisasi numerik (*StandardScaler*).
2. **Decision Tree Regressor:** Model non-linear berbasis pohon keputusan tunggal yang membagi ruang data berdasarkan serangkaian aturan (*if-then rules*) untuk meminimalkan *variance/error*.
3. **Random Forest Regressor:** Model *ensemble learning* berbasis *bagging* (Bootstrap Aggregating) yang menggabungkan ratusan pohon keputusan untuk mengurangi kecenderungan variansi tinggi (*overfitting*) pada pohon tunggal.

### 4.1.1 Desain Pipeline dan Pencegahan Kebocoran Data (Data Leakage)
Seluruh proses pemodelan mengintegrasikan tahapan *preprocessing* dan algoritma estimator ke dalam satu kesatuan `Pipeline` Scikit-Learn:
- **Fitur Numerik (8 fitur):** Diimputasi menggunakan nilai *median*, kemudian untuk algoritma MLR diterapkan *StandardScaler*.
- **Fitur Kategorikal (8 fitur):** Diimputasi menggunakan nilai modus (*most frequent*), dilanjutkan dengan *One-Hot Encoding* (`handle_unknown='ignore'`).
- **Skema Validasi:** Pembagian dataset menggunakan rasio **80% data latih (736 baris)** dan **20% data uji (184 baris)** dengan parameter `random_state=42`. Transformasi *preprocessing* hanya di-`fit` pada data latih di setiap fold untuk menjamin tidak terjadi *data leakage*.

### 4.1.2 Optimasi Hyperparameter (Hyperparameter Tuning)
Optimasi parameter dilakukan menggunakan teknik **GridSearchCV** yang dipadukan dengan **5-Fold Cross-Validation** berbasis metrik evaluasi **Root Mean Squared Error (RMSE)** terendah.

**Tabel 4.1 Ruang Pencarian dan Hyperparameter Terbaik Hasil Tuning**

| Algoritma | Parameter yang Diuji | Nilai Terbaik Terpilih |
| :--- | :--- | :--- |
| **Multiple Linear Regression** | `fit_intercept: [True]` | `fit_intercept: True` |
| **Decision Tree** | `max_depth: [3, 5, 7, 10, 15, None]`<br>`min_samples_split: [2, 5, 10]`<br>`min_samples_leaf: [1, 2, 4, 8]` | `max_depth: 15`<br>`min_samples_leaf: 2`<br>`min_samples_split: 10` |
| **Random Forest** | `n_estimators: [200, 400]`<br>`max_depth: [None, 15]`<br>`min_samples_leaf: [1, 2, 4]`<br>`max_features: [0.5, 'sqrt']` | `n_estimators: 400`<br>`max_depth: 15`<br>`max_features: 'sqrt'`<br>`min_samples_leaf: 1` |

---

## 4.2 Evaluasi Model (Model Evaluation)

Evaluasi dilakukan untuk mengukur tingkat akurasi prediksi harga laptop (dalam mata uang INR) menggunakan data pengujian (*testing set*) yang belum pernah dilihat sebelumnya oleh model. Metrik evaluasi yang digunakan mencakup:
- **Mean Absolute Error (MAE):** Mengukur rata-rata selisih absolut antara harga aktual dan harga prediksi.
- **Mean Squared Error (MSE):** Mengukur rata-rata kuadrat selisih error, memberikan penalti besar terhadap prediksi yang meleset jauh.
- **Root Mean Squared Error (RMSE):** Akar dari MSE, menyajikan interpretasi error dalam satuan mata uang yang sama (INR).
- **R-Squared ($R^2$):** Mengukur proporsi variansi target yang berhasil dijelaskan oleh fitur-fitur independen.
- **Mean Absolute Percentage Error (MAPE):** Mengukur rata-rata persentase kesalahan relatif terhadap harga aktual.

**Tabel 4.2 Hasil Evaluasi Kinerja Model pada Data Uji (Testing Set)**

| Model | MAE (INR) | MSE ($\text{INR}^2$) | RMSE (INR) | $R^2$ Data Uji | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **16.067,54** | $1,582 \times 10^9$ | 39.780,25 | 0,7405 | **17,22%** |
| **Multiple Linear Regression** | 16.887,96 | **$1,121 \times 10^9$** | **33.481,64** | **0,8162** | 20,57% |
| **Decision Tree** | 17.516,70 | $1,403 \times 10^9$ | 37.463,38 | 0,7698 | 19,74% |

Sebaran kesesuaian antara harga aktual dan hasil prediksi pada data uji ditunjukkan pada **Gambar 4.1**. Pada rentang harga umum (di bawah 150.000 INR), titik-titik prediksi pada ketiga model mengumpul rapat mengikuti garis diagonal ideal `y = x`. Namun, pada observasi laptop kelas ekstrem termahal (sekitar 600.000 INR), seluruh model cenderung memprediksi di bawah harga sebenarnya (*underprediction*).

![Aktual vs Prediksi](results/modeling/figures/aktual_vs_prediksi.png)
*Gambar 4.1 Perbandingan Harga Aktual terhadap Harga Prediksi pada Data Uji (`results/modeling/figures/aktual_vs_prediksi.png`)*

---

## 4.3 Perbandingan Model (Model Comparison)

Untuk melihat stabilitas generalisasi model secara objektif, perbandingan tidak hanya berpatokan pada data uji, melainkan juga meninjau performa pada tahap *Cross-Validation* dan selisih performa antara data latih dan data uji (*overfitting gap*). Visualisasi perbandingan metrik pada data uji disajikan pada **Gambar 4.2**.

**Tabel 4.3 Tabel Komparasi Menyeluruh Kinerja Model**

| Model | CV RMSE (INR) | CV $R^2$ | Train $R^2$ | Test $R^2$ | Gap $R^2$ (Train - Test) | Test MAE (INR) | Test MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | **27.460,39** | **0,8169** | 0,9716 | 0,7405 | 0,2311 | **16.067,54** | **17,22%** |
| **Multiple Linear Regression** | 28.956,73 | 0,7905 | 0,8898 | **0,8162** | **0,0736** | 16.887,96 | 20,57% |
| **Decision Tree** | 32.131,66 | 0,7505 | 0,9225 | 0,7698 | 0,1527 | 17.516,70 | 19,74% |

![Perbandingan Model](results/modeling/figures/perbandingan_model.png)
*Gambar 4.2 Perbandingan MAE, RMSE, dan $R^2$ Ketiga Model pada Data Uji (`results/modeling/figures/perbandingan_model.png`)*

---

## 4.4 Pemilihan Model Terbaik (Best Model Selection)

Berdasarkan pertimbangan ilmiah dan metodologis, model yang dinobatkan sebagai **model terbaik adalah Random Forest Regressor**. Alasan pemilihan ini didasarkan pada:
1. **Performa Validasi Silang (Cross-Validation) Terbaik:** Random Forest menghasilkan rata-rata nilai **CV RMSE terendah (27.460,39 INR)** serta nilai **CV $R^2$ tertinggi (0,8169)**. Metrik CV merupakan indikator yang paling objektif dan tidak bias terhadap variasi acak pembagian data uji tunggal.
2. **Deviasi Relatif Terkecil:** Random Forest menghasilkan nilai **MAE terendah (16.067,54 INR)** dan nilai **MAPE terendah (17,22%)**, yang berarti rata-rata penyimpangan prediksi model ini secara persentase adalah yang paling presisi dibanding model lainnya.

Model terbaik ini disimpan dalam format biner terkompresi `best_model.joblib` untuk keperluan demonstrasi maupun penerapan di masa mendatang.

---

## 4.5 Analisis dan Pembahasan (Analysis and Discussion)

### 4.5.1 Mengapa Performa Antar-Algoritma Berbeda?
- **Keunggulan Ensemble:** Decision Tree tunggal memiliki kinerja paling rendah (CV RMSE 32.131,66 INR) karena rentan membelah data secara kaku pada fitur tertentu (*high variance*). Random Forest mengatasi kelemahan ini dengan membangun 400 pohon dari sampel data acak serta memilih subset fitur secara acak (`max_features='sqrt'`), sehingga prediksi rata-rata menjadi jauh lebih stabil.
- **Karakteristik Linear Regression:** Meskipun sederhana, MLR memiliki *overfitting gap* paling kecil (0,0736) dan $R^2$ uji yang tinggi (0,8162). Namun, MLR memiliki kelemahan pada nilai MAPE yang tinggi (20,57%), karena model linier tidak mampu memodelkan interaksi non-linier kompleks seperti peningkatan nilai jual GPU tertentu yang hanya terjadi jika didukung oleh kapasitas RAM dan tipe prosesor tertentu.

### 4.5.2 Pengaruh Spesifikasi Hardware terhadap Harga Laptop
Berdasarkan uji *Permutation Feature Importance* sebagaimana ditampilkan pada **Gambar 4.3**, fitur perangkat keras terbukti memiliki pengaruh signifikan terhadap penetapan harga:
1. **Kapasitas RAM (`RAM_GB`):** Menjadi fitur paling dominan pada model pohon. Pengacakan nilai RAM menyebabkan lonjakan RMSE terbesar (mencapai 29.812 INR pada Decision Tree dan 6.861 INR pada Random Forest).
2. **Spesifikasi Kartu Grafis (`GPU_Brand`, `GPU_Model`, `VRAM_GB`):** Berdasarkan analisis bobot koefisien linier dan *Permutation Importance* MLR, merek/model GPU menjadi penentu utama harga (diikuti kontribusi positif besar dari GPU kelas *workstation/gaming* seperti NVIDIA RTX 3500, RTX 4090, dan RTX 3080 Ti).
3. **Kelas dan Inti Prosesor (`CPU_Class`, `CPU_Cores`):** Pada Random Forest, `CPU_Class` menempati peringkat kedua fitur terpenting (kenaikan RMSE 5.873 INR) sebagai penentu kelas harga dasar laptop sebelum dikombinasikan dengan komponen grafis.

![Feature Importance](results/modeling/figures/feature_importance.png)
*Gambar 4.3 Permutation Feature Importance pada Ketiga Model (`results/modeling/figures/feature_importance.png`)*

### 4.5.3 Analisis Kesalahan dan Residual Berdasarkan Segmen Harga
Pola sebaran kesalahan (*residual = prediksi − aktual*) terhadap harga aktual disajikan pada **Gambar 4.4**. Terlihat bahwa pada laptop berharga rendah hingga menengah (`< 150.000 INR`), titik residual berkumpul rapat di sekitar garis nol. Sebaliknya, pada laptop mahal (`> 200.000 INR`), residual cenderung bernilai negatif (*underprediction*), termasuk satu data ekstrem di kisaran 600.000 INR dengan residual sekitar `-410.000 INR` pada Random Forest.

![Residual Plot](results/modeling/figures/residual.png)
*Gambar 4.4 Sebaran Residual terhadap Harga Aktual pada Data Uji (`results/modeling/figures/residual.png`)*

Evaluasi lebih lanjut dilakukan dengan membagi data uji ke dalam 4 kuantil segmen harga (Q1 hingga Q4):

**Tabel 4.4 Rata-rata Error Model Terbaik (Random Forest) Berdasarkan Segmen Harga**

| Segmen Harga | Rentang Segmen | Rata-rata MAE (INR) | Rata-rata MAPE (%) |
| :--- | :--- | :---: | :---: |
| **Q1 (Termurah)** | Kuartil 1 | 6.262,60 | 25,20% |
| **Q2** | Kuartil 2 | 6.802,00 | 12,90% |
| **Q3** | Kuartil 3 | 8.952,50 | 11,60% |
| **Q4 (Termahal)** | Kuartil 4 | 42.264,80 | 19,00% |

**Temuan:**
- Model bekerja paling presisi pada laptop kelas menengah (**Q2 dan Q3**) dengan tingkat error relatif hanya berkisar **11% – 12%**.
- Pada segmen **Q1 (laptop murah)**, nilai MAPE tampak tinggi (25,2%) karena harga dasar yang rendah membuat deviasi nominal kecil terasa besar secara persentase.
- Pada segmen **Q4 (laptop flagship/premium)**, nilai absolut MAE melonjak tajam (42.264,80 INR) akibat keterbatasan jumlah data laptop kelas atas serta variasi harga laptop premium yang sangat dinamis.

---

## 4.6 Keterbatasan Penelitian (Research Limitations)

1. **Volume Data Terbatas:** Dataset hanya memiliki total 920 baris data, yang menyebabkan model berbasis pohon (*tree-based models*) menunjukkan selisih performa *training* dan *testing* (*overfitting gap*) yang cukup lebar.
2. **Keterbatasan Sampel Kelas Atas:** Sedikitnya representasi laptop *gaming/workstation* kelas atas menyebabkan akurasi prediksi pada segmen termahal (Q4) memiliki tingkat variansi kesalahan yang lebih tinggi.
3. **Konteks Pasar dan Wilayah:** Dataset mencerminkan struktur harga pasar elektronik India (INR). Prediksi ini belum memperhitungkan struktur pajak impor, fluktuasi kurs mata uang riil, maupun dinamika rantai pasok lokal di Indonesia.
