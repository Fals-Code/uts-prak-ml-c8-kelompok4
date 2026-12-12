# Draf Bagian Falah — Laporan UAS

> **Catatan editorial:** draf ini disusun untuk dipindahkan dan diselaraskan dengan format dokumen kelompok. Judul lama 3.3 “Hasil Naive Bayes” dan 3.4 “Hasil SVM dan Decision Tree” perlu diganti seperti pada draf ini. Bagian bertanda **[Dilengkapi anggota lain]** bukan bagian Falah.

## 1.1 Latar Belakang

Transaksi kartu kredit dalam jumlah besar dan berlangsung cepat membuat identifikasi transaksi penipuan (*fraud*) menjadi tantangan penting dalam analisis data keuangan. Model klasifikasi dapat membantu membedakan transaksi normal dan fraud berdasarkan pola pada atribut transaksi. Namun, proporsi kedua kelas pada data tidak seimbang: transaksi fraud hanya sekitar 0,17% dari seluruh data awal. Dalam kondisi tersebut, akurasi saja dapat memberikan gambaran yang menyesatkan karena model yang selalu memprediksi kelas normal pun dapat memperoleh akurasi tinggi. Oleh sebab itu, evaluasi juga perlu memperhatikan precision, recall, ROC-AUC, confusion matrix, dan jumlah fraud yang tidak terdeteksi.

Praktikum ini membangun klasifikasi biner menggunakan *Convolutional Neural Network* 1D (CNN 1D) pada fitur tabular. Alur kerja meliputi pemeriksaan dan pembersihan data, pembagian data secara stratified, transformasi Min-Max, reduksi dimensi PCA pada skenario yang ditentukan, penanganan ketidakseimbangan kelas pada skenario anggota lain, pelatihan CNN, serta evaluasi pada data uji yang sama. Laporan membandingkan enam skenario; bagian Falah mencakup Baseline dan PCA.

## 1.2 Tujuan

Penelitian ini bertujuan untuk:

1. Membangun model klasifikasi transaksi kartu kredit normal dan fraud menggunakan CNN 1D.
2. Menyiapkan alur prapemrosesan dan pembagian data yang dapat direproduksi serta digunakan bersama untuk eksperimen kelompok.
3. Mengukur kinerja Skenario 1 (Baseline) dan Skenario 2 (PCA) menggunakan accuracy, precision, recall, ROC-AUC, confusion matrix, serta waktu pelatihan dan pengujian.
4. Menyediakan hasil kedua skenario sebagai masukan bagi perbandingan enam skenario yang diselesaikan bersama oleh kelompok.

## BAB II — DATASET DAN METODOLOGI

### 2.1 Dataset

Dataset yang digunakan adalah *Credit Card Fraud Detection*, berisi transaksi kartu kredit pemegang kartu di Eropa pada September 2013. Data awal terdiri atas 284.807 baris dan 31 kolom. Sebanyak 30 kolom digunakan sebagai fitur masukan, yaitu `Time`, `V1` sampai `V28`, dan `Amount`; kolom `Class` menjadi target biner, dengan nilai 0 untuk transaksi normal dan 1 untuk transaksi fraud.

Data awal memuat 284.315 transaksi normal dan 492 transaksi fraud, atau sekitar 0,17% transaksi fraud. Fitur `V1`–`V28` merupakan fitur anonim yang telah dibentuk melalui PCA pada data sumber. PCA pada Skenario 2 dalam praktikum ini merupakan reduksi dimensi lanjutan terhadap fitur masukan, bukan PCA pertama yang membentuk `V1`–`V28`.

### 2.2 Alur Pengerjaan

Alur eksperimen dimulai dengan memeriksa data dan menghapus baris duplikat secara persis. Kolom fitur dipisahkan dari target, kemudian data dibagi menjadi subset training dan testing secara stratified. Transformasi dipelajari dari data training dan diterapkan pada data yang sesuai. Pada Skenario 1, fitur yang telah diskalakan langsung menjadi masukan CNN. Pada Skenario 2, PCA diterapkan setelah penskalaan dan sebelum CNN. Model dievaluasi menggunakan subset testing yang sama dan tidak digunakan dalam pemilihan konfigurasi.

Kelompok menggunakan satu pembagian data dan rancangan CNN yang konsisten agar hasil antarskenario dapat dibandingkan. Untuk diagram alur lengkap enam skenario, termasuk tahap resampling, **[Dilengkapi anggota yang menyusun diagram dan skenario 3–6]**.

### 2.3 Preprocessing Data

Pemeriksaan data awal menunjukkan tidak terdapat nilai yang hilang. Pemeriksaan duplikasi dilakukan terhadap keseluruhan kolom, termasuk target. Sebanyak 1.081 baris duplikat persis dihapus sebelum pembagian data untuk mengurangi kemungkinan baris yang sama muncul pada training dan testing. Setelah penghapusan, data berjumlah 283.726 baris, terdiri atas 283.253 transaksi normal dan 473 transaksi fraud.

Kolom `Time` dan `Amount` tetap dipertahankan sebagai fitur, bersama `V1`–`V28`. Seluruh fitur masukan bersifat numerik. Target `Class` tidak dimasukkan sebagai fitur.

### 2.4 Pembagian Data

Data yang telah dibersihkan dibagi menjadi 80% data training dan 20% data testing menggunakan pembagian stratified dengan `random_state=42`. Pembagian ini menghasilkan 226.980 baris training dan 56.746 baris testing. Data training terdiri atas 226.602 transaksi normal dan 378 transaksi fraud; data testing terdiri atas 56.651 transaksi normal dan 95 transaksi fraud.

Stratifikasi mempertahankan proporsi kelas pada kedua subset. Data testing dipertahankan pada distribusi aslinya dan digunakan untuk evaluasi akhir, bukan untuk fitting transformasi atau pemilihan hyperparameter.

### 2.5 Transformasi Min-Max

Fitur ditransformasikan menggunakan `MinMaxScaler`. Parameter transformasi dipelajari hanya dari data training, lalu transformasi yang sama digunakan pada data testing. Dengan demikian, informasi dari data testing tidak digunakan untuk memperkirakan parameter penskalaan. Proses ini diterapkan sebelum CNN pada Baseline dan sebelum PCA pada Skenario 2.

### 2.6 Ekstraksi Fitur (PCA)

Pada Skenario 2, PCA diterapkan setelah penskalaan Min-Max. PCA dipasang pada data training saja; data testing kemudian ditransformasikan menggunakan PCA yang sama. Jumlah komponen ditentukan dengan aturan mempertahankan sekurang-kurangnya 95% variansi kumulatif pada data yang digunakan untuk fitting PCA.

Pada hasil final Skenario 2, PCA menghasilkan 14 komponen dengan variansi kumulatif 95,21897%. Dengan demikian, masukan CNN berkurang dari 30 fitur awal menjadi 14 fitur hasil reduksi. PCA ini merupakan reduksi lanjutan atas fitur anonim `V1`–`V28` yang sudah tersedia di dataset.

**[Dilengkapi anggota penyusun laporan: grafik variansi kumulatif PCA apabila grafik dimasukkan ke naskah.]**

### 2.7 Penanganan Imbalanced Data

**[Dilengkapi Jamal: jelaskan metode resampling yang disepakati, cara kerja, distribusi kelas sebelum/sesudah resampling, serta pastikan resampling hanya dilakukan pada data training.]**

### 2.8 Arsitektur CNN dan Hyperparameter Tuning

Masukan CNN 1D disusun dengan bentuk `(jumlah sampel, jumlah fitur, 1)`. Model menggunakan lapisan `Conv1D` dengan 16 filter dan kernel berukuran 3, diikuti `MaxPooling1D`, lapisan `Conv1D` kedua dengan 32 filter dan kernel berukuran 3, `GlobalAveragePooling1D`, lapisan dense dengan 16 unit, dan satu unit keluaran sigmoid untuk klasifikasi biner.

Model dioptimalkan menggunakan Adam dengan *learning rate* 0,001 dan fungsi loss *binary cross-entropy*. Pelatihan menggunakan ukuran batch 2.048 dan maksimum 20 epoch. Untuk menangani ketimpangan kelas dalam pelatihan CNN, bobot kelas yang digunakan adalah 1 untuk kelas normal dan 100 untuk kelas fraud. *Early stopping* memantau `val_loss` pada data validasi yang berasal dari data training.

Pemilihan hyperparameter dilakukan menggunakan validasi internal dari subset training; data testing tidak digunakan dalam proses tersebut. Konfigurasi final yang digunakan untuk Skenario 1 dan 2 adalah 16 filter pada lapisan konvolusi pertama, kernel size 3, dan *learning rate* 0,001. Rancangan CNN dan pengaturan pelatihan ini dipertahankan agar hasil skenario dapat dibandingkan secara konsisten.

### 2.9 Skenario Eksperimen

Eksperimen kelompok mencakup enam skenario: (1) Baseline, (2) PCA, (3) Imbalanced 1, (4) Imbalanced 2, (5) PCA + Imbalanced 1, dan (6) PCA + Imbalanced 2. Skenario 1 menggunakan fitur hasil penskalaan sebagai masukan CNN. Skenario 2 menambahkan PCA setelah penskalaan. Skenario 3–6 menggunakan metode penanganan ketidakseimbangan kelas dan kombinasi PCA sebagaimana dijelaskan pada bagian anggota yang bertanggung jawab.

**[Dilengkapi Jamal dan Azzam: nama metode final serta urutan transformasi dan resampling pada Skenario 3–6.]**

### 2.10 Evaluasi Model

Seluruh skenario dievaluasi pada subset testing yang sama. Kelas fraud (`Class=1`) diperlakukan sebagai kelas positif. Label prediksi ditentukan dengan threshold tetap 0,5. Metrik yang dilaporkan mencakup:

- **Accuracy**, proporsi prediksi yang benar dari seluruh sampel.
- **Precision**, proporsi prediksi fraud yang benar-benar fraud.
- **Recall**, proporsi transaksi fraud yang berhasil terdeteksi.
- **ROC-AUC**, kemampuan skor probabilitas model membedakan kelas pada berbagai threshold.
- **Confusion matrix**, jumlah true negative (TN), false positive (FP), false negative (FN), dan true positive (TP).
- **Waktu pelatihan** dan **waktu pengujian** dalam detik.

Karena proporsi fraud sangat kecil, accuracy ditafsirkan bersama precision, recall, ROC-AUC, dan confusion matrix. Secara khusus, FN menunjukkan jumlah fraud yang luput terdeteksi. ROC-AUC dihitung dari skor probabilitas kelas fraud, bukan hanya dari label prediksi pada satu threshold.

## BAB III — HASIL DAN PEMBAHASAN

### 3.1 Hasil Preprocessing

Dataset awal berisi 284.807 baris dan 31 kolom. Pemeriksaan menemukan tidak ada nilai yang hilang serta 1.081 baris duplikat persis. Setelah duplikasi dihapus, tersisa 283.726 baris: 283.253 transaksi normal dan 473 transaksi fraud. Kolom `Class` digunakan sebagai target, sedangkan 30 kolom lainnya menjadi fitur masukan.

### 3.2 Hasil Pembagian dan Transformasi Data

Pembagian stratified 80:20 dengan `random_state=42` menghasilkan 226.980 baris training dan 56.746 baris testing. Pada subset training terdapat 226.602 transaksi normal dan 378 transaksi fraud; pada subset testing terdapat 56.651 transaksi normal dan 95 transaksi fraud. `MinMaxScaler` dipasang pada data training dan diterapkan pada data testing menggunakan parameter yang sama.

Untuk Skenario 2, PCA mempertahankan 14 komponen atau 95,21897% variansi kumulatif. Jumlah fitur yang menjadi masukan CNN pada skenario ini adalah 14, dibandingkan dengan 30 fitur pada Baseline.

### 3.3 Hasil Skenario 1 (Baseline)

Pada Baseline, 30 fitur hasil penskalaan digunakan sebagai masukan CNN tanpa PCA. Model memperoleh accuracy 99,83%, precision 0,00%, recall 0,00%, dan ROC-AUC 0,90143. Confusion matrix menghasilkan TN=56.651, FP=0, FN=95, dan TP=0. Waktu pelatihan tercatat 12,42 detik dan waktu pengujian 6,41 detik.

Walaupun accuracy tinggi, model tidak mendeteksi transaksi fraud pada threshold 0,5: seluruh 95 kasus fraud pada data testing menjadi FN. Nilai precision dan recall sebesar 0,00% memperlihatkan mengapa accuracy tidak cukup untuk menilai model pada data yang sangat tidak seimbang.

### 3.4 Hasil Skenario 2 (PCA)

Skenario 2 menggunakan 14 komponen PCA yang mempertahankan 95,21897% variansi kumulatif. Model memperoleh accuracy 98,06%, precision 6,50%, recall 78,95%, dan ROC-AUC 0,93162. Confusion matrix menghasilkan TN=55.572, FP=1.079, FN=20, dan TP=75. Waktu pelatihan tercatat 12,93 detik dan waktu pengujian 2,82 detik.

Dibandingkan Baseline, pada threshold tetap 0,5 skenario ini mendeteksi 75 dari 95 transaksi fraud, dengan 20 fraud yang masih terlewat dan 1.079 transaksi normal yang salah ditandai sebagai fraud. ROC-AUC dihitung dari probabilitas fraud kontinu. Hasil Skenario 2 dilaporkan sebagai hasil skenario tersendiri; penentuan model terbaik menunggu hasil Skenario 3–6 dan perbandingan seluruh skenario.

**Ringkasan hasil Skenario 1–2**

| Skenario | Fitur | Accuracy | Precision | Recall | ROC-AUC | TN | FP | FN | TP | Waktu latih (detik) | Waktu uji (detik) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 — Baseline | 30 | 99,83% | 0,00% | 0,00% | 0,90143 | 56.651 | 0 | 95 | 0 | 12,42 | 6,41 |
| 2 — PCA | 14 | 98,06% | 6,50% | 78,95% | 0,93162 | 55.572 | 1.079 | 20 | 75 | 12,93 | 2,82 |

### 3.5–3.11 Hasil Anggota Lain dan Analisis Kelompok

**[Dilengkapi Jamal: 3.5 Hasil Skenario 3 (Imbalanced 1) dan 3.6 Hasil Skenario 4 (Imbalanced 2).]**

**[Dilengkapi Azzam: 3.7 Hasil Skenario 5 (PCA + Imbalanced 1), 3.8 Hasil Skenario 6 (PCA + Imbalanced 2), 3.9 Perbandingan Hasil Enam Skenario, 3.10 Analisis Pengaruh Fitur, Imbalanced Data, dan Waktu Komputasi, serta 3.11 Implementasi UI.]**

**[Dilengkapi penyusun laporan akhir: kesimpulan kelompok setelah seluruh hasil dan perbandingan tersedia.]**
