# Studi sinyal cuaca di model (tahap C)

**Pertanyaan.** Backtest sebelumnya menunjukkan fitur cuaca tidak memperbaiki akurasi pada data sintetis, dan pengaruh cuaca
yang dihitung model sama kecilnya (≈ -1%) untuk semua obat, termasuk yang tidak peka hujan. Apakah (a) sinyalnya memang ada
tetapi model gagal menemukannya, atau (b) sinyalnya tidak ada? Dan bila (a), bisakah model diperbaiki?

> **Batas klaim.** Semua hasil memakai data **sintetis** yang efek cuacanya sengaja ditanam. Hasil hanya menunjukkan apa yang
> *dapat* dan *tidak dapat* ditemukan mesin ini; **bukan** bukti bahwa cuaca penting di dunia nyata.

## Temuan utama
1. **Sinyalnya ada, mekanisme penyesuaiannya benar, tetapi manfaat maksimalnya kecil.** Bila sensitivitas tiap obat diketahui
   sempurna (oracle), pinball loss membaik sekitar **2–3,5%** secara keseluruhan dan **3–5%** pada obat peka, tanpa merugikan obat
   tidak peka. Hasil oracle stabil di semua ukuran data, lag, dan seed baru. Jadi cuaca **tidak mungkin** menjadi sumber utama
   target "WAPE turun ≥ 15%" di proposal, walau efeknya kuat dan diketahui sempurna.
2. **Hambatan utamanya estimasi, bukan mekanisme.** Mengestimasi sensitivitas per obat dari riwayat 1–1,5 tahun terlalu berisik
   (korelasi dengan nilai sebenarnya 0,19 pada 52 minggu, 0,49 pada 78 minggu). Model gabungan tanpa identitas obat tidak bisa
   memisahkan obat peka dari tidak peka, sehingga pengaruhnya terdilusi.
3. **Perbaikan yang saya coba tidak terbukti menolong, sebagian merugikan.** Pada 47–62 minggu jendela estimasi, tidak ada varian
   estimasi yang membantu: sebagian tidak berbeda dari nol, sebagian bermakna merugikan (hingga +3%). Pada 94 minggu hasil awal tampak membaik, tetapi **tidak terulang pada seed baru** (lihat
   bagian Konfirmasi); gabungan 12 seed menunjukkan manfaat yang tidak bermakna pada obat peka dan kerugian kecil namun
   bermakna pada obat tidak peka.
4. **Model saat ini (fitur cuaca mentah) aman:** tidak mengarang pengaruh pada kontrol negatif, dan memberi manfaat sangat kecil
   (≈ -0,4%) hanya pada riwayat 3 tahun.
5. **Keputusan:** perilaku bawaan **tidak diubah**. Varian `adj` tersedia sebagai opsi eksperimental
   (`FARMASIGHT_WEATHER_MODE=adj`) dengan pengaman riwayat minimal 90 minggu, dan **tidak boleh diklaim bermanfaat**.

## Protokol
- **Metrik:** *pinball loss* rata-rata atas 7 kuantil (5–95%) pada horizon 1–2 minggu, dinormalisasi rata-rata permintaan tiap
  obat; angka tabel = perubahan % terhadap model tanpa cuaca pada data dan seed yang sama (negatif = lebih baik), rata-rata ±
  galat baku antar-seed. **\*** = selisih > 2 galat baku.
- **Tanpa kebocoran:** model dan semua parameter cuaca yang dipelajari (pola musim hujan, sensitivitas) hanya memakai 60% awal
  riwayat; 40% akhir hanya untuk menguji (dijaga tes `test_no_leakage_from_data_after_fit_end`).
- **Kelompok:** obat *peka* = efek hujan ditanam ≥ 0,20 (parasetamol, amoksisilin, oralit, salbutamol, zink); *tidak peka* = ≤ 0,05.
- **Kontrol positif** (efek ditanam), **kontrol negatif** (tanpa efek: model tidak boleh mengarang), **oracle** (batas atas),
  **ketahanan** (lag efek 4–5 minggu, bukan 2–3), dan **konfirmasi dengan seed baru** yang tidak dipakai saat varian dikembangkan.
- **Peringatan forking paths:** varian dipilih/diperbaiki setelah melihat hasil seed 1–8. Karena itu hanya hasil konfirmasi
  (seed 101–106) dan gabungan yang dipercaya untuk klaim.

## Hasil

### 1. Apakah sensitivitas per obat dapat dikenali? (regresi per obat, 6 seed)
```
=== 52 minggu, 6 seed ===
korelasi (estimasi vs pengaruh sebenarnya antarobat): rata-rata 0.19 (min -0.27, maks 0.88)
profil koefisien per lag 0..6 | obat PEKA (rain_b>=0.2):   [-0.005  0.057  0.005  0.027 -0.085 -0.029 -0.049]
profil koefisien per lag 0..6 | obat TIDAK PEKA (<=0.05): [ 0.01  -0.001  0.011 -0.003  0.    -0.002 -0.005]
|t| maksimum rata-rata: peka 2.6 vs tidak peka 1.9

=== 78 minggu, 6 seed ===
korelasi (estimasi vs pengaruh sebenarnya antarobat): rata-rata 0.49 (min -0.25, maks 0.82)
profil koefisien per lag 0..6 | obat PEKA (rain_b>=0.2):   [ 0.01   0.022  0.066  0.069  0.065  0.088 -0.019]
profil koefisien per lag 0..6 | obat TIDAK PEKA (<=0.05): [-0.001  0.002  0.003  0.003  0.001  0.005 -0.001]
|t| maksimum rata-rata: peka 3.5 vs tidak peka 1.7

=== 156 minggu, 6 seed ===
korelasi (estimasi vs pengaruh sebenarnya antarobat): rata-rata 0.51 (min 0.17, maks 0.82)
profil koefisien per lag 0..6 | obat PEKA (rain_b>=0.2):   [-0.046  0.008  0.057  0.041 -0.022 -0.017 -0.032]
profil koefisien per lag 0..6 | obat TIDAK PEKA (<=0.05): [ 0.005 -0.003  0.003  0.002  0.002  0.001 -0.   ]
|t| maksimum rata-rata: peka 4.1 vs tidak peka 1.9
```
Profil lag obat peka memuncak di lag 2–3 (sesuai yang ditanam); obat tidak peka ≈ 0. Tetapi |t| obat peka hanya 2,6 (52 mgg)
sampai 4,1 (156 mgg): tipis.

### 2. Kontrol positif, 78 minggu
**Estimator terbaru** (8 seed: 1–8, 78 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.16 ± 0.40 | +0.22 ± 0.42 | -0.72 ± 0.46 |
| sensitivitas per obat -> offset pasca-model (`adj`) | +1.32 ± 0.57 **\*** | +0.49 ± 0.71 | +2.72 ± 0.94 **\*** |
| offset, profil lag bersama (peringkat-1) | +1.93 ± 0.94 **\*** | +2.59 ± 1.43 | +0.72 ± 0.38 |

**Varian awal** (8 seed: 1–8, 78 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.16 ± 0.40 | +0.22 ± 0.42 | -0.72 ± 0.46 |
| + ID obat sebagai kategori | -0.62 ± 0.72 | -0.54 ± 0.92 | -1.09 ± 0.64 |
| sensitivitas per obat -> fitur GBM | +1.21 ± 0.67 | +1.49 ± 1.25 | +0.85 ± 0.65 |

**Oracle** (8 seed: 1–8, 78 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| sensitivitas per obat -> offset pasca-model (`adj`) | +1.32 ± 0.57 **\*** | +0.49 ± 0.71 | +2.72 ± 0.94 **\*** |
| ORACLE: sensitivitas benar diketahui (batas atas) | -3.44 ± 0.65 **\*** | -4.98 ± 0.92 **\*** | -0.15 ± 0.24 |

Catatan: varian `eff` di tabel ini memakai definisi **selisih** (sudah dikoreksi dari hitung ganda); definisi pertama (non-selisih)
memberi +1,39 ± 0,53, tidak lebih baik.

### 3. Kurva ukuran data
**104 minggu (jendela estimasi ≈ 62)** (8 seed: 1–8, 104 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| sensitivitas per obat -> offset pasca-model (`adj`) | +1.11 ± 1.13 | +1.75 ± 1.59 | +0.28 ± 0.51 |
| offset, profil lag bersama (peringkat-1) | +3.04 ± 1.08 **\*** | +5.57 ± 1.73 **\*** | -0.30 ± 0.58 |
| ORACLE: sensitivitas benar diketahui (batas atas) | -1.92 ± 0.51 **\*** | -2.76 ± 0.84 **\*** | -0.46 ± 0.29 |

**156 minggu (jendela estimasi ≈ 94)** (6 seed: 1–6, 156 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| sensitivitas per obat -> offset pasca-model (`adj`) | -0.61 ± 0.46 | -1.49 ± 0.70 **\*** | +0.82 ± 0.22 **\*** |
| offset, profil lag bersama (peringkat-1) | +0.12 ± 0.92 | +0.10 ± 1.48 | +0.28 ± 0.14 |
| ORACLE: sensitivitas benar diketahui (batas atas) | -2.59 ± 0.71 **\*** | -3.80 ± 1.03 **\*** | -0.22 ± 0.11 **\*** |


### 4. Kontrol negatif (efek cuaca sengaja TIDAK ada)
**78 minggu** (8 seed: 1–8, 78 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | +0.21 ± 0.22 | +0.24 ± 0.48 | +0.14 ± 0.33 |
| sensitivitas per obat -> offset pasca-model (`adj`) | +2.70 ± 1.05 **\*** | +2.29 ± 1.30 | +3.06 ± 1.14 **\*** |

**156 minggu** (6 seed: 1–6, 156 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.24 ± 0.14 | -0.38 ± 0.23 | -0.01 ± 0.05 |
| sensitivitas per obat -> offset pasca-model (`adj`) | +0.43 ± 0.16 **\*** | +0.10 ± 0.19 | +0.85 ± 0.43 |

Cuaca mentah tidak mengarang apa pun. `adj` merugikan pada data pendek (+2,7% pada 78 minggu): inilah alasan pengaman 90 minggu.

### 5. Ketahanan: efek di lag 4–5 minggu (bukan 2–3), 156 minggu
**Lag efek 4–5** (6 seed: 1–6, 156 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.63 ± 0.39 | -0.74 ± 0.59 | -0.37 ± 0.21 |
| sensitivitas per obat -> offset pasca-model (`adj`) | -0.99 ± 0.35 **\*** | -2.01 ± 0.70 **\*** | +0.74 ± 0.48 |
| ORACLE: sensitivitas benar diketahui (batas atas) | -3.01 ± 0.41 **\*** | -4.44 ± 0.66 **\*** | -0.45 ± 0.13 **\*** |


### 6. Konfirmasi dengan seed baru (101–106), 156 minggu
**Efek cuaca ADA** (6 seed: 101–106, 156 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.40 ± 0.14 **\*** | -0.44 ± 0.25 | -0.33 ± 0.12 **\*** |
| sensitivitas per obat -> offset pasca-model (`adj`) | -0.43 ± 0.87 | -1.02 ± 1.36 | +0.67 ± 0.17 **\*** |
| ORACLE: sensitivitas benar diketahui (batas atas) | -2.97 ± 0.34 **\*** | -4.38 ± 0.56 **\*** | -0.42 ± 0.17 **\*** |

**Efek cuaca TIDAK ada** (6 seed: 101–106, 156 minggu)

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| cuaca mentah (model saat ini, bawaan) | -0.02 ± 0.25 | +0.14 ± 0.38 | -0.27 ± 0.12 **\*** |
| sensitivitas per obat -> offset pasca-model (`adj`) | +0.72 ± 0.36 | +0.67 ± 0.67 | +0.64 ± 0.22 **\*** |


**Gabungan 156 minggu, seed 1–6 dan 101–106** (estimasi terbaik; hasil seed pengembangan saja terlalu optimistis):

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| `adj` (estimasi) | -0.52 ± 0.49 | -1.26 ± 0.77 | +0.74 ± 0.14 **\*** |
| oracle | -2.78 ± 0.39 **\*** | -4.09 ± 0.59 **\*** | -0.32 ± 0.10 **\*** |

## Yang dicoba dan tidak berhasil
- ID obat sebagai fitur kategori: tidak berbeda dari nol.
- Sensitivitas per obat sebagai fitur GBM: memburuk (regresor yang diestimasi dari data latih yang sama terlalu dipercaya GBM).
- Koreksi hitung ganda (selisih terhadap efek yang sudah tertanam di level terkini) dan offset pasca-model: lebih baik secara
  prinsip, tetapi estimasinya masih terlalu berisik pada riwayat pendek.
- Struktur peringkat-1 (profil lag bersama): lebih buruk pada 104 minggu.

## Implikasi untuk proposal
- Jangan menjanjikan bahwa cuaca menurunkan WAPE secara berarti. Batas atas realistis dari cuaca ≈ 3–5% pada obat peka **bila**
  efeknya sekuat pada data sintetis dan diketahui sempurna; pada data nyata kemungkinan lebih kecil.
- Cuaca paling jujur diposisikan sebagai **pemicu peringatan** (pop-up BMKG), yang manfaatnya diuji lewat log prakiraan yang
  kini disimpan. Target kinerja utama harus datang dari perbaikan model dasar, bukan cuaca.
- Kebutuhan data bila ingin memodelkan cuaca per obat: kira-kira ≥ 3 tahun riwayat mingguan **dan** cuaca historis (BMKG Data
  Online); riwayat 6–12 bulan sama sekali tidak memadai.

## Keterbatasan
Satu generator sintetis (efek multiplikatif, 2 lag berurutan, 14 obat); hasil nyata bisa sangat berbeda. Estimator per obat
sederhana (ridge pada permintaan relatif, penyusutan ke nol); estimator yang lebih canggih (mis. validasi silang bersarang,
model hierarkis penuh) tidak diuji. Uji hanya pada horizon 1–2 minggu. Obat intermiten (salbutamol, zink) sangat berisik.

## Mengulang
```bash
python experiments/identifiability.py
python experiments/weather_study.py <n_seed> <minggu> <rain_scale> <rain_lag> [varian,...] [seed_awal]
python experiments/make_report.py      # membangun README ini dari experiments/results/*.json
```
