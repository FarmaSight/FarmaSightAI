# Studi model dasar (tahap D)

**Pertanyaan.** Backtest menunjukkan model FarmaSight (GBM kuantil) setara atau sedikit di bawah AMC pada WAPE (24,8% vs 23,6%).
(1) Seberapa banyak yang *mungkin* diperbaiki? (2) Mengapa model tidak lebih baik? (3) Bagaimana mengalahkan AMC, dan pada ukuran apa?

> **Batas klaim.** Data **sintetis** (satu generator: derau gamma, tren dan musim ringan, 2 obat intermiten). Hasil menunjukkan apa
> yang dapat dicapai mesin ini, bukan bukti manfaat di lapangan. Pemilihan mesin `stat` dibuat setelah melihat seed 1–8 lalu
> **dikonfirmasi pada seed 101–108** yang tidak dipakai saat analisis dirancang; hanya hasil konfirmasi yang dipercaya untuk klaim.

## Temuan utama
1. **Target "WAPE turun ≥ 15%" tidak mungkin tercapai pada riwayat ≤ 1,5 tahun.** Peramal sempurna (oracle, tahu distribusi sebenarnya)
   hanya menurunkan WAPE ≈ 14% dari AMC pada 78 minggu. Penyebabnya derau permintaan yang tak tereduksi. Pada 156 minggu batas
   itu −22%, dan peramal sederhana baru mencapai −8%. Untuk obat intermiten, WAPE oracle masih ≈ 95%: WAPE tidak bermakna di sana.
2. **Model GBM lama menambah varians tanpa informasi.** Pada riwayat 78 minggu, GBM lebih buruk dari AMC (WAPE +3 sampai +4%) dan
   lebih buruk dari statistik sederhana pada kuantil (+4 sampai +6% pinball, vs −5% untuk SES + kuantil empiris gabungan). Pada
   156 minggu GBM menyusul pada keputusan (−74% vs −71% hari kosong, selang tumpang tindih), jadi GBM **tidak terbukti** mengungguli
   statistik sederhana pada rentang riwayat yang diuji.
3. **Nilai FarmaSight ada pada lapisan keputusan, bukan pada ML.** Kebijakan stok berbasis kuantil (titik pesan dari kuantil
   kebutuhan, bukan rata-rata × buffer) menurunkan hari kosong **±70–90% pada persediaan yang sama** terhadap AMC+buffer 20%
   (praktik LPLPO), atau menurunkan persediaan **±13–15% pada hari kosong yang sama**. Hasil itu dicapai oleh statistik sederhana (SES).
4. **Perbandingan satu titik menyesatkan.** Backtest lama membandingkan FarmaSight pada layanan 95% dengan AMC+buffer 20%: hari kosong
   4,8 → 0 tetapi "risiko kedaluwarsa" 0 → 36. Itu dua titik operasi berbeda pada kurva berbeda. Klaim yang sah harus pada titik yang sama.
5. **Keputusan kode:** mesin bawaan diganti ke `stat` (SES + kuantil galat empiris gabungan); `gbm` tetap tersedia
   (`FARMASIGHT_ENGINE=gbm`). Respons `/v1/backtest` kini memuat `matched` (perbandingan pada persediaan sama).

## Protokol
- Model dan semua parameter dipelajari dari 60% awal riwayat; 40% akhir hanya untuk uji (tanpa kebocoran). Horizon 1–2 minggu.
- **Oracle** = distribusi sebenarnya dari generator (batas terbaik, tidak dapat dicapai).
- **AMC** = rata-rata 12 minggu. **AMC + kuantil empiris** = pembanding kuantil yang adil (lokasi AMC, stok pengaman dari galat riwayat sendiri).
- **Keputusan:** kebijakan (R, s, S) identik untuk semua metode; hanya sumber kebutuhan yang berbeda. AMC: buffer disapu 0–150%.
  Metode kuantil: tingkat layanan disapu 50–99%. Persediaan = rata-rata minggu cakupan akhir minggu; hari kosong = total.
- Selang keputusan = bootstrap atas seed (persentil 2,5–97,5). **\*** = selisih > 2 galat baku.

## Hasil

### 1. Batas terbaik dan WAPE titik (horizon 1–2 minggu)
| data | batas terbaik (oracle) | AMC12 | SES | GBM (lama) |
|---|---|---|---|---|
| seed 1–8, 78 mgg | 20.1% (-14.0 ± 0.9 **\***) | 23.4% | 23.0% (-1.6 ± 0.7 **\***) | 24.1% (+3.0 ± 1.0 **\***) |
| seed 101–108, 78 mgg (baru) | 20.0% (-14.2 ± 0.9 **\***) | 23.3% | 22.9% (-1.8 ± 0.5 **\***) | 24.2% (+3.7 ± 1.0 **\***) |
| seed 1–6, 156 mgg | 20.4% (-21.9 ± 0.6 **\***) | 26.1% | 23.9% (-8.4 ± 1.0 **\***) | 24.1% (-7.6 ± 1.3 **\***) |

### 2. Akurasi kuantil (pinball, relatif terhadap "AMC + kuantil empiris"; negatif = lebih baik)
| data | metode | semua obat | reguler | intermiten |
|---|---|---|---|---|
| seed 1–8, 78 mgg | SES + kuantil empiris (per obat) | -3.71 ± 0.43 **\*** | -3.83 ± 0.88 **\*** | -3.38 ± 1.09 **\*** |
|  | SES + kuantil empiris GABUNGAN (mesin `stat`) | -4.91 ± 0.68 **\*** | -6.45 ± 1.05 **\*** | -2.72 ± 1.30 **\*** |
|  | GBM FarmaSight (lama) | +4.08 ± 1.45 **\*** | +4.32 ± 1.18 **\*** | +3.88 ± 3.03 |
|  | GBM teregularisasi | -0.31 ± 0.86 | +0.14 ± 1.75 | -0.56 ± 2.04 |
|  | batas terbaik (oracle) | -16.51 ± 0.58 **\*** | -21.44 ± 0.84 **\*** | -9.83 ± 1.57 **\*** |
| seed 101–108, 78 mgg (baru) | SES + kuantil empiris (per obat) | -2.35 ± 0.64 **\*** | -2.09 ± 0.68 **\*** | -2.53 ± 1.59 |
|  | SES + kuantil empiris GABUNGAN (mesin `stat`) | -4.96 ± 0.94 **\*** | -4.65 ± 0.75 **\*** | -5.13 ± 1.99 **\*** |
|  | GBM FarmaSight (lama) | +5.88 ± 1.46 **\*** | +6.98 ± 1.37 **\*** | +4.94 ± 3.23 |
|  | GBM teregularisasi | +0.14 ± 1.12 | +2.85 ± 1.36 **\*** | -2.79 ± 2.05 |
|  | batas terbaik (oracle) | -16.94 ± 1.27 **\*** | -19.40 ± 0.91 **\*** | -13.81 ± 2.15 **\*** |
| seed 1–6, 156 mgg | SES + kuantil empiris (per obat) | -6.94 ± 0.51 **\*** | -9.46 ± 0.71 **\*** | -3.42 ± 1.01 **\*** |
|  | SES + kuantil empiris GABUNGAN (mesin `stat`) | -6.84 ± 0.47 **\*** | -8.97 ± 0.96 **\*** | -3.86 ± 1.22 **\*** |
|  | GBM FarmaSight (lama) | -1.84 ± 0.99 | -2.08 ± 0.78 **\*** | -1.51 ± 1.88 |
|  | GBM teregularisasi | -2.94 ± 0.55 **\*** | -2.55 ± 0.47 **\*** | -3.48 ± 0.97 **\*** |
|  | batas terbaik (oracle) | -20.43 ± 0.62 **\*** | -26.21 ± 0.40 **\*** | -12.39 ± 1.22 **\*** |

### 3. Keputusan stok pada titik operasi SAMA (acuan: AMC + buffer 20%)
| data | metode | hari kosong turun, persediaan SAMA | persediaan turun, hari kosong SAMA |
|---|---|---|---|
| seed 1–8, 78 mgg | SES + kuantil empiris |  +92.2  [ +87.9;  +96.6] |  +13.0  [  +9.6;  +18.0] |
|  | GBM FarmaSight (mesin lama) |  +34.6  [  +4.3;  +59.8] |   +8.8  [  +0.7;  +15.3] |
|  | GBM teregularisasi |  +26.6  [ -33.6;  +62.1] |   +5.8  [  -4.9;  +11.0] |
| seed 101–108, 78 mgg (baru) | SES + kuantil empiris |  +76.7  [ +59.2;  +93.6] |  +13.8  [ +11.2;  +16.2] |
|  | GBM FarmaSight (mesin lama) |  +46.8  [ +18.6;  +71.1] |   +9.2  [  +2.7;  +16.5] |
|  | GBM teregularisasi |  +53.4  [ +20.0;  +73.2] |   +9.6  [  +5.4;  +12.7] |
| seed 1–5, 156 mgg | SES + kuantil empiris |  +70.8  [ +63.7;  +76.8] |  +14.6  [ +13.1;  +15.7] |
|  | GBM FarmaSight (mesin lama) |  +74.4  [ +65.3;  +81.3] |  +15.8  [ +12.9;  +19.2] |
|  | GBM teregularisasi |  +68.0  [ +58.3;  +76.4] |  +15.2  [ +10.4;  +18.3] |

Acuan AMC + buffer 30% (buffer lebih besar membuat AMC makin tidak efisien, sehingga selisihnya lebih besar):

| data | metode | hari kosong turun, persediaan SAMA | persediaan turun, hari kosong SAMA |
|---|---|---|---|
| seed 101–108, 78 mgg (baru) | SES + kuantil empiris |  +89.1  [ +74.2;  +99.1] |  +21.5  [ +18.2;  +23.8] |
|  | GBM FarmaSight (mesin lama) |  +78.9  [ +60.3;  +93.2] |  +18.0  [ +11.9;  +23.5] |
|  | GBM teregularisasi |  +68.8  [ +52.1;  +85.3] |  +18.2  [ +14.4;  +20.7] |

## Implikasi untuk proposal
- **Ganti target WAPE.** "WAPE turun ≥ 15%" tidak realistis pada 6–18 bulan data (batas teoretis ≈ 14%). Gunakan sasaran keputusan:
  "hari obat kosong turun ≥ X% **pada persediaan yang sama**" dan/atau "persediaan turun ≥ Y% pada hari kosong yang sama".
  Pada data sintetis nilai X ≈ 70–90 dan Y ≈ 13–15 terhadap AMC+20%. Itu **hasil sintetis**, bukan janji.
- **Klaim "hari kosong ≥ 30% DAN kedaluwarsa ≥ 20% turun" tidak boleh diuji pada satu titik.** Keduanya saling tarik;
  yang dapat dibuktikan ialah kurva yang bergeser. Proksi kedaluwarsa saat ini bukan ukuran yang kuat.
- **Framing "AI":** keunggulan datang dari pemodelan ketidakpastian dan kebijakan stok berbasis kuantil, yang dapat dicapai dengan
  statistik sederhana yang transparan. Model ML tidak terbukti menambah nilai pada riwayat yang diuji. Jangan mengklaim sebaliknya
  tanpa bukti pada data mitra.
- **Data mitra** diperlukan untuk memutuskan apakah ML layak dipertahankan (data nyata punya tren, promosi, wabah, dan kovariat
  yang tidak ada pada generator sintetis ini).

## Keterbatasan
Satu generator sintetis sederhana yang cenderung menguntungkan peramal halus; data nyata bisa membuat GBM lebih berguna (kovariat, tren
tidak stasioner) atau sebaliknya. Baseline AMC+buffer adalah model sederhana praktik LPLPO, bukan semua praktik di lapangan. Persediaan
diukur sebagai minggu cakupan, bukan nilai rupiah atau batch kedaluwarsa sebenarnya. Hanya 8 seed per skenario (5–6 pada 156 minggu).

## Mengulang
```bash
python -m experiments.base_study <n_seed> <minggu> [seed_awal]       # WAPE + oracle
python -m experiments.base_quantiles <n_seed> <minggu> [seed_awal]   # pinball kuantil
python -m experiments.base_frontier <n_seed> <minggu> [seed_awal]    # kurva keputusan
python -m experiments.make_report_base                               # membangun berkas ini
```
