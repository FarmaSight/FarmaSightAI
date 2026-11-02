# FarmaSight AI Service (FastAPI)

Layanan AI untuk aplikasi FarmaSight (Laravel + Inertia + React). Laravel menyimpan data dan menampilkan
antarmuka; layanan ini hanya menghitung. **Tanpa data pribadi pasien**: hanya stok, pemakaian, cuaca, dan
daftar obat per transaksi resep.

## Menjalankan
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export FARMASIGHT_API_KEY=string-acak-panjang           # Windows: set FARMASIGHT_API_KEY=...
uvicorn app.main:app --port 8000
pytest -q                                               # 35 tes
```
Dokumentasi interaktif: http://localhost:8000/docs. Docker: `docker build -t farmasight-ai . && docker run -p 8000:8000 -e FARMASIGHT_API_KEY=... farmasight-ai`.

## Endpoint (semua /v1 butuh header `X-API-Key` bila FARMASIGHT_API_KEY diatur)
| Endpoint | Untuk layar | Isi |
|---|---|---|
| `POST /v1/predictions` | Ringkasan, Prediksi obat, Saran pemesanan | Peluang habis, hari menuju habis, rentang kebutuhan 4 minggu (p10/p50/p90), titik pesan ulang, stok pengaman, jumlah pesanan, 3 alasan, level risiko, ringkasan |
| `POST /v1/associations` | Keterkaitan obat | Aturan Apriori: support, confidence, lift, teks "periksa stok B" |
| `POST /v1/backtest` | Simulasi dampak | AMC vs FarmaSight: hari kosong, risiko kedaluwarsa (proksi), WAPE, cakupan interval 80% |
| `GET /v1/demo/dataset` | Seeder / uji coba | Payload sintetis 15 obat × 78 minggu + cuaca, siap dikirim ke `/v1/predictions` |
| `GET /v1/demo/transactions` | Seeder / uji coba | Transaksi resep sintetis |
| `GET /health` | Monitoring | Tanpa autentikasi |

Pemetaan level risiko ke label prototipe: `tinggi`→Tinggi, `sedang`→Sedang, `pantau`→Pantau, `rendah`→Rendah,
`tinjau_data`→Tinjau data (riwayat < 16 minggu). `days_to_stockout_beyond_cap=true` → tampilkan "> N hari".
Pop-up cuaca (layar Peringatan cuaca) dipicu Laravel dari prakiraan BMKG; `reasons[].sinyal_cuaca` memberi
pengaruh cuaca historis pada perkiraan.

## Cara kerja
1. **Pembersihan** (`data.py`): minggu dengan hari obat kosong dikoreksi `7/(7−hari_kosong)` (maks ×3) karena
   pemakaian tercatat terlalu rendah (data tersensor); minggu hilang atau kosong total diisi median lokal.
2. **Fitur** (`features.py`): lag dan rata-rata pemakaian, kelangkaan (intermiten), musim minggu-target, cuaca
   BMKG pada kelompok lag 0, 1–2, 3–4, 5–8 minggu. Dinormalisasi dengan rata-rata 8 minggu sehingga satu model
   dipakai bersama semua obat (belajar antarobat untuk fasilitas berdata sedikit).
3. **Model** (`model.py`): 7 gradient boosting kuantil (5–95%), model langsung untuk horizon 1–4 minggu,
   dikalibrasi **conformal (CQR)** pada porsi waktu terakhir tiap seri untuk rentang 80%.
4. **Keputusan** (`policy.py`): ribuan lintasan permintaan dari fungsi kuantil → peluang habis dalam horizon,
   dan kebijakan (R, s, S): `s` = kuantil tingkat layanan (95%) untuk lead time + periode review,
   `S = s` + rata-rata permintaan satu periode review, pembulatan ke kelipatan kemasan.
5. **Apriori** (`apriori.py`) dan **backtest** (`backtest.py`, model dilatih hanya di porsi awal riwayat).

## Mesin peramal
Variabel lingkungan `FARMASIGHT_ENGINE`: `stat` (**bawaan**: exponential smoothing + kuantil rasio galat empiris gabungan antarobat)
atau `gbm` (model kuantil gradient boosting lama). Dasar pemilihan: `experiments/BASE_MODEL.md`. Ringkasnya, pada data sintetis `stat`
lebih akurat pada kuantil dan lebih baik pada keputusan stok untuk riwayat pendek (78 minggu), setara pada 156 minggu, serta lebih
sederhana, cepat, dan mudah dijelaskan. `stat` tidak memakai cuaca historis; cuaca dipakai sebagai pemicu peringatan BMKG.

**Klaim dampak yang sah.** `/v1/backtest` memuat `matched`: hari kosong pada **persediaan yang sama** dengan AMC+buffer (dan
persediaan pada hari kosong yang sama). Jangan memakai indikator tunggal lain sebagai klaim: ia membandingkan dua titik operasi berbeda.
WAPE "turun ≥ 15%" tidak realistis pada riwayat ≤ 1,5 tahun (batas teoretis ≈ 14%).

## Mode cuaca (eksperimental, hanya berlaku untuk `FARMASIGHT_ENGINE=gbm`)
Variabel lingkungan `FARMASIGHT_WEATHER_MODE`: `raw` (**bawaan**, fitur lag cuaca mentah; aman) atau `adj` (sensitivitas per obat
sebagai penyesuaian pasca-model; **eksperimental**, aktif hanya bila riwayat ≥ 90 minggu). Studi di `experiments/README.md`
menunjukkan `adj` **belum terbukti bermanfaat** dan merugikan obat tidak peka; jangan diaktifkan untuk klaim akurasi. Temuan
utama studi: cuaca paling jujur dipakai sebagai pemicu peringatan, bukan sumber utama akurasi (batas atas manfaat ≈ 3–5% pada obat peka).

## Integrasi Laravel (ringkas)
```php
// config/services.php: 'farmasight' => ['url' => env('FARMASIGHT_URL'), 'key' => env('FARMASIGHT_API_KEY')]
$res = Http::withHeaders(['X-API-Key' => config('services.farmasight.key')])
    ->timeout(60)->post(config('services.farmasight.url').'/v1/predictions', [
        'facility_id' => $facility->id, 'horizon_days' => 14, 'service_level' => 0.95,
        'drugs' => $drugs,      // drug_id, name, unit, stock_on_hand, on_order, lead_time_days,
                                // review_period_days, pack_size, history[{week_start, demand, stockout_days}]
        'weather' => $weather,  // [{week_start, rainfall_mm, temp_c}] dari BMKG (di-cache Laravel)
    ])->throw()->json();
```
Panggil lewat queue/scheduler (mis. harian) dan simpan hasilnya di database; halaman Inertia membaca dari
database, bukan memanggil layanan ini setiap kali dibuka. Kirim **minggu lengkap saja** (bukan minggu berjalan).

## Asumsi dan batasan (baca sebelum mengklaim hasil)
- Semua angka di `config.py` adalah asumsi yang dapat diubah (ambang risiko, tingkat layanan, buffer AMC, dll.).
- Peluang habis memakai `stock_on_hand` saja; `on_order` hanya mengurangi jumlah pesanan baru.
- Permintaan antarminggu diasumsikan berkorelasi 0,3 (copula Gauss); ekor di luar kuantil 5/95% diekstrapolasi linear.
- Risiko kedaluwarsa adalah **proksi** (stok yang tidak habis dipakai dalam N minggu), karena tidak ada data batch.
- Hasil pada data sintetis hanya menunjukkan mesin berjalan. **Bukan bukti manfaat**; klaim dampak
  (≥30% dst.) baru sah setelah backtest pada data mitra yang representatif.
- Model dilatih ulang pada setiap permintaan baru (hasil di-cache per isi permintaan, ±2 dtk untuk 15 obat).
