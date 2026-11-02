"""Membangun experiments/BASE_MODEL.md dari experiments/results/*.json (tabel otomatis)."""
import json
import numpy as np
from experiments import summarize_decisions as sd

R = "experiments/results"
load = lambda n: json.load(open(f"{R}/{n}.json"))
star = lambda m, s: " **\\***" if s and abs(m) > 2 * s else ""


def wape_table(names):
    rows = ["| data | batas terbaik (oracle) | AMC12 | SES | GBM (lama) |", "|---|---|---|---|---|"]
    for n, lab in names:
        r = load(n)["results"]["semua"]
        cell = lambda m: (f'{r[m]["wape"]:.1f}%' if m == "amc12" else
                          f'{r[m]["wape"]:.1f}% ({r[m]["vs_amc12_pct"]:+.1f} ± {r[m]["vs_amc12_se"]:.1f}{star(r[m]["vs_amc12_pct"], r[m]["vs_amc12_se"])})')
        rows.append(f"| {lab} | {cell('oracle')} | {cell('amc12')} | {cell('ses')} | {cell('gbm')} |")
    return "\n".join(rows)


def pin_table(names):
    nm = {"ses_emp": "SES + kuantil empiris (per obat)", "ses_emp_pooled": "SES + kuantil empiris GABUNGAN (mesin `stat`)",
          "gbm": "GBM FarmaSight (lama)", "gbm_reg": "GBM teregularisasi", "oracle": "batas terbaik (oracle)"}
    rows = ["| data | metode | semua obat | reguler | intermiten |", "|---|---|---|---|---|"]
    for n, lab in names:
        r = load(n)["results"]
        for m in ("ses_emp", "ses_emp_pooled", "gbm", "gbm_reg", "oracle"):
            c = [f'{r[g][m]["vs_amc_emp_pct"]:+.2f} ± {r[g][m]["se"]:.2f}{star(r[g][m]["vs_amc_emp_pct"], r[g][m]["se"])}' for g in ("semua", "reg", "int")]
            rows.append(f"| {lab if m == 'ses_emp' else ''} | {nm[m]} | " + " | ".join(c) + " |")
    return "\n".join(rows)


def frontier_table(names, buf):
    rows = ["| data | metode | hari kosong turun, persediaan SAMA | persediaan turun, hari kosong SAMA |", "|---|---|---|---|"]
    for n, lab in names:
        per = load(n)["curves"]
        b = sd.boot(per, buf)
        for m, nm in sd.NAMES.items():
            rows.append(f"| {lab if m == 'ses_pool' else ''} | {nm} | {sd.ci(b[m][0])} | {sd.ci(b[m][1])} |")
    return "\n".join(rows)


S78, S78C, S156 = ("seed 1–8, 78 mgg"), ("seed 101–108, 78 mgg (baru)"), ("seed 1–5, 156 mgg")
md = f"""# Studi model dasar (tahap D)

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
- Selang keputusan = bootstrap atas seed (persentil 2,5–97,5). **\\*** = selisih > 2 galat baku.

## Hasil

### 1. Batas terbaik dan WAPE titik (horizon 1–2 minggu)
{wape_table([("base_78", S78), ("base_78_confirm", S78C), ("base_156", "seed 1–6, 156 mgg")])}

### 2. Akurasi kuantil (pinball, relatif terhadap "AMC + kuantil empiris"; negatif = lebih baik)
{pin_table([("bq_78", S78), ("bq_78_confirm", S78C), ("bq_156", "seed 1–6, 156 mgg")])}

### 3. Keputusan stok pada titik operasi SAMA (acuan: AMC + buffer 20%)
{frontier_table([("fr_78", S78), ("fr_78_confirm", S78C), ("fr_156", S156)], "0.2")}

Acuan AMC + buffer 30% (buffer lebih besar membuat AMC makin tidak efisien, sehingga selisihnya lebih besar):

{frontier_table([("fr_78_confirm", S78C)], "0.3")}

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
"""
open("experiments/BASE_MODEL.md", "w").write(md)
print("BASE_MODEL.md dibangun:", len(md.splitlines()), "baris")
