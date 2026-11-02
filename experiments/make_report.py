"""Membangun experiments/README.md dari experiments/results/*.json (tabel otomatis, tanpa salin manual)."""
import json, math, os

R = "experiments/results"
load = lambda n: json.load(open(f"{R}/{n}.json"))
NAMES = {"mentah": "cuaca mentah (model saat ini, bawaan)", "id_obat": "+ ID obat sebagai kategori",
         "eff": "sensitivitas per obat -> fitur GBM", "adj": "sensitivitas per obat -> offset pasca-model (`adj`)",
         "adj_r1": "offset, profil lag bersama (peringkat-1)", "adj_oracle": "ORACLE: sensitivitas benar diketahui (batas atas)"}
G = (("semua", "semua obat"), ("peka", "obat peka"), ("tidak_peka", "obat tidak peka"))

def cell(e):
    m, s = e["delta_pct_mean"], e["delta_pct_se"]
    star = " **\\***" if s and abs(m) > 2 * s else ""
    return f"{m:+.2f} ± {s:.2f}{star}"

def table(names, title, only=None, note=""):
    out = []
    for n in names:
        r = load(n)
        out.append(f"**{title.get(n, n) if isinstance(title, dict) else title}** ({len(r['seeds'])} seed: {r['seeds'][0]}–{r['seeds'][-1]}, {r['weeks']} minggu)\n")
        out.append("| varian | " + " | ".join(g[1] for g in G) + " |\n|---|---|---|---|")
        for v, e in r["variants"].items():
            if v == "tanpa_cuaca" or (only and v not in only):
                continue
            out.append(f"| {NAMES[v]} | " + " | ".join(cell(e[g[0]]) for g in G) + " |")
        out.append("")
    return "\n".join(out)

def pooled(a, b, v):
    ra, rb = load(a)["variants"][v], load(b)["variants"][v]
    row = []
    for g, _ in G:
        m = (ra[g]["delta_pct_mean"] + rb[g]["delta_pct_mean"]) / 2
        s = math.sqrt(ra[g]["delta_pct_se"] ** 2 + rb[g]["delta_pct_se"] ** 2) / 2
        row.append(f"{m:+.2f} ± {s:.2f}" + (" **\\***" if abs(m) > 2 * s else ""))
    return row

ident = open(f"{R}/identifiability.txt").read().strip()
md = f"""# Studi sinyal cuaca di model (tahap C)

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
  galat baku antar-seed. **\\*** = selisih > 2 galat baku.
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
{ident}
```
Profil lag obat peka memuncak di lag 2–3 (sesuai yang ditanam); obat tidak peka ≈ 0. Tetapi |t| obat peka hanya 2,6 (52 mgg)
sampai 4,1 (156 mgg): tipis.

### 2. Kontrol positif, 78 minggu
{table(["pos_78_lag3"], "Estimator terbaru")}
{table(["pos_78_extra"], "Varian awal")}
{table(["oracle_78"], "Oracle", only={"adj", "adj_oracle"})}
Catatan: varian `eff` di tabel ini memakai definisi **selisih** (sudah dikoreksi dari hitung ganda); definisi pertama (non-selisih)
memberi +1,39 ± 0,53, tidak lebih baik.

### 3. Kurva ukuran data
{table(["size_104", "size_156"], {"size_104": "104 minggu (jendela estimasi ≈ 62)", "size_156": "156 minggu (jendela estimasi ≈ 94)"}, only={"adj", "adj_r1", "adj_oracle"})}

### 4. Kontrol negatif (efek cuaca sengaja TIDAK ada)
{table(["neg_78", "neg_156"], {"neg_78": "78 minggu", "neg_156": "156 minggu"})}
Cuaca mentah tidak mengarang apa pun. `adj` merugikan pada data pendek (+2,7% pada 78 minggu): inilah alasan pengaman 90 minggu.

### 5. Ketahanan: efek di lag 4–5 minggu (bukan 2–3), 156 minggu
{table(["lag5_156"], "Lag efek 4–5", only={"mentah", "adj", "adj_oracle"})}

### 6. Konfirmasi dengan seed baru (101–106), 156 minggu
{table(["confirm_pos_156"], "Efek cuaca ADA")}
{table(["confirm_neg_156"], "Efek cuaca TIDAK ada")}

**Gabungan 156 minggu, seed 1–6 dan 101–106** (estimasi terbaik; hasil seed pengembangan saja terlalu optimistis):

| varian | semua obat | obat peka | obat tidak peka |
|---|---|---|---|
| `adj` (estimasi) | {" | ".join(pooled("size_156", "confirm_pos_156", "adj"))} |
| oracle | {" | ".join(pooled("size_156", "confirm_pos_156", "adj_oracle"))} |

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
"""
open("experiments/README.md", "w").write(md)
print("README.md dibangun:", len(md.splitlines()), "baris")
