"""Ringkas hasil studi: python experiments/summarize.py <folder berisi *.json>.
Angka = perubahan pinball loss (%) terhadap 'tanpa_cuaca', rata-rata ± galat baku antar-seed. Negatif = lebih baik."""
import glob, json, os, sys

NAMES = {"mentah": "cuaca mentah (model saat ini)", "id_obat": "+ ID obat (kategori)", "eff": "sensitivitas per obat -> fitur GBM", "adj": "sensitivitas per obat -> offset pasca-model", "adj_r1": "offset, profil lag bersama (peringkat-1)",
         "mentah+eff": "mentah + sensitivitas"}
ORDER = ["pos_52", "pos_78_lag3", "pos_104", "pos_156", "pos_78_lag5", "neg_78"]

def fmt(e):
    se = e["delta_pct_se"]
    return f'{e["delta_pct_mean"]:+6.2f} ± {se:4.2f}' + ("  *" if se and abs(e["delta_pct_mean"]) > 2 * se else "   ")

def main(folder):
    files = {os.path.basename(f)[:-5]: f for f in glob.glob(os.path.join(folder, "*.json"))}
    for key in [k for k in ORDER if k in files]:
        r = json.load(open(files[key]))
        print(f'\n## {key}: {r["label"]} | {len(r["seeds"])} seed')
        print(f'{"varian":34s} {"semua":>16s} {"obat PEKA":>16s} {"obat TIDAK peka":>16s}')
        for v, e in r["variants"].items():
            if v == "tanpa_cuaca":
                continue
            print(f'{NAMES[v]:34s} {fmt(e["semua"]):>16s} {fmt(e["peka"]):>16s} {fmt(e["tidak_peka"]):>16s}')
    print("\n* = selisih > 2 galat baku (indikasi nyata). Tanpa tanda = tidak terbedakan dari nol.")

if __name__ == "__main__":
    main(sys.argv[1])
