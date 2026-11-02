"""Ringkas base_frontier dengan bootstrap antar-seed. Kurva rata-rata per metode (persediaan = minggu cakupan, hari kosong total),
lalu bandingkan pada titik operasi SAMA terhadap AMC+buffer (acuan: 10%, 20% [praktik LPLPO], 30%).
 - 'hari kosong turun': pada persediaan yang sama dengan titik AMC acuan.   - 'persediaan turun': pada hari kosong yang sama.
Positif = lebih baik dari AMC. Selang = persentil 2,5-97,5 bootstrap atas seed."""
import json, sys
import numpy as np

NAMES = {"ses_pool": "SES + kuantil empiris", "gbm": "GBM FarmaSight (mesin lama)", "gbm_reg": "GBM teregularisasi"}
rng = np.random.default_rng(0)


def mean_curves(per):
    out = {}
    for m in per[0]:
        keys = per[0][m].keys()
        out[m] = {k: (float(np.mean([cv[m][k][0] for cv in per])), float(np.mean([cv[m][k][1] for cv in per]))) for k in keys}
    return out


def env(points):
    c = sorted(points)
    return np.array([p[0] for p in c]), np.minimum.accumulate(np.array([p[1] for p in c]))


def reductions(mc, buf):
    cov, so = mc["amc"][buf]
    res = {}
    for m in NAMES:
        xs, ys = env(list(mc[m].values()))
        so_m = float(np.interp(cov, xs, ys)) if xs[0] <= cov <= xs[-1] else None
        inv = float(np.interp(-so, -ys, xs)) if ys[-1] <= so <= ys[0] else None
        res[m] = ((so - so_m) / so * 100 if so_m is not None and so > 0 else None,
                  (cov - inv) / cov * 100 if inv is not None else None)
    return res, (cov, so)


def boot(per, buf, B=1000):
    vals = {m: ([], []) for m in NAMES}
    for _ in range(B):
        idx = rng.integers(0, len(per), len(per))
        r, _ = reductions(mean_curves([per[i] for i in idx]), buf)
        for m in NAMES:
            for j in (0, 1):
                if r[m][j] is not None:
                    vals[m][j].append(r[m][j])
    return vals


def ci(v):
    return "n/a" if len(v) < 50 else f"{np.mean(v):+6.1f}  [{np.percentile(v, 2.5):+6.1f}; {np.percentile(v, 97.5):+6.1f}]"


def show(path):
    r = json.load(open(path)); per = r["curves"]
    print(f'\n##### {path.split("/")[-1]} | {r["weeks"]} minggu, {len(r["seeds"])} seed')
    mc = mean_curves(per)
    print("Kurva rata-rata (persediaan, hari kosong):")
    for m in ("amc", "ses_pool", "gbm", "gbm_reg"):
        pts = sorted(mc[m].items(), key=lambda kv: kv[1][0])
        print(f"  {m:9s}", " ".join(f"({c:.2f},{s:4.1f})" for _, (c, s) in pts))
    for buf, name in (("0.1", "AMC buffer 10%"), ("0.2", "AMC buffer 20% (praktik LPLPO)"), ("0.3", "AMC buffer 30%")):
        _, (cov, so) = reductions(mc, buf)
        b = boot(per, buf)
        print(f"\nAcuan {name}: persediaan {cov:.2f} mgg, hari kosong {so:.1f}")
        print(f'  {"metode":26s} {"hari kosong turun (%) pada persediaan SAMA":>46s} {"persediaan turun (%) pada hari kosong SAMA":>46s}')
        for m, nm in NAMES.items():
            print(f"  {nm:26s} {ci(b[m][0]):>46s} {ci(b[m][1]):>46s}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        show(p)
