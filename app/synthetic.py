"""Generator data sintetis untuk tahap konsep (sesuai proposal: data sintetis dulu, data mitra kemudian).
Tidak ada data pasien. Sebagian obat sengaja peka cuaca, intermiten, atau berriwayat pendek."""
from __future__ import annotations
from datetime import date, timedelta
import numpy as np

# nama, satuan, rata-rata mingguan, peka-hujan, musiman, intermiten, stok (dalam minggu pemakaian), lead (hari), pack
DRUGS = [
    ("paracetamol-500", "Parasetamol 500 mg", "tablet", 420, 0.35, 0.15, False, 1.1, 7, 100),
    ("amoxicillin-500", "Amoksisilin 500 mg", "kapsul", 260, 0.20, 0.10, False, 2.4, 7, 100),
    ("ors", "Oralit", "sachet", 90, 0.45, 0.20, False, 1.6, 7, 50),
    ("ctm-4", "CTM 4 mg", "tablet", 180, 0.10, 0.25, False, 4.0, 7, 100),
    ("antacid", "Antasida DOEN", "tablet", 150, 0.05, 0.05, False, 3.2, 7, 100),
    ("ibuprofen-400", "Ibuprofen 400 mg", "tablet", 200, 0.15, 0.10, False, 1.9, 7, 100),
    ("vit-b", "Vitamin B kompleks", "tablet", 120, 0.00, 0.05, False, 6.0, 7, 100),
    ("omeprazole-20", "Omeprazol 20 mg", "kapsul", 110, 0.05, 0.05, False, 2.8, 14, 30),
    ("metformin-500", "Metformin 500 mg", "tablet", 300, 0.00, 0.02, False, 3.5, 14, 100),
    ("amlodipine-10", "Amlodipin 10 mg", "tablet", 280, 0.00, 0.02, False, 1.4, 14, 30),
    ("captopril-25", "Kaptopril 25 mg", "tablet", 140, 0.00, 0.02, False, 5.0, 14, 100),
    ("salbutamol-2", "Salbutamol 2 mg", "tablet", 60, 0.25, 0.10, True, 2.0, 7, 100),
    ("cetirizine-10", "Cetirizin 10 mg", "tablet", 130, 0.05, 0.10, False, 3.0, 7, 100),
    ("zinc-20", "Zink 20 mg", "tablet", 70, 0.35, 0.10, True, 1.2, 7, 100),
    ("new-drug-e", "Obat baru E", "tablet", 50, 0.0, 0.0, False, 2.0, 7, 10),
]
TX_PAIRS = [("amoxicillin-500", "paracetamol-500", 0.45), ("paracetamol-500", "ctm-4", 0.35),
            ("ors", "zinc-20", 0.60), ("metformin-500", "amlodipine-10", 0.30),
            ("omeprazole-20", "antacid", 0.25), ("ibuprofen-400", "omeprazole-20", 0.40)]


def monday(d: date) -> date:
    return d - timedelta(days=d.weekday())


def make_weather(weeks: int, end: date, rng) -> list[dict]:
    start = monday(end) - timedelta(weeks=weeks - 1)
    out = []
    for i in range(weeks):
        wk = start + timedelta(weeks=i)
        woy = wk.isocalendar().week
        rain = max(0.0, 55 + 45 * np.sin(2 * np.pi * (woy - 40) / 52.18) + rng.normal(0, 25))
        temp = 27.5 + 1.2 * np.sin(2 * np.pi * (woy - 18) / 52.18) + rng.normal(0, 0.5)
        out.append({"week_start": wk.isoformat(), "rainfall_mm": round(float(rain), 1), "temp_c": round(float(temp), 1)})
    return out


def make_dataset(n_drugs: int = 15, weeks: int = 78, seed: int = 7, end: date | None = None,
                 horizon_days: int = 14, rain_scale: float = 1.0, rain_lag: int = 3, truth_out: dict | None = None) -> dict:
    """Mengembalikan payload yang sah untuk POST /v1/predictions (dan /v1/backtest bila weeks >= 36)."""
    rng = np.random.default_rng(seed)
    end = end or date.today()
    weather = make_weather(weeks, end, rng)
    rain = np.array([w["rainfall_mm"] for w in weather])
    rain_z = (rain - rain.mean()) / rain.std()
    start = monday(end) - timedelta(weeks=weeks - 1)
    drugs = []
    for (did, name, unit, base, rain_b, seas, interm, stock_w, lead, pack) in DRUGS[:n_drugs]:
        n_w = 10 if did == "new-drug-e" else weeks   # riwayat pendek -> "Tinjau data"
        off = weeks - n_w
        hist, levels = [], []
        for i in range(off, weeks):
            lag_rain = rain_z[max(0, i - rain_lag):max(1, i - rain_lag + 2)].mean()   # efek hujan tertunda (bawaan 2-3 minggu)
            lvl = base * (1 + 0.002 * i) * (1 + seas * np.sin(2 * np.pi * i / 52.18)) * (1 + rain_scale * rain_b * lag_rain)
            levels.append(float(max(lvl, 1)))
            if interm:
                true = rng.binomial(1, 0.55) * rng.lognormal(np.log(max(lvl, 1) / 0.55), 0.5)
            else:
                true = rng.gamma(shape=25, scale=max(lvl, 1) / 25)
            so = int(rng.choice([0, 0, 0, 0, 0, 0, 0, 0, 2, 3])) if (i % 7 == 0 and base > 100) else 0
            obs = true * (7 - so) / 7
            hist.append({"week_start": (start + timedelta(weeks=i)).isoformat(),
                         "demand": round(float(obs)), "stockout_days": so})
        if truth_out is not None:
            truth_out[did] = {"levels": levels, "interm": bool(interm)}
        recent = np.mean([h["demand"] for h in hist[-8:]])
        drugs.append({"drug_id": did, "name": name, "unit": unit,
                      "stock_on_hand": float(round(recent * stock_w)), "on_order": 0,
                      "lead_time_days": lead, "review_period_days": 7, "pack_size": pack, "history": hist})
    return {"facility_id": "demo-fktp", "horizon_days": horizon_days, "service_level": 0.95,
            "drugs": drugs, "weather": weather}


def make_transactions(n: int = 2000, seed: int = 11) -> dict:
    """Transaksi resep sintetis (hanya daftar obat, tanpa identitas pasien) dengan pasangan obat tertanam."""
    rng = np.random.default_rng(seed)
    ids = [d[0] for d in DRUGS[:-1]]
    pop = np.array([d[3] for d in DRUGS[:-1]], dtype=float)
    pop /= pop.sum()
    tx = []
    for _ in range(n):
        items = set(rng.choice(ids, size=rng.integers(1, 4), replace=False, p=pop))
        for a, b, p in TX_PAIRS:
            if a in items and rng.random() < p:
                items.add(b)
        tx.append(sorted(items))
    return {"transactions": tx, "names": {d[0]: d[1] for d in DRUGS},
            "min_support": 0.03, "min_confidence": 0.4}
