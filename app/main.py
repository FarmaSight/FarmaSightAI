"""FarmaSight AI service. Dipanggil server-ke-server oleh Laravel (bukan langsung dari browser)."""
from __future__ import annotations
import hashlib
import hmac
import os
from collections import OrderedDict
from datetime import date
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from . import config as C
from .apriori import mine_rules
from .backtest import run_backtest
from .forecasting import run_predictions
from .schemas import (AssociationRequest, AssociationResponse, BacktestRequest, BacktestResponse,
                      PredictionRequest, PredictionResponse)
from .synthetic import make_dataset, make_transactions

app = FastAPI(title="FarmaSight AI", version=C.VERSION,
              description="Peringatan dini kekosongan obat, saran pemesanan, keterkaitan obat (Apriori), dan backtest.")


def require_key(x_api_key: str | None = Header(default=None)):
    """Jika FARMASIGHT_API_KEY diatur, setiap permintaan /v1 wajib menyertakan header X-API-Key."""
    expected = os.getenv("FARMASIGHT_API_KEY")
    if expected and not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="API key tidak valid.")


_cache: OrderedDict[str, PredictionResponse] = OrderedDict()
_CACHE_MAX = 32


@app.get("/health")
def health():
    return {"status": "ok", "version": C.VERSION}


@app.post("/v1/predictions", response_model=PredictionResponse, dependencies=[Depends(require_key)])
def predictions(req: PredictionRequest):
    """Prediksi kekosongan + saran pemesanan untuk semua obat satu fasilitas (model gabungan antarobat).
    Hasil di-cache berdasarkan isi permintaan, sehingga pembukaan halaman berulang tidak melatih ulang."""
    key = hashlib.sha256(req.model_dump_json().encode()).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    res = run_predictions(req)
    _cache[key] = res
    if len(_cache) > _CACHE_MAX:
        _cache.popitem(last=False)
    return res


@app.post("/v1/associations", response_model=AssociationResponse, dependencies=[Depends(require_key)])
def associations(req: AssociationRequest):
    return mine_rules(req.transactions, req.min_support, req.min_confidence,
                      req.max_itemset_size, req.max_rules, req.names)


@app.post("/v1/backtest", response_model=BacktestResponse, dependencies=[Depends(require_key)])
def backtest(req: BacktestRequest):
    try:
        return run_backtest(req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/v1/demo/dataset", dependencies=[Depends(require_key)])
def demo_dataset(drugs: int = Query(15, ge=1, le=15), weeks: int = Query(78, ge=16, le=156),
                 seed: int = 7, horizon_days: int = Query(14, ge=7, le=28)):
    """Payload sintetis siap pakai untuk /v1/predictions dan /v1/backtest, dan untuk seeder Laravel."""
    return make_dataset(n_drugs=drugs, weeks=weeks, seed=seed, end=date.today(), horizon_days=horizon_days)


@app.get("/v1/demo/transactions", dependencies=[Depends(require_key)])
def demo_transactions(n: int = Query(2000, ge=100, le=20000), seed: int = 11):
    return make_transactions(n=n, seed=seed)
