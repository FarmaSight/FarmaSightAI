from __future__ import annotations
from datetime import date
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class WeekRecord(BaseModel):
    week_start: date
    demand: float = Field(ge=0, description="Pemakaian obat selama minggu tersebut")
    stockout_days: int = Field(0, ge=0, le=7, description="Jumlah hari obat kosong pada minggu itu")


class WeatherWeek(BaseModel):
    week_start: date
    rainfall_mm: float | None = None
    temp_c: float | None = None


class DrugInput(BaseModel):
    drug_id: str
    name: str
    unit: str = "tablet"
    stock_on_hand: float = Field(ge=0)
    on_order: float = Field(0, ge=0)
    lead_time_days: int = Field(7, ge=1, le=28)
    review_period_days: int = Field(7, ge=1, le=28)
    pack_size: int = Field(1, ge=1)
    history: list[WeekRecord]

    @model_validator(mode="after")
    def _check_window(self):
        if self.lead_time_days + self.review_period_days > 28:
            raise ValueError("lead_time_days + review_period_days maksimal 28 hari")
        return self


class PredictionRequest(BaseModel):
    facility_id: str = "demo"
    horizon_days: int = Field(14, ge=7, le=28)
    service_level: float = Field(0.95, ge=0.5, le=0.99)
    drugs: list[DrugInput] = Field(min_length=1)
    weather: list[WeatherWeek] = Field(default_factory=list)


Risk = Literal["tinggi", "sedang", "pantau", "rendah", "tinjau_data"]


class WeeklyForecast(BaseModel):
    week_offset: int
    p10: float
    p50: float
    p90: float


class Recommendation(BaseModel):
    reorder_point: float
    safety_stock: float
    order_up_to: float
    order_quantity: float
    should_reorder: bool
    coverage_days_after_order: float | None


class Reason(BaseModel):
    key: Literal["pola_pemakaian", "sinyal_cuaca", "stok_pengaman"]
    label: str
    text: str
    value: float | None = None


class DrugPrediction(BaseModel):
    drug_id: str
    name: str
    unit: str
    status: Literal["ok", "insufficient_data"]
    model: str | None = None
    risk: Risk
    stockout_probability: float | None = None
    days_to_stockout: float | None = None
    days_to_stockout_beyond_cap: bool = False
    demand_forecast: list[WeeklyForecast] = []
    recommendation: Recommendation | None = None
    reasons: list[Reason] = []
    notes: list[str] = []


class Summary(BaseModel):
    total_drugs: int
    by_risk: dict[str, int]
    reorder_suggestions: int
    max_stockout_probability: float | None


class PredictionMeta(BaseModel):
    model_version: str
    engine: str = "gbm"
    horizon_days: int
    trained_rows: int
    conformal_q: float | None
    conformal_n: int
    weather_used: bool
    disclaimer: str


class PredictionResponse(BaseModel):
    facility_id: str
    predictions: list[DrugPrediction]
    summary: Summary
    meta: PredictionMeta


# ---------- Apriori ----------
class AssociationRequest(BaseModel):
    transactions: list[list[str]] = Field(
        min_length=1, description="Satu transaksi resep = daftar drug_id. Tanpa identitas pasien."
    )
    min_support: float = Field(0.05, gt=0, le=1)
    min_confidence: float = Field(0.4, gt=0, le=1)
    max_itemset_size: int = Field(3, ge=2, le=4)
    max_rules: int = Field(50, ge=1, le=500)
    names: dict[str, str] = Field(default_factory=dict)


class Rule(BaseModel):
    antecedent: list[str]
    consequent: str
    support: float
    confidence: float
    lift: float
    count: int
    text: str


class AssociationResponse(BaseModel):
    n_transactions: int
    rules: list[Rule]
    note: str


# ---------- Backtest ----------
class BacktestDrug(BaseModel):
    drug_id: str
    name: str
    lead_time_days: int = Field(7, ge=1, le=28)
    review_period_days: int = Field(7, ge=1, le=28)
    pack_size: int = Field(1, ge=1)
    unit_cost: float = Field(1.0, ge=0)
    history: list[WeekRecord]

    @model_validator(mode="after")
    def _check_window(self):
        if self.lead_time_days + self.review_period_days > 28:
            raise ValueError("lead_time_days + review_period_days maksimal 28 hari")
        return self


class BacktestRequest(BaseModel):
    facility_id: str = "demo"
    drugs: list[BacktestDrug] = Field(min_length=1)
    weather: list[WeatherWeek] = Field(default_factory=list)
    train_frac: float = Field(0.5, ge=0.3, le=0.7)
    service_level: float = Field(0.95, ge=0.5, le=0.99)
    amc_buffer: float = Field(0.20, ge=0, le=1)
    expiry_horizon_weeks: int = Field(12, ge=4, le=52)


class Indicator(BaseModel):
    key: str
    label: str
    baseline: float | None
    farmasight: float | None
    change_pct: float | None
    target: str
    target_met: bool | None


class BacktestDrugResult(BaseModel):
    drug_id: str
    name: str
    stockout_days_baseline: float
    stockout_days_farmasight: float
    expiry_risk_baseline: float
    expiry_risk_farmasight: float


class ServicePoint(BaseModel):
    service_level: float
    cover_weeks: float
    stockout_days: float


class MatchedComparison(BaseModel):
    """Perbandingan pada titik operasi SAMA terhadap AMC+buffer (bukan dua titik berbeda)."""
    amc_buffer: float
    amc_cover_weeks: float
    amc_stockout_days: float
    farmasight_stockout_days_same_cover: float | None
    stockout_reduction_pct: float | None
    farmasight_cover_same_stockouts: float | None
    inventory_reduction_pct: float | None
    curve: list[ServicePoint]
    note: str


class BacktestResponse(BaseModel):
    facility_id: str
    test_weeks: int
    indicators: list[Indicator]
    per_drug: list[BacktestDrugResult]
    skipped: list[str]
    assumptions: list[str]
    disclaimer: str
    matched: MatchedComparison | None = None
