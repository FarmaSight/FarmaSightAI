"""Konstanta dan asumsi model. Semua angka di sini adalah asumsi yang bisa diubah."""

VERSION = "0.1.0"

# Kuantil yang dilatih. Kuantil 0.1 dan 0.9 membentuk rentang prediksi 80%.
TAUS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
I_LO, I_MED, I_HI = 1, 3, 5  # indeks tau 0.10, 0.50, 0.90

MAX_HORIZON_WEEKS = 4          # model langsung (direct) untuk h = 1..4 minggu
MIN_WEEKS = 16                 # di bawah ini -> "Tinjau data"
MIN_BACKTEST_WEEKS = 36
SCALE_WINDOW = 8               # skala = rata-rata 8 minggu terakhir (menyetarakan antarobat)
EPS = 0.5                      # lantai skala agar tidak membagi nol

# Ambang risiko berdasarkan peluang habis dalam horizon (sesuai label di prototipe)
RISK_TINGGI, RISK_SEDANG, RISK_PANTAU = 0.60, 0.40, 0.20

SERVICE_LEVEL = 0.95
N_SAMPLES = 2000
WEEK_CORR = 0.30               # korelasi antarminggu pada simulasi permintaan kumulatif
CONFORMAL_ALPHA = 0.20         # target cakupan 80%
CALIB_FRAC = 0.20              # porsi terakhir tiap seri untuk kalibrasi conformal
MIN_CALIB = 20                 # kalibrasi minimal; di bawah ini conformal tidak dipakai
MAX_CENSOR_FACTOR = 3.0        # batas pengali koreksi hari kosong
SEED = 42

# Baseline AMC (asumsi, ubah sesuai kebijakan fasilitas)
AMC_WINDOW_WEEKS = 12
AMC_BUFFER = 0.20
EXPIRY_HORIZON_WEEKS = 12
EVAL_HORIZONS = (1, 2)

DISCLAIMER = (
    "Keluaran adalah saran berbasis model untuk ditinjau petugas, bukan keputusan otomatis. "
    "Akurasi baru dapat diklaim setelah backtest pada data historis yang representatif."
)

# Fitur cuaca: "raw" = kelompok lag mentah (bawaan, perilaku lama); "eff" = sensitivitas per obat x anomali hujan;
# "raw+eff" = keduanya. Hasil studi ada di experiments/ (README di sana).
import os
WEATHER_MODE = os.getenv("FARMASIGHT_WEATHER_MODE", "raw")   # raw | adj | eff | raw+eff | raw+adj  (lihat experiments/README.md)
SENS_MAX_LAG = 6               # lag hujan 0..6 minggu untuk estimasi sensitivitas
SENS_RIDGE = 1.0
SENS_MIN_ROWS = 20             # minimal baris untuk mengestimasi sensitivitas satu obat
WX_MIN_WEEKS = 30              # minimal minggu cuaca untuk menyesuaikan pola musim hujan
SENS_STRUCTURE = "free"        # "free": 7 koefisien lag bebas per obat; "rank1": satu profil lag bersama x amplitudo per obat
SENS_MIN_WEEKS = 90            # PENGAMAN: estimasi sensitivitas per obat hanya bila riwayat >= ini (bukti: 94 mgg membantu, 62 tidak, 47 merugikan)
# Mesin peramal: "stat" (bawaan: SES + kuantil galat empiris gabungan) atau "gbm" (model kuantil gradient boosting).
# Dasar: experiments/README.md (bagian model dasar). "stat" lebih baik pada riwayat pendek dan setara pada riwayat 3 tahun.
ENGINE = os.getenv("FARMASIGHT_ENGINE", "stat")
