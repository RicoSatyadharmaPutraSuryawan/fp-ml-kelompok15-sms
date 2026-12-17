"""Konfigurasi global eksperimen (seed, path, label)."""
from pathlib import Path

SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "dataset_sms_spam_v1.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

DATA_URL = (
    "https://raw.githubusercontent.com/Andikazidanef15/"
    "Sentiment-Analysis-on-Indonesian-SMS-Dataset/main/dataset_sms_spam_v1.csv"
)
DATA_SHA256 = "206e8cb15de401b499df4323c58527e9e6eb9e70608bafabeec3516a6d0d717c"

LABELS = {0: "normal", 1: "penipuan", 2: "promo"}
