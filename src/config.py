from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

RANDOM_SEED = 42
FS = 64000
WINDOW_SECONDS = 1.0
WINDOW_SIZE = int(FS * WINDOW_SECONDS)
BANDPASS_LOW_HZ = 2000.0
BANDPASS_HIGH_HZ = 12000.0

# 6203 rolling-element bearing geometric multipliers
BPFO_MULT = 3.05
BPFI_MULT = 4.95

CLASS_ORDER = ["Healthy", "Outer Race", "Inner Race", "Mixed Fault"]

BEARING_CLASS_MAP = {
    "K001": "Healthy", "K002": "Healthy", "K003": "Healthy",
    "K004": "Healthy", "K005": "Healthy", "K006": "Healthy",
    "KA01": "Outer Race", "KA03": "Outer Race", "KA04": "Outer Race",
    "KA05": "Outer Race", "KA06": "Outer Race", "KA07": "Outer Race",
    "KA08": "Outer Race", "KA09": "Outer Race", "KA15": "Outer Race",
    "KA16": "Outer Race", "KA22": "Outer Race", "KA30": "Outer Race",
    "KI01": "Inner Race", "KI03": "Inner Race", "KI04": "Inner Race",
    "KI05": "Inner Race", "KI07": "Inner Race", "KI08": "Inner Race",
    "KI14": "Inner Race", "KI16": "Inner Race", "KI17": "Inner Race",
    "KI18": "Inner Race", "KI21": "Inner Race",
    "KB23": "Mixed Fault", "KB24": "Mixed Fault", "KB27": "Mixed Fault",
}

DEFAULT_TEST_BEARINGS = ["K001", "KA01", "KI01", "KB23"]
PADERBORN_BASE_URL = "https://groups.uni-paderborn.de/kat/BearingDataCenter/"
