from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis

from src.config import (
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    BEARING_CLASS_MAP,
    BPFI_MULT,
    BPFO_MULT,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FS,
    WINDOW_SIZE,
)


def _band_peak(freqs: np.ndarray, mag: np.ndarray, target_hz: float, tol_hz: float = 5.0) -> float:
    mask = (freqs >= target_hz - tol_hz) & (freqs <= target_hz + tol_hz)
    return float(np.max(mag[mask])) if np.any(mask) else 0.0


def _load_channels(mat_path: Path) -> dict[str, np.ndarray]:
    mat = loadmat(str(mat_path))
    key = [k for k in mat.keys() if not k.startswith("__")][0]
    y_struct = mat[key][0, 0]["Y"][0]
    channels = {}
    for ch in y_struct:
        name = str(ch["Name"][0])
        if name in ("phase_current_1", "phase_current_2", "vibration_1"):
            channels[name] = np.asarray(ch["Data"][0], dtype=np.float64)
    return channels


def build_feature_dataset(
    raw_dir: str | Path = DATA_RAW_DIR,
    output_csv: str | Path = DATA_PROCESSED_DIR / "paderborn_features.csv",
) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    b_bp, a_bp = butter(4, [BANDPASS_LOW_HZ / (FS / 2), BANDPASS_HIGH_HZ / (FS / 2)], btype="band")
    freqs = np.fft.rfftfreq(WINDOW_SIZE, d=1.0 / FS)
    rows = []

    for mat_file in sorted(raw_path.rglob("*.mat")):
        bearing_code = next((c for c in BEARING_CLASS_MAP if c in str(mat_file).upper()), None)
        if not bearing_code:
            continue

        parts = mat_file.stem.split("_")
        op_cond = "_".join(parts[:3]) if len(parts) >= 3 else "N15_M07_F10"
        rpm = 1500.0 if parts[0].upper() == "N15" else 900.0
        fr = rpm / 60.0
        bpfo_hz, bpfi_hz = BPFO_MULT * fr, BPFI_MULT * fr

        ch = _load_channels(mat_file)
        if not all(k in ch for k in ("phase_current_1", "phase_current_2", "vibration_1")):
            continue

        i1, i2, vib = ch["phase_current_1"], ch["phase_current_2"], ch["vibration_1"]
        n_windows = min(len(i1), len(i2), len(vib)) // WINDOW_SIZE

        for w in range(n_windows):
            s, e = w * WINDOW_SIZE, (w + 1) * WINDOW_SIZE
            w_i1, w_i2, w_vib = i1[s:e], i2[s:e], vib[s:e]

            vib_filt = filtfilt(b_bp, a_bp, w_vib)
            fft_mag = np.abs(np.fft.rfft(vib_filt)) / WINDOW_SIZE
            env = np.abs(hilbert(vib_filt))
            env_mag = np.abs(np.fft.rfft(env - np.mean(env))) / WINDOW_SIZE

            rows.append({
                "Bearing_ID": bearing_code,
                "Operating_Condition": op_cond,
                "I1_Mean": float(np.mean(w_i1)),
                "I2_Mean": float(np.mean(w_i2)),
                "I1_RMS": float(np.sqrt(np.mean(w_i1 ** 2))),
                "I2_RMS": float(np.sqrt(np.mean(w_i2 ** 2))),
                "I1_Variance": float(np.var(w_i1)),
                "I1_Kurtosis": float(kurtosis(w_i1, fisher=False)),
                "Vib_RMS": float(np.sqrt(np.mean(w_vib ** 2))),
                "Vib_Variance": float(np.var(w_vib)),
                "Vib_Kurtosis": float(kurtosis(w_vib, fisher=False)),
                "FFT_Dom_Amp": float(np.max(fft_mag)),
                "Env_BPFO_Amp": _band_peak(freqs, env_mag, bpfo_hz),
                "Env_BPFI_Amp": _band_peak(freqs, env_mag, bpfi_hz),
                "Fault_Class": BEARING_CLASS_MAP[bearing_code],
            })

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    return df
