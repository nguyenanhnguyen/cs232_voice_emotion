"""PP1: đặc trưng âm học thủ công + SVM RBF. Phụ trách: TV1.

Ba khối đặc trưng (trích một lần, cache theo điều kiện):
  mfcc    240 chiều: MFCC 40 + Δ + ΔΔ (khung 25 ms, bước 10 ms) -> mean, std theo thời gian
  egemaps  88 chiều: bộ chuẩn eGeMAPSv02 (openSMILE), mức cả đoạn
  pitch     8 chiều: F0 bằng pYIN (60–500 Hz), đổi sang semitone quanh trung vị của đoạn
Cấu hình = tổ hợp khối; so "x" với "x+pitch" là thí nghiệm E4.
"""
from __future__ import annotations

import numpy as np

from . import data as D
from . import experiment as X

CONFIGS = {
    "mfcc": ["mfcc"],
    "egemaps": ["egemaps"],
    "pitch": ["pitch"],
    "mfcc+pitch": ["mfcc", "pitch"],
    "egemaps+pitch": ["egemaps", "pitch"],
    "all": ["mfcc", "egemaps", "pitch"],
}
C_GRID = (0.1, 1, 10)
N_FFT, HOP = 400, 160          # 25 ms, 10 ms ở 16 kHz


def mfcc_stats(index: int, condition: str) -> np.ndarray:
    import librosa
    y = D.load_audio(index, condition)
    m = librosa.feature.mfcc(y=y, sr=D.SR, n_mfcc=40, n_fft=N_FFT, hop_length=HOP, n_mels=64)
    width = min(9, m.shape[1] - (1 - m.shape[1] % 2))        # delta cần số khung lẻ >= 3
    feats = [m]
    if width >= 3:
        feats += [librosa.feature.delta(m, width=width, order=1), librosa.feature.delta(m, width=width, order=2)]
    else:
        feats += [np.zeros_like(m), np.zeros_like(m)]
    F = np.vstack(feats)
    return np.concatenate([F.mean(axis=1), F.std(axis=1)]).astype(np.float32)


_SMILE = None


def egemaps(index: int, condition: str) -> np.ndarray:
    global _SMILE
    import opensmile
    if _SMILE is None:
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    y = D.load_audio(index, condition)
    return np.nan_to_num(_SMILE.process_signal(y, D.SR).to_numpy()[0]).astype(np.float32)


PITCH_NAMES = ["log2_median_hz", "std_st", "p5_st", "p95_st", "range_st", "slope_st_per_s",
               "mean_abs_delta_st", "voiced_ratio"]


def pitch_stats(index: int, condition: str) -> np.ndarray:
    return pitch_from_signal(D.load_audio(index, condition))


def pitch_from_signal(y: np.ndarray) -> np.ndarray:
    """8 thống kê cao độ. Semitone = 12·log2(f0 / trung vị f0 của đoạn) => bỏ bớt chênh giọng
    cao/thấp giữa người nói, chỉ giữ hình dạng ngữ điệu. log2_median_hz giữ lại cao độ tuyệt đối."""
    import librosa
    f0, _, _ = librosa.pyin(y, fmin=60, fmax=500, sr=D.SR, frame_length=1024, hop_length=HOP)
    voiced = ~np.isnan(f0)
    ratio = float(voiced.mean()) if len(f0) else 0.0
    if voiced.sum() < 3:
        return np.array([0, 0, 0, 0, 0, 0, 0, ratio], dtype=np.float32)
    f = f0[voiced]
    med = float(np.median(f))
    st = 12 * np.log2(f / med)
    t = np.flatnonzero(voiced) * HOP / D.SR
    p5, p95 = np.percentile(st, [5, 95])
    slope = float(np.polyfit(t, st, 1)[0]) if np.ptp(t) > 0 else 0.0
    return np.array([np.log2(med), st.std(), p5, p95, p95 - p5, slope, np.abs(np.diff(st)).mean(), ratio],
                    dtype=np.float32)


EXTRACTORS = {"mfcc": mfcc_stats, "egemaps": egemaps, "pitch": pitch_stats}
CACHE_BLOCKS = tuple(f"pp1_{b}" for b in EXTRACTORS)     # thư mục con trong results/cache/


def features(config: str, condition: str, indices, n_jobs: int = 1) -> np.ndarray:
    return np.hstack([D.cached_features(f"pp1_{b}", condition, indices, EXTRACTORS[b], n_jobs=n_jobs)
                      for b in CONFIGS[config]])


def train(config, Xtr, ytr, Xva, yva, seed):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    def make(C):
        # StandardScaler học trên train => không rò thống kê của test.
        # CalibratedClassifierCV(ensemble=False) = cách thay SVC(probability=True) mà sklearn >= 1.9 khuyến nghị:
        # hiệu chỉnh sigmoid qua 5 fold nội bộ để có xác suất, rồi học lại SVM trên toàn bộ train.
        svm = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced", random_state=seed)
        return make_pipeline(StandardScaler(), CalibratedClassifierCV(svm, ensemble=False))
    return X.fit_select(make, C_GRID, Xtr, ytr, Xva, yva)
