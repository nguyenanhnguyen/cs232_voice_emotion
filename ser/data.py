"""Dữ liệu ViSEC: chuẩn bị, chia fold, đọc âm thanh, làm xấu âm thanh, cache đặc trưng.

Phụ trách: TV1 (mục 1, 2, 3, 4, 6, 7) và TV3 (mục 5: làm xấu âm thanh).
Mọi phương pháp chỉ lấy dữ liệu qua các hàm ở đây, nên cả nhóm dùng chung
một cách chia, một thứ tự nhãn và một cách làm xấu âm thanh.
"""
from __future__ import annotations

import hashlib
import io
import os
import shutil
import subprocess
import tempfile
import time
import zlib
from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

# ---------------------------------------------------------------------------
# 1. Hằng số và đường dẫn: KHÔNG ai được đổi thứ tự LABELS
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SR = 16000
LABELS = ["angry", "happy", "neutral", "sad"]
LABEL2ID = {name: i for i, name in enumerate(LABELS)}
PROTOCOLS = ("PA", "PB", "PC", "PN")
SEEDS = (0, 1, 2)
N_FOLDS = 5
DOMINANT_SPEAKER = 0          # người nói chiếm 42% dữ liệu
TRAIN_ONLY, EXCLUDED = -1, -2  # giá trị đặc biệt trong splits.csv
# snr*: nhiễu TRẮNG; env*: nhiễu môi trường thật lấy từ dataset/noise/ (DEMAND). Hai loại tách tên riêng
# để cache/kết quả không bao giờ lẫn khi thêm/bớt file nhiễu.
CONDITIONS = ("clean", "snr20", "snr10", "snr5", "snr0", "env20", "env10", "env5", "env0",
              "mp3_64", "mp3_32", "mp3_16", "sr8k", "sr4k")


class _Paths:
    """Đường dẫn dùng chung. Đổi bằng configure() (test dùng thư mục tạm)."""

    def __init__(self):
        self.set(os.environ.get("SER_DATA_DIR", ROOT / "dataset"),
                 os.environ.get("SER_RESULTS_DIR", ROOT / "results"))

    def set(self, data_dir, results_dir):
        self.data = Path(data_dir)
        self.raw_parquet = self.data / "raw" / "visec_train.parquet"
        self.wav = self.data / "wav"
        self.meta = self.data / "meta.csv"
        self.splits = self.data / "splits.csv"
        self.noise = self.data / "noise"      # file .wav nhiễu môi trường cho điều kiện env* (fetch_noise)
        self.relabel = self.data / "relabel_100.csv"   # phiếu gán nhãn lại của nhóm (E0, relabel_sheet)
        self.results = Path(results_dir)
        self.cache = self.results / "cache"


PATHS = _Paths()


def configure(data_dir=None, results_dir=None):
    """Đổi thư mục dữ liệu/kết quả (ghi cả biến môi trường cho tiến trình con)."""
    data_dir = Path(data_dir or PATHS.data)
    results_dir = Path(results_dir or PATHS.results)
    os.environ["SER_DATA_DIR"], os.environ["SER_RESULTS_DIR"] = str(data_dir), str(results_dir)
    PATHS.set(data_dir, results_dir)
    load_meta.cache_clear()
    load_splits.cache_clear()
    _noise_files.cache_clear()
    _MEMO.clear()


def wav_path(index: int) -> Path:
    return PATHS.wav / f"{int(index):05d}.wav"


# ---------------------------------------------------------------------------
# 2. Chuẩn bị dữ liệu: parquet Hugging Face -> wav/00000.wav + meta.csv + splits.csv
# ---------------------------------------------------------------------------
def prepare(parquet: str | Path | None = None, overwrite: bool = False) -> pd.DataFrame:
    import pyarrow.parquet as pq

    parquet = Path(parquet or PATHS.raw_parquet)
    if not parquet.exists():
        raise FileNotFoundError(
            f"Không thấy {parquet}. Tải từ https://huggingface.co/datasets/Dennis290/ViSEC "
            "(data/train-00000-of-00001.parquet) và đặt vào dataset/raw/visec_train.parquet")
    PATHS.wav.mkdir(parents=True, exist_ok=True)
    rows, index = [], 0
    for batch in pq.ParquetFile(parquet).iter_batches(batch_size=256):
        for rec in batch.to_pylist():
            audio = rec["path"]
            y, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
            y = to_16k_mono(y.mean(axis=1), sr)
            pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
            out = wav_path(index)
            if overwrite or not out.exists():
                sf.write(out, pcm, SR, subtype="PCM_16")
            rows.append({
                "index": index,
                "speaker_id": int(rec["speaker_id"]),
                "emotion": str(rec["emotion"]).strip().lower(),
                "accent": str(rec["accent"]).strip().lower(),
                "gender": str(rec["gender"]).strip().lower(),
                "duration_s": round(len(pcm) / SR, 3),
                "source_name": Path(str(audio.get("path") or "")).name,
                "md5": hashlib.md5(pcm.tobytes()).hexdigest(),
            })
            index += 1
        print(f"  đã xuất {index} đoạn", end="\r")
    meta = pd.DataFrame(rows)
    bad = sorted(set(meta.emotion) - set(LABELS))
    if bad:
        raise ValueError(f"Nhãn lạ trong parquet: {bad}")
    meta.to_csv(PATHS.meta, index=False)
    load_meta.cache_clear()
    make_splits(meta.set_index("index")).to_csv(PATHS.splits, index=False)
    load_splits.cache_clear()
    print(f"\nXong: {len(meta)} đoạn -> {PATHS.wav}")
    print(describe(meta))
    return meta


def to_16k_mono(y: np.ndarray, sr: int) -> np.ndarray:
    if sr == SR:
        return y.astype(np.float32)
    g = gcd(SR, sr)
    return resample_poly(y, SR // g, sr // g).astype(np.float32)


def add_groups(meta: pd.DataFrame) -> pd.DataFrame:
    """Thêm 3 cột phục vụ chia dữ liệu không rò rỉ:
      dup_group  id nhóm âm thanh trùng hệt nhau (cùng md5); đoạn không trùng = nhóm riêng
      spk_group  gộp những người nói có chung một đoạn trùng (ViSEC có 8 nhóm như vậy)
      conflict   True nếu cùng âm thanh mà khác nhãn => loại khỏi mọi giao thức
    """
    meta = meta.copy()
    key = meta["md5"] if "md5" in meta else pd.Series(meta.index.astype(str), index=meta.index)
    meta["dup_group"] = pd.factorize(key)[0]
    meta["conflict"] = meta.groupby("dup_group").emotion.transform("nunique").gt(1)
    parent = {s: s for s in meta.speaker_id.unique()}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for spks in meta.groupby("dup_group").speaker_id.unique():
        for s in spks[1:]:
            parent[find(s)] = find(spks[0])
    meta["spk_group"] = meta.speaker_id.map(find)
    return meta


def describe(meta: pd.DataFrame) -> str:
    """Thống kê nhanh, dùng cho slide dữ liệu và kiểm tra E0 (file trùng)."""
    spk = meta.speaker_id.value_counts()
    meta = add_groups(meta)
    dup = meta[meta.duplicated("dup_group", keep=False)]
    cross = dup.groupby("dup_group").speaker_id.nunique().gt(1).sum()
    lines = [
        f"Số đoạn: {len(meta)} | người nói: {meta.speaker_id.nunique()} | "
        f"tổng {meta.duration_s.sum() / 3600:.2f} giờ | dài {meta.duration_s.min():.2f}–{meta.duration_s.max():.2f} s",
        "Cảm xúc: " + ", ".join(f"{k} {v}" for k, v in meta.emotion.value_counts().items()),
        "Vùng: " + ", ".join(f"{k} {v / len(meta):.0%}" for k, v in meta.accent.value_counts().items()),
        "Giới: " + ", ".join(f"{k} {v}" for k, v in meta.gender.value_counts().items()),
        f"Người nói {DOMINANT_SPEAKER}: {spk.get(DOMINANT_SPEAKER, 0)} đoạn "
        f"({spk.get(DOMINANT_SPEAKER, 0) / len(meta):.0%}); 10 người nhiều nhất: {spk.head(10).sum() / len(meta):.0%}",
        f"Âm thanh trùng hệt nhau (md5): {len(dup)} đoạn trong {dup.dup_group.nunique()} nhóm "
        f"({', '.join(f'{k} {v}' for k, v in dup.emotion.value_counts().items())}); "
        f"{cross} nhóm thuộc 2 người nói khác nhau; {dup[dup.conflict].dup_group.nunique()} nhóm khác nhãn "
        f"({int(meta.conflict.sum())} đoạn, bị loại)",
    ]
    return "\n".join(lines)


@lru_cache(maxsize=1)
def load_meta() -> pd.DataFrame:
    """meta.csv, chỉ mục là cột index. Thêm cột y (id nhãn theo LABELS) và các cột của add_groups."""
    meta = pd.read_csv(PATHS.meta).set_index("index").sort_index()
    meta["y"] = meta.emotion.map(LABEL2ID).astype(int)
    return add_groups(meta)


# ---------------------------------------------------------------------------
# 3. Chia dữ liệu: một file splits.csv chứa mọi giao thức × seed
#    cột PA_s0 ... PC_s2; giá trị = số fold, -1 = luôn ở train, -2 = loại bỏ
# ---------------------------------------------------------------------------
def make_splits(meta: pd.DataFrame) -> pd.DataFrame:
    """P-A: ngẫu nhiên phân tầng. P-B: theo người nói, người 0 luôn ở train.
    P-C: giống hệt P-B nhưng bỏ người 0 => test của P-B và P-C trùng nhau, so sánh cặp được.
    Ở P-A/B/C: các bản trùng hệt nhau luôn chung một fold; đoạn trùng mà khác nhãn bị loại.
    P-N: ngẫu nhiên "ngây thơ" như cách chia thường gặp, KHÔNG xử lý bản trùng (chỉ để đo mức
    điểm bị thổi phồng do bản trùng: so P-N với P-A)."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    meta = add_groups(meta)
    y = meta.emotion.map(LABEL2ID).to_numpy()
    ok = ~meta.conflict.to_numpy()
    dom_group = meta.spk_group[meta.speaker_id == DOMINANT_SPEAKER].unique()
    dominant = meta.spk_group.isin(dom_group).to_numpy()
    use_a = np.flatnonzero(ok)
    use_b = np.flatnonzero(ok & ~dominant)
    out = pd.DataFrame({"index": meta.index.to_numpy()})
    for seed in SEEDS:
        sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
        pa = np.full(len(meta), EXCLUDED)
        for k, (_, te) in enumerate(sgkf.split(use_a, y[use_a], meta.dup_group.to_numpy()[use_a])):
            pa[use_a[te]] = k
        pb = np.where(ok, TRAIN_ONLY, EXCLUDED)
        for k, (_, te) in enumerate(sgkf.split(use_b, y[use_b], meta.spk_group.to_numpy()[use_b])):
            pb[use_b[te]] = k
        out[f"PA_s{seed}"] = pa
        out[f"PB_s{seed}"] = pb
        out[f"PC_s{seed}"] = np.where(dominant, EXCLUDED, pb)
        pn = np.empty(len(meta), dtype=int)
        for k, (_, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(y, y)):
            pn[te] = k
        out[f"PN_s{seed}"] = pn
    return out


@lru_cache(maxsize=1)
def load_splits() -> pd.DataFrame:
    return pd.read_csv(PATHS.splits).set_index("index").sort_index()


def get_fold(protocol: str, seed: int, k: int, limit: int | None = None):
    """Trả về (train_idx, val_idx, test_idx) là các giá trị cột index.

    Validation (~20%) lấy từ phần train, không bao giờ đụng test, phân tầng theo nhãn:
      P-A: theo nhóm bản trùng (bản trùng không bị tách giữa train và val).
      P-B, P-C: theo NGƯỜI NÓI; người 0 luôn ở train.
      P-N: ngẫu nhiên theo từng đoạn.
    limit: chỉ giữ một tập con cố định gồm `limit` đoạn (để chạy thử nhanh).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    meta = load_meta()
    fold = load_splits().loc[meta.index, f"{protocol}_s{seed}"].to_numpy()
    idx = meta.index.to_numpy()
    if limit:
        keep = np.isin(idx, meta.sample(n=min(limit, len(meta)), random_state=0).index)
        idx, fold = idx[keep], fold[keep]
        meta = meta.loc[idx]
    test = idx[fold == k]
    pool_mask = (fold != k) & (fold != EXCLUDED)
    pool, sub = idx[pool_mask], meta[pool_mask]
    if protocol == "PA":
        cand, groups = np.ones(len(pool), bool), sub.dup_group.to_numpy()
    elif protocol == "PN":
        cand, groups = np.ones(len(pool), bool), pool
    else:
        cand = (sub.speaker_id != DOMINANT_SPEAKER).to_numpy() & (fold[pool_mask] != TRAIN_ONLY)
        groups = sub.spk_group.to_numpy()
    sgkf = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=1000 * seed + k)
    _, v = next(sgkf.split(pool[cand], sub.y.to_numpy()[cand], groups[cand]))
    val = pool[cand][v]
    train = np.setdiff1d(pool, val)
    return np.sort(train), np.sort(val), np.sort(test)


def check_splits(protocol: str, seed: int) -> None:
    """Tự kiểm tra: không trùng đoạn, không trùng bản sao âm thanh, không trùng người nói (P-B, P-C)
    giữa train/val/test; mỗi đoạn test đúng 1 lần; đoạn khác nhãn bị loại. P-N cố ý không xử lý bản trùng."""
    meta = load_meta()
    seen = []
    for k in range(N_FOLDS):
        tr, va, te = get_fold(protocol, seed, k)
        assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te)), "trùng đoạn"
        if protocol != "PN":
            d = [set(meta.dup_group.loc[a]) for a in (tr, va, te)]
            assert not (d[0] & d[2] or d[1] & d[2] or d[0] & d[1]), "bản trùng âm thanh bị tách giữa các tập"
            assert not meta.conflict.loc[np.concatenate([tr, va, te])].any(), "còn đoạn khác nhãn"
        if protocol in ("PB", "PC"):
            s = [set(meta.speaker_id.loc[a]) for a in (tr, va, te)]
            assert not (s[0] & s[2] or s[1] & s[2] or s[0] & s[1]), "trùng người nói"
            assert DOMINANT_SPEAKER not in s[1] | s[2]
        seen.extend(te)
    assert len(seen) == len(set(seen)), "một đoạn nằm trong 2 fold test"


# ---------------------------------------------------------------------------
# 4. Đọc âm thanh (đã làm xấu nếu condition khác "clean")
# ---------------------------------------------------------------------------
def load_audio(index: int, condition: str = "clean") -> np.ndarray:
    y, sr = sf.read(wav_path(index), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = to_16k_mono(y, sr)
    return degrade(y, condition, index)


# ---------------------------------------------------------------------------
# 5. Làm xấu âm thanh (TV3). Cùng (index, condition) luôn cho cùng kết quả.
# ---------------------------------------------------------------------------
def degrade(y: np.ndarray, condition: str, index: int) -> np.ndarray:
    if condition == "clean":
        return y
    if condition.startswith("snr"):
        return add_noise(y, float(condition[3:]), _rng(index, condition), real=False)
    if condition.startswith("env"):
        return add_noise(y, float(condition[3:]), _rng(index, condition), real=True)
    if condition.startswith("mp3_"):
        return mp3_roundtrip(y, int(condition[4:]))
    if condition.startswith("sr") and condition.endswith("k"):
        return band_limit(y, int(condition[2:-1]) * 1000)
    raise ValueError(f"Điều kiện lạ: {condition}. Hợp lệ: {CONDITIONS}")


def _rng(index: int, condition: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{int(index)}|{condition}".encode()))


@lru_cache(maxsize=1)
def _noise_files() -> tuple[Path, ...]:
    return tuple(sorted(PATHS.noise.rglob("*.wav"))) if PATHS.noise.exists() else ()


@lru_cache(maxsize=32)
def _read_noise(path: Path) -> np.ndarray:
    n, sr = sf.read(path, dtype="float32", always_2d=True)
    return to_16k_mono(n.mean(axis=1), sr)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator, real: bool = False) -> np.ndarray:
    """Trộn nhiễu ở đúng SNR. real=False: nhiễu trắng; real=True: một đoạn ngẫu nhiên của một file
    trong dataset/noise/ (chọn theo rng nên tái lập được)."""
    if real:
        files = _noise_files()
        if not files:
            raise FileNotFoundError(f"Điều kiện env* cần file .wav nhiễu trong {PATHS.noise} (xem README)")
        n = _read_noise(files[rng.integers(len(files))])
        n = np.tile(n, int(np.ceil((len(y) + 1) / max(len(n), 1))) + 1)
        start = rng.integers(0, len(n) - len(y))
        n = n[start:start + len(y)].copy()
    else:
        n = rng.standard_normal(len(y)).astype(np.float32)
    p_sig, p_noise = float(np.mean(y ** 2)), float(np.mean(n ** 2)) + 1e-12
    if p_sig < 1e-10:
        return y
    out = y + n * np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10)))
    peak = np.abs(out).max()
    if peak > 0.999:          # chỉnh cả tín hiệu lẫn nhiễu => SNR giữ nguyên
        out *= 0.999 / peak
    return out.astype(np.float32)


@lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
    raise RuntimeError("Cần ffmpeg: pip install imageio-ffmpeg (hoặc cài ffmpeg vào PATH)")


def mp3_roundtrip(y: np.ndarray, kbps: int) -> np.ndarray:
    """Nén MP3 (libmp3lame, CBR) rồi giải nén về 16 kHz; cắt/đệm về đúng độ dài gốc."""
    exe = ffmpeg_exe()
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16).tobytes()
    with tempfile.TemporaryDirectory() as tmp:
        mp3 = os.path.join(tmp, "x.mp3")
        subprocess.run([exe, "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1",
                        "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", f"{kbps}k", mp3],
                       input=pcm, check=True)
        dec = subprocess.run([exe, "-loglevel", "error", "-i", mp3, "-f", "s16le", "-ac", "1",
                              "-ar", str(SR), "pipe:1"], capture_output=True, check=True).stdout
    out = np.frombuffer(dec, dtype=np.int16).astype(np.float32) / 32768
    return _fit_length(out, len(y))


def band_limit(y: np.ndarray, target_sr: int) -> np.ndarray:
    """Hạ tần số lấy mẫu rồi nâng lại 16 kHz: mất toàn bộ thông tin trên target_sr/2."""
    g = gcd(SR, target_sr)
    low = resample_poly(y, target_sr // g, SR // g)
    return _fit_length(resample_poly(low, SR // g, target_sr // g).astype(np.float32), len(y))


def _fit_length(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


# ---------------------------------------------------------------------------
# 6. Cache đặc trưng: results/cache/{name}/{condition}.npz (index, X)
#    Trích một lần, mọi fold/seed/giao thức dùng lại. Ngắt giữa chừng vẫn giữ phần đã xong.
# ---------------------------------------------------------------------------
_MEMO: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
_MEMO_MAX = 4      # giữ trong RAM tối đa 4 bảng đặc trưng (log-mel 1 điều kiện ~270 MB)


def cached_features(name: str, condition: str, indices, extract, n_jobs: int = 1,
                    dtype=np.float32, chunk: int = 400) -> np.ndarray:
    """extract(index, condition) -> np.ndarray cùng shape cho mọi đoạn. Trả về X theo thứ tự indices."""
    path = PATHS.cache / name / f"{condition}.npz"
    key = str(path)
    if key in _MEMO:
        _MEMO[key] = _MEMO.pop(key)            # đưa lên cuối = vừa dùng
    else:
        if path.exists():
            with np.load(path) as z:
                _MEMO[key] = (z["index"], z["X"])
        else:
            _MEMO[key] = (np.empty(0, dtype=int), None)
        while len(_MEMO) > _MEMO_MAX:
            _MEMO.pop(next(iter(_MEMO)))
    have, X = _MEMO[key]
    indices = np.asarray(indices, dtype=int)
    missing = np.setdiff1d(indices, have)
    if len(missing):
        t0 = time.time()
        print(f"  [{name}/{condition}] trích {len(missing)} đoạn (n_jobs={n_jobs})")
        for s in range(0, len(missing), chunk):
            part = missing[s:s + chunk]
            if n_jobs == 1:
                feats = [extract(int(i), condition) for i in part]
            else:
                from joblib import Parallel, delayed
                feats = Parallel(n_jobs=n_jobs)(delayed(extract)(int(i), condition) for i in part)
            new = np.stack(feats).astype(dtype)
            have = np.concatenate([have, part])
            X = new if X is None else np.concatenate([X, new])
            _save_npz(path, have, X)
            _MEMO[key] = (have, X)
            done = s + len(part)
            print(f"    {done}/{len(missing)}  {time.time() - t0:.0f}s", end="\r")
        print()
    pos = pd.Index(have).get_indexer(indices)
    return X[pos]


def _save_npz(path: Path, index: np.ndarray, X: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez(f, index=index, X=X)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 7. Dữ liệu phụ: nhiễu môi trường (cho env*) và phiếu gán nhãn lại (E0)
# ---------------------------------------------------------------------------
NOISE_RECORD = "https://zenodo.org/api/records/1227121"      # DEMAND, Thiemann et al. 2013, CC BY-SA 3.0
NOISE_ENVS = ("DKITCHEN", "DLIVING", "OOFFICE", "PCAFETER", "STRAFFIC", "TBUS")   # nhà, văn phòng, căng tin, đường, xe buýt


def fetch_noise(envs=NOISE_ENVS) -> None:
    """Tải DEMAND bản 16 kHz, mỗi môi trường chỉ giữ kênh 1 => dataset/noise/demand/{ENV}.wav (~10 MB/file).
    File zip (~100 MB/môi trường) nằm trong thư mục tạm của hệ thống và tự xóa sau khi giải nén."""
    import json
    import urllib.request
    import zipfile

    def get(url, start=0):
        h = {"User-Agent": "cs232-ser", **({"Range": f"bytes={start}-"} if start else {})}
        return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)

    def download(url, path, size, md5):
        """Tải tiếp từ chỗ đứt (Range) khi mạng chập chờn; tối đa 20 lần nối lại."""
        with open(path, "wb") as fh:
            for attempt in range(20):
                try:
                    with get(url, fh.tell()) as r:
                        for b in iter(lambda: r.read1(1 << 20), b""):
                            fh.write(b)
                            md5.update(b)
                    if fh.tell() == size:
                        return
                except OSError as e:
                    print(f"    nối lại ({fh.tell() >> 20}/{size >> 20} MB): {e}")
                    time.sleep(min(30, 2 * (attempt + 1)))
        raise IOError(f"không tải được {url}")

    out = PATHS.noise / "demand"
    out.mkdir(parents=True, exist_ok=True)
    with get(NOISE_RECORD) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    for env in envs:
        dst = out / f"{env}.wav"
        if dst.exists():
            print(f"  {dst.name}: đã có")
            continue
        info, t0 = files[f"{env}_16k.zip"], time.time()
        with tempfile.TemporaryDirectory() as tmp:
            z, md5 = Path(tmp) / "a.zip", hashlib.md5()
            download(info["links"]["self"], z, info["size"], md5)
            if f"md5:{md5.hexdigest()}" != info["checksum"]:
                raise IOError(f"{env}: sai md5")
            with zipfile.ZipFile(z) as zf:
                name = next(n for n in zf.namelist() if n.endswith("ch01.wav"))
                part = dst.with_suffix(".part")
                part.write_bytes(zf.read(name))
                os.replace(part, dst)
        print(f"  {dst.name}: {sf.info(dst).duration:.0f} s, {time.time() - t0:.0f} s tải")
    _noise_files.cache_clear()


def relabel_sheet(n_per_class: int = 25) -> Path:
    """E0: phiếu gán nhãn lại MÙ (không ghi nhãn gốc) gồm n_per_class đoạn/nhãn gốc, bỏ đoạn khác nhãn,
    mỗi nhóm bản trùng lấy tối đa 1 đoạn. Không bao giờ ghi đè phiếu đã có (có thể đã được điền)."""
    path = PATHS.relabel
    if path.exists():
        raise FileExistsError(f"{path} đã có; xóa tay nếu thật sự muốn tạo lại")
    meta = load_meta()
    pool = meta[~meta.conflict].drop_duplicates("dup_group")
    pick = pool.groupby("emotion", group_keys=False).sample(n=n_per_class, random_state=0).sample(frac=1, random_state=0)
    pd.DataFrame({"index": pick.index,
                  "file": [wav_path(i).relative_to(PATHS.data).as_posix() for i in pick.index],
                  "emotion_moi": "", "nguoi_gan": "", "ghi_chu": ""}).to_csv(path, index=False, encoding="utf-8-sig")
    return path
