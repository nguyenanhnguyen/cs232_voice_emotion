"""Kiểm thử trên dữ liệu TỔNG HỢP (không cần ViSEC, không cần mạng, ~1 phút).

Chạy trong thư mục cs232_doan_SER:  python -m pytest -q
Mỗi cảm xúc tổng hợp có cao độ, ngữ điệu và độ to khác nhau => mô hình đúng phải vượt xa 25% UA.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ser import data as D            # noqa: E402
from ser import experiment as X      # noqa: E402

F0 = {"angry": 260, "happy": 220, "neutral": 150, "sad": 110}
GLIDE = {"angry": 0, "happy": 60, "neutral": 0, "sad": -30}
AMP = {"angry": 0.6, "happy": 0.4, "neutral": 0.25, "sad": 0.12}


def tone(f_start, f_end, dur, amp=0.3, rng=None):
    t = np.arange(int(dur * D.SR)) / D.SR
    phase = 2 * np.pi * np.cumsum(f_start + (f_end - f_start) * t / dur) / D.SR
    y = amp * (np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)) / 1.75
    if rng is not None:
        y = y + 0.003 * rng.standard_normal(len(t))
    return y.astype(np.float32)


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("ser")
    D.configure(root / "dataset", root / "results")
    D.PATHS.wav.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(240):
        spk = 0 if i < 90 else 1 + i % 15          # người 0 chiếm 37%, giống ViSEC bị lệch
        emo = D.LABELS[i % 4]
        f0 = F0[emo] * (1 + 0.05 * (spk % 3 - 1))
        y = tone(f0, f0 + GLIDE[emo], rng.uniform(1.0, 2.0), AMP[emo], rng)
        sf.write(D.wav_path(i), y, D.SR, subtype="PCM_16")
        rows.append({"index": i, "speaker_id": spk, "emotion": emo, "accent": ["north", "south", "central"][spk % 3],
                     "gender": ["male", "female"][spk % 2], "duration_s": round(len(y) / D.SR, 3), "md5": f"u{i}"})
    meta = pd.DataFrame(rows)
    # giống ViSEC: 1 cặp trùng thuộc 2 người nói khác nhau (100: người 11, 104: người 15, cùng angry)
    # và 1 cặp trùng khác nhãn (120 angry, 121 happy)
    meta.loc[[100, 104], "md5"] = "dupA"
    meta.loc[[120, 121], "md5"] = "dupB"
    meta.to_csv(D.PATHS.meta, index=False)
    D.make_splits(meta.set_index("index")).to_csv(D.PATHS.splits, index=False)
    D.PATHS.noise.mkdir()                                   # "nhiễu môi trường" giả: tiếng ù 50 Hz + nhiễu hồng nhẹ
    t = np.arange(3 * D.SR) / D.SR
    sf.write(D.PATHS.noise / "hum.wav", 0.2 * np.sin(2 * np.pi * 50 * t) + 0.01 * rng.standard_normal(len(t)), D.SR)
    D.configure(root / "dataset", root / "results")
    return root


# --------------------------------------------------------------------------- chia dữ liệu
def test_splits(synth):
    meta = D.load_meta()
    for p in D.PROTOCOLS:
        for s in D.SEEDS:
            D.check_splits(p, s)            # không trùng đoạn/người, mỗi đoạn test đúng 1 lần
    dom = set(meta.index[meta.speaker_id == D.DOMINANT_SPEAKER])
    for k in range(D.N_FOLDS):
        trb, _, teb = D.get_fold("PB", 0, k)
        trc, _, tec = D.get_fold("PC", 0, k)
        assert np.array_equal(teb, tec)     # P-B và P-C dùng chung tập test => so sánh cặp
        assert dom <= set(trb) and not dom & set(trc)
    splits = D.load_splits()
    abc = splits[[c for c in splits.columns if not c.startswith("PN")]]
    assert abc.loc[[120, 121]].eq(D.EXCLUDED).all().all()             # khác nhãn => loại ở P-A/B/C
    assert (abc.loc[100] == abc.loc[104]).all()                        # bản trùng luôn chung fold ở P-A/B/C
    assert meta.spk_group.loc[100] == meta.spk_group.loc[104]          # 2 người nói bị gộp nhóm
    counts = splits["PA_s0"][splits["PA_s0"] >= 0].value_counts()
    assert counts.min() >= 238 // D.N_FOLDS - 2
    assert (splits["PN_s0"] >= 0).all()                                # P-N: dùng mọi đoạn, kể cả bản trùng
    for p in ("PA", "PB", "PC"):                                       # thêm P-N không làm đổi cách chia cũ
        old = D.make_splits(meta[[c for c in meta.columns if c not in ("y", "dup_group", "conflict", "spk_group")]])
        assert (old[f"{p}_s1"].to_numpy() == splits[f"{p}_s1"].to_numpy()).all()


# --------------------------------------------------------------------------- độ đo
def test_metrics():
    from sklearn.metrics import balanced_accuracy_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 4000)
    rand = rng.integers(0, 4, 4000)
    assert abs(X.ua_score(y, rand) - 25) < 3
    assert X.ua_score(y, rand) == pytest.approx(balanced_accuracy_score(y, rand) * 100)
    neutral = np.full_like(y, D.LABEL2ID["neutral"])
    assert X.ua_score(y, neutral) == pytest.approx(25)          # đoán toàn 1 lớp: UA = 25
    assert X.scores(y, neutral)["WA"] == pytest.approx(np.mean(y == 2) * 100)
    assert X.ua_score(y, y) == 100
    groups = rng.integers(0, 40, 4000)
    lo, hi = X.bootstrap_ci(y, rand, groups, n_boot=200)
    assert lo <= X.ua_score(y, rand) <= hi
    same = X.paired_bootstrap(y, rand, rand, groups, n_boot=100)
    assert same["diff"] == 0 and same["lo"] == 0 == same["hi"]
    better = np.where(rng.random(4000) < 0.5, y, rand)
    assert X.paired_bootstrap(y, rand, better, groups, n_boot=200)["lo"] > 0


# --------------------------------------------------------------------------- làm xấu âm thanh
def test_degrade_deterministic_and_correct(synth):
    y = D.load_audio(3)                     # đoạn "sad", nhỏ tiếng => không bị chỉnh biên độ
    for c in D.CONDITIONS:
        if c.startswith("mp3") and not _has_ffmpeg():
            continue
        a, b = D.degrade(y, c, 3), D.degrade(y, c, 3)
        assert len(a) == len(y) and np.array_equal(a, b), c
    assert not np.array_equal(D.degrade(y, "snr10", 3), D.degrade(y, "snr10", 4))
    for kind in ("snr", "env"):
        for snr in (20, 10, 5):
            noise = D.degrade(y, f"{kind}{snr}", 3) - y
            assert 10 * np.log10(np.mean(y ** 2) / np.mean(noise ** 2)) == pytest.approx(snr, abs=0.1)
    hum = np.abs(np.fft.rfft(D.degrade(y, "env0", 3) - y))       # env* dùng đúng file nhiễu: đỉnh ở 50 Hz
    assert abs(np.fft.rfftfreq(len(y), 1 / D.SR)[hum.argmax()] - 50) < 2
    white = np.random.default_rng(0).standard_normal(D.SR).astype(np.float32) * 0.1
    spec = np.abs(np.fft.rfft(D.band_limit(white, 8000))) ** 2
    freqs = np.fft.rfftfreq(D.SR, 1 / D.SR)
    assert spec[freqs > 4200].sum() < 0.01 * spec[freqs < 3800].sum()


def _has_ffmpeg():
    try:
        D.ffmpeg_exe()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(not _has_ffmpeg(), reason="chưa có ffmpeg")
def test_mp3_roundtrip():
    y = tone(200, 200, 1.0, 0.3)
    for kbps, min_corr in ((64, 0.95), (16, 0.6)):
        out = D.mp3_roundtrip(y, kbps)
        assert len(out) == len(y)
        assert np.corrcoef(out, y)[0, 1] > min_corr, kbps


# --------------------------------------------------------------------------- PP1
def test_pitch_semitone():
    from ser.pp1_handcrafted import PITCH_NAMES, pitch_from_signal
    flat = dict(zip(PITCH_NAMES, pitch_from_signal(tone(200, 200, 1.0))))
    assert flat["log2_median_hz"] == pytest.approx(np.log2(200), abs=0.05)
    assert flat["std_st"] < 0.3 and flat["voiced_ratio"] > 0.8
    glide = dict(zip(PITCH_NAMES, pitch_from_signal(tone(150, 300, 1.0))))   # lên đúng 1 quãng tám
    assert 9 < glide["range_st"] < 13 and glide["slope_st_per_s"] > 8


def test_end_to_end_pp1_and_report(synth):
    from ser import pp1_handcrafted as pp1
    res = X.run(pp1, "pp1", "mfcc", protocols=("PB", "PA"), seeds=(0,), folds=(0, 1),
                conditions=("clean", "snr10", "sr8k"), n_jobs=2)       # n_jobs=2: thử cả đường song song
    clean = res[(res.condition == "clean") & (res.protocol == "PB")].iloc[0]
    assert clean.UA > 60, clean.UA
    X.run(pp1, "pp1", "mfcc+pitch", protocols=("PB",), seeds=(0,), folds=(0, 1), n_jobs=2)
    pred = pd.read_csv(X.preds_path(D.PATHS.results, "pp1", "mfcc", "PB"))
    assert set(pred.condition) == {"clean", "snr10", "sr8k"}
    assert np.allclose(pred[X.PROB_COLS].sum(axis=1), 1, atol=1e-3)
    # chạy lại cùng (seed, điều kiện) phải THAY chứ không nhân đôi dòng
    X.run(pp1, "pp1", "mfcc", protocols=("PB",), seeds=(0,), folds=(0, 1), n_jobs=1)
    assert len(pd.read_csv(X.preds_path(D.PATHS.results, "pp1", "mfcc", "PB"))) == len(pred)
    text = X.report().read_text(encoding="utf-8")
    for section in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5."):
        assert section in text
    assert (D.PATHS.results / "robustness.png").exists() and (D.PATHS.results / "confusion.png").exists()


def test_relabel_archive_info(synth, capsys):
    import run
    sheet = pd.read_csv(D.relabel_sheet(n_per_class=5), encoding="utf-8-sig")
    assert len(sheet) == 20 and "emotion" not in sheet.columns          # phiếu mù: không lộ nhãn gốc
    with pytest.raises(FileExistsError):                                # không bao giờ ghi đè phiếu đã điền
        D.relabel_sheet()
    meta = D.load_meta()
    sheet["emotion_moi"] = meta.emotion.loc[sheet["index"]].to_numpy()
    sheet.to_csv(D.PATHS.relabel, index=False, encoding="utf-8-sig")
    assert any("Cohen κ = 1.00" in line for line in X._relabel_section())
    D.PATHS.results.mkdir(exist_ok=True)
    (D.PATHS.results / "runs.csv").touch(exist_ok=True)
    run.main(["archive", "t1", "--note", "thử"])
    snap = D.PATHS.results / "archive" / "t1"
    assert (snap / "runs.csv").exists() and not (snap / "cache").exists() and (snap / "GHI_CHU.txt").exists()
    with pytest.raises(SystemExit):
        run.main(["archive", "t1"])                                     # không ghi đè ảnh chụp cũ
    (D.PATHS.cache / "pp9_cu").mkdir(parents=True)
    run.storage()
    assert "cache/pp9_cu" in capsys.readouterr().out.split("KHÔNG CÒN DÙNG")[0]
    import io
    tee = run._Tee(io.StringIO(), io.StringIO())                        # transformers gọi sys.stdout.isatty()
    assert tee.isatty() is False and tee.write("a") == 1


# --------------------------------------------------------------------------- PP2
def test_end_to_end_pp2(synth, monkeypatch):
    from ser import pp2_cnn as pp2
    monkeypatch.setattr(pp2, "EPOCHS", 3)
    x = pp2.logmel(0, "clean")
    assert x.shape == (pp2.N_MELS, pp2.N_FRAMES) and x.dtype == np.float16
    model = pp2.build_model()
    assert 20_000 < sum(p.numel() for p in model.parameters()) < 30_000
    res = X.run(pp2, "pp2", "logmel_specaug", protocols=("PB",), seeds=(0,), folds=(0,), n_jobs=1)
    assert 0 <= res.UA.iloc[0] <= 100


# --------------------------------------------------------------------------- PP3 (embedding giả, không tải mô hình)
def test_pp3_heads(synth, monkeypatch):
    from ser import pp3_pretrained as pp3
    meta = D.load_meta()

    def fake(model, index, condition):
        rng = np.random.default_rng(index)
        y = int(meta.y.loc[index])
        if model == "e2v":
            scores = np.full(9, 0.05)
            scores[pp3.E2V_TO_OURS[y]] = 0.6
            return np.concatenate([rng.normal(size=768), scores])
        E = rng.normal(size=(pp3.N_LAYERS, 768))
        E[6, 32 * y:32 * (y + 1)] += 1.5       # chỉ lớp 6 chứa thông tin cảm xúc (rải trên 32 chiều/lớp)
        return E

    monkeypatch.setattr(pp3, "extract_embedding", fake)
    monkeypatch.setattr(pp3, "EPOCHS", 15)
    run = lambda cfg: X.run(pp3, "pp3", cfg, seeds=(0,), folds=(0,)).UA.iloc[0]   # noqa: E731
    assert run("w2v2_L6") > 80
    assert run("w2v2_L0") < 60
    assert run("w2v2_wavg") > 80
    assert run("e2v_zeroshot") == 100
