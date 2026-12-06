"""Demo nhận diện cảm xúc giọng nói tiếng Việt: 3 phương pháp trên cùng một đoạn âm thanh,
có thể làm xấu âm thanh (nhiễu, nén MP3, hạ tần số) trước khi đoán.

    python demo/app.py --train    # chạy MỘT lần: học 3 mô hình demo + chọn đoạn mẫu (~5-10 phút)
    python demo/app.py            # mở http://127.0.0.1:8000

Mô hình demo học trên phần train+val của fold 0 (giao thức PB, seed 0), cùng tham số với thí nghiệm.
Đoạn mẫu lấy từ tập test của chính fold đó => người nói trong mẫu chưa từng có trong dữ liệu học.
Đặc trưng tính bằng đúng các hàm của ser/ (không viết lại), nên giống hệt lúc chạy thí nghiệm.
"""
from __future__ import annotations

import base64
import io
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")

from ser import data as D                      # noqa: E402
from ser import experiment as X                # noqa: E402
from ser import pp1_handcrafted as P1          # noqa: E402
from ser import pp2_cnn as P2                  # noqa: E402
from ser import pp3_pretrained as P3           # noqa: E402

MODELS, SAMPLES = HERE / "models", HERE / "samples"
PROTOCOL, SEED, FOLD = "PB", 0, 0
PORT = 8000
# (mã, tên hiển thị, phương pháp/cấu hình trong runs.csv)
METHODS = [("pp1", "PP1 · MFCC + SVM", "pp1/mfcc"),
           ("pp2", "PP2 · Log-mel + CNN", "pp2/logmel"),
           ("pp3", "PP3 · PhoWhisper + MLP", "pp3/whisper_wavg")]
CONDITIONS = {"clean": "Sạch (gốc)", "snr10": "Nhiễu trắng SNR 10 dB", "snr0": "Nhiễu trắng SNR 0 dB",
              "env5": "Nhiễu môi trường SNR 5 dB", "mp3_16": "Nén MP3 16 kbps",
              "sr8k": "Hạ tần số 8 kHz", "sr4k": "Hạ tần số 4 kHz"}
MAX_SECONDS = 15


# ======================= Học mô hình demo (chạy một lần) =======================
def norm_stats(Xtr, axis):
    Xf = Xtr.astype(np.float32)
    return Xf.mean(axis=axis), Xf.std(axis=axis) + 1e-5


def train_all():
    import joblib
    import torch
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    meta = D.load_meta()
    tr, va, te = D.get_fold(PROTOCOL, SEED, FOLD)
    ytr, yva, yte = (meta.y.loc[i].to_numpy() for i in (tr, va, te))
    MODELS.mkdir(exist_ok=True)
    probs = {}

    # PP1: giống pp1.train (chọn C theo UA val rồi học lại trên train+val)
    print("PP1 MFCC + SVM")
    F = {k: P1.features("mfcc", "clean", i) for k, i in (("tr", tr), ("va", va), ("te", te))}

    def make(C):
        svm = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced", random_state=SEED)
        return make_pipeline(StandardScaler(), CalibratedClassifierCV(svm, ensemble=False))
    best = max(P1.C_GRID, key=lambda C: X.ua_score(yva, X.full_proba(make(C).fit(F["tr"], ytr), F["va"]).argmax(1)))
    svm = make(best).fit(np.concatenate([F["tr"], F["va"]]), np.concatenate([ytr, yva]))
    joblib.dump(svm, MODELS / "pp1_mfcc.joblib")
    probs["pp1"] = X.full_proba(svm, F["te"])

    # PP2: giống pp2.train (chuẩn hóa từng dải mel bằng thống kê train)
    print("PP2 Log-mel + CNN")
    F = {k: P2.features("logmel", "clean", i) for k, i in (("tr", tr), ("va", va), ("te", te))}
    mu, sd = norm_stats(F["tr"], axis=(0, 2))
    mu, sd = mu[:, None], sd[:, None]
    net = P2.build_model(P2.CONFIGS["logmel"]["width"])
    predict = X.train_torch(net, F["tr"], ytr, F["va"], yva, seed=SEED,
                            prep=lambda b: torch.from_numpy(((b.astype(np.float32) - mu) / sd)[:, None]),
                            epochs=P2.EPOCHS, batch_size=P2.BATCH, lr=P2.LR, weight_decay=P2.WEIGHT_DECAY,
                            patience=P2.PATIENCE)
    probs["pp2"] = predict(F["te"])
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd},
               MODELS / "pp2_logmel.pt")

    # PP3: giống pp3.train cấu hình whisper_wavg (MLP trên trung bình có trọng số 13 lớp)
    print("PP3 PhoWhisper + MLP")
    F = {k: P3.features("whisper_wavg", "clean", i) for k, i in (("tr", tr), ("va", va), ("te", te))}
    mu, sd = norm_stats(F["tr"], axis=0)
    net = P3.LayerWeightedMLP(n_layers=F["tr"].shape[1], dim=F["tr"].shape[2])
    predict = X.train_torch(net, F["tr"], ytr, F["va"], yva, seed=SEED,
                            prep=lambda b: torch.from_numpy((b.astype(np.float32) - mu) / sd),
                            epochs=P3.EPOCHS, batch_size=P3.BATCH, lr=P3.LR, weight_decay=P3.WEIGHT_DECAY,
                            patience=P3.PATIENCE)
    probs["pp3"] = predict(F["te"])
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "mu": mu, "sd": sd},
               MODELS / "pp3_whisper_wavg.pt")

    ua = {m: round(X.ua_score(yte, probs[m].argmax(1)), 1) for m in probs}
    print("UA trên test fold 0:", ua)
    pick_samples(meta, te, yte, probs["pp3"])
    (MODELS / "info.json").write_text(json.dumps(
        {"fold": f"{PROTOCOL} seed {SEED} fold {FOLD}", "n_train": int(len(tr) + len(va)), "n_test": int(len(te)),
         "ua_test_fold": ua}, ensure_ascii=False, indent=1), encoding="utf-8")


def pick_samples(meta, te, yte, p3):
    """Mỗi cảm xúc: 2 đoạn PP3 đoán đúng chắc chắn nhất + 1 đoạn PP3 đoán sai (trường hợp hạn chế).
    Chỉ lấy đoạn 2-6 giây, mỗi người nói tối đa 1 đoạn để mẫu đa dạng."""
    if SAMPLES.exists():
        shutil.rmtree(SAMPLES)
    SAMPLES.mkdir()
    sub = meta.loc[te].assign(pred=p3.argmax(1), conf=p3.max(1))
    sub = sub[sub.duration_s.between(2, 6)]
    rows, used_spk, used_md5 = [], set(), set()
    for y, label in enumerate(D.LABELS):
        for correct, n in ((True, 2), (False, 1)):
            c = sub[(sub.y == y) & ((sub.pred == y) == correct)].sort_values("conf", ascending=False)
            for idx, r in c.iterrows():
                if n == 0:
                    break
                if r.speaker_id in used_spk or r.md5 in used_md5:      # không lấy 2 mẫu cùng người / bản trùng
                    continue
                used_spk.add(r.speaker_id); used_md5.add(r.md5); n -= 1
                name = f"{label}_{idx:05d}.wav"
                shutil.copy(D.wav_path(idx), SAMPLES / name)
                rows.append({"file": name, "label": label, "speaker": int(r.speaker_id), "gender": r.gender,
                             "accent": r.accent, "duration": round(float(r.duration_s), 1),
                             "hard": not correct})          # PP3 đoán sai lúc chọn mẫu = ca khó
    (SAMPLES / "samples.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã chọn {len(rows)} đoạn mẫu vào {SAMPLES}")


# ======================= Dự đoán =======================
class Demo:
    def __init__(self):
        import joblib
        import torch
        if not (MODELS / "info.json").exists():
            sys.exit("Chưa có mô hình demo. Chạy trước: python demo/app.py --train")
        self.torch = torch
        self.svm = joblib.load(MODELS / "pp1_mfcc.joblib")
        self.cnn = self._load(MODELS / "pp2_logmel.pt", P2.build_model(P2.CONFIGS["logmel"]["width"]))
        self.mlp = self._load(MODELS / "pp3_whisper_wavg.pt", P3.LayerWeightedMLP())
        self.info = json.loads((MODELS / "info.json").read_text(encoding="utf-8"))
        self.ua = self._ua_by_condition()
        self.lock = threading.Lock()
        print("Đang nạp PhoWhisper...")
        self.predict(np.zeros(D.SR, dtype=np.float32))          # nạp sẵn mô hình, lần đoán đầu không bị chậm

    def _load(self, path, net):
        ck = self.torch.load(path, weights_only=False)
        net.load_state_dict(ck["state"])
        return net.eval(), ck["mu"], ck["sd"]

    def _ua_by_condition(self):
        """UA trung bình 3 seed trên PB ở từng điều kiện, lấy từ results/runs.csv (bảng trong report.md)."""
        try:
            runs = X.load_runs()
        except Exception:
            return {}
        runs = runs[runs.protocol == PROTOCOL]
        runs = runs.assign(name=runs.method + "/" + runs.config)
        tab = runs.groupby(["name", "condition"]).UA.mean()
        return {code: {c: round(float(tab.get((name, c), np.nan)), 1) for c in CONDITIONS
                       if (name, c) in tab.index} for code, _, name in METHODS}

    def _softmax(self, net, x):
        with self.torch.no_grad():
            return self.torch.softmax(net(self.torch.from_numpy(x)), dim=1)[0].numpy()

    def predict(self, y):
        # Dùng nguyên các hàm trích đặc trưng của ser/: chúng đọc âm thanh qua D.load_audio,
        # nên tạm thay D.load_audio bằng hàm trả về đúng tín hiệu y (khóa lại để các request không lẫn nhau).
        with self.lock:
            original = D.load_audio
            D.load_audio = lambda index, condition="clean": y
            try:
                f1 = P1.mfcc_stats(0, "clean")
                f2 = P2.logmel(0, "clean")
                f3 = P3.extract_embedding("whisper", 0, "clean")
            finally:
                D.load_audio = original
        cnn, mu2, sd2 = self.cnn
        mlp, mu3, sd3 = self.mlp
        return {"pp1": X.full_proba(self.svm, f1[None])[0],
                "pp2": self._softmax(cnn, ((f2.astype(np.float32) - mu2) / sd2)[None, None]),
                "pp3": self._softmax(mlp, ((f3.astype(np.float32) - mu3) / sd3)[None])}


def decode(data: bytes) -> np.ndarray:
    """Mọi định dạng (wav, mp3, webm ghi từ micro...) -> 16 kHz mono float32, tối đa MAX_SECONDS."""
    r = subprocess.run([D.ffmpeg_exe(), "-loglevel", "error", "-i", "pipe:0", "-t", str(MAX_SECONDS),
                        "-f", "s16le", "-ac", "1", "-ar", str(D.SR), "pipe:1"], input=data, capture_output=True)
    if r.returncode or not r.stdout:
        raise ValueError("Không đọc được file âm thanh (định dạng lạ hoặc file hỏng).")
    out = r.stdout
    return np.frombuffer(out, dtype=np.int16).astype(np.float32) / 32768


def wav_b64(y: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1, 1), D.SR, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


# ======================= Web server =======================
class Handler(BaseHTTPRequestHandler):
    demo: Demo = None

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

    def do_GET(self):
        path = self.path.split("?", 1)[0]          # bỏ tham số, vd. /?sample=...&cond=...
        if path == "/":
            return self._send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/config":
            samples = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
            return self._json({"labels": D.LABELS, "conditions": CONDITIONS, "samples": samples,
                               "methods": [{"code": c, "name": n} for c, n, _ in METHODS],
                               "ua": self.demo.ua, "info": self.demo.info})
        name = path.removeprefix("/samples/")
        if name != path and (SAMPLES / name).is_file() and "/" not in name and ".." not in name:
            return self._send((SAMPLES / name).read_bytes(), "audio/wav")
        self._send(b"Not found", "text/plain", 404)

    def do_POST(self):
        if self.path != "/predict":
            return self._send(b"Not found", "text/plain", 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if req.get("sample"):
                name = Path(req["sample"]).name
                raw = (SAMPLES / name).read_bytes()
            else:
                raw = base64.b64decode(req["audio"].split(",", 1)[-1])
            y = decode(raw)
            if len(y) < D.SR // 4:
                return self._json({"error": "Âm thanh quá ngắn (cần ít nhất 0,25 giây)."}, 400)
            cond = req.get("condition", "clean")
            if cond not in CONDITIONS:
                return self._json({"error": f"Điều kiện lạ: {cond}"}, 400)
            y = D.degrade(y, cond, 0)
            probs = self.demo.predict(y)
            self._json({"audio": wav_b64(y), "duration": round(len(y) / D.SR, 1),
                        "probs": {k: [round(float(p), 4) for p in v] for k, v in probs.items()}})
        except ValueError as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:                       # báo lỗi lên giao diện thay vì làm sập server
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if sys.argv[1:] == ["--train"]:
        train_all()
    else:
        Handler.demo = Demo()
        # 127.0.0.1 thay vì localhost: trên Windows "localhost" thử IPv6 trước, mỗi request chậm thêm ~2 s
        print(f"Demo tại http://127.0.0.1:{PORT}  (Ctrl+C để dừng)", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
