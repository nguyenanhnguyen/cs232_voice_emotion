"""PP3: mô hình học sẵn (ĐÓNG BĂNG) + bộ phân loại nhỏ. Phụ trách: TV3.

Embedding (trích một lần, cache theo điều kiện; nên chạy trên GPU):
  w2v2     nguyenvulebinh/wav2vec2-base-vi  13 lớp ẩn × 768, mean-pool theo thời gian   (CC BY-NC 4.0)
  whisper  vinai/PhoWhisper-small (encoder) 13 lớp × 768; chỉ mean-pool ceil(giây × 50) khung
           thật, KHÔNG lấy phần đệm tới 30 s mà Whisper tự thêm                        (BSD-3)
  e2v      emotion2vec/emotion2vec_plus_base qua funasr: embedding 768 + điểm 9 cảm xúc
Cấu hình:
  {w2v2|whisper}_L{k}   Logistic Regression trên lớp k (vẽ đường UA theo lớp, E2)
  {w2v2|whisper}_wavg   MLP trên trung bình có trọng số học được của 13 lớp (Pepino et al. 2021)
  e2v_lr                Logistic Regression trên embedding emotion2vec+
  e2v_zeroshot          không huấn luyện: lấy 4/9 điểm cảm xúc của emotion2vec+ (mốc tham chiếu)
"""
from __future__ import annotations

import math
from functools import partial

import numpy as np
import torch
from torch import nn

from . import data as D
from . import experiment as X

HF_IDS = {"w2v2": "nguyenvulebinh/wav2vec2-base-vi",
          "whisper": "vinai/PhoWhisper-small",
          "e2v": "emotion2vec/emotion2vec_plus_base"}
CACHE_BLOCKS = tuple(f"pp3_{m}" for m in HF_IDS)          # thư mục con trong results/cache/
N_LAYERS = 13
E2V_DIM, E2V_TO_OURS = 768, [0, 3, 4, 6]   # vị trí angry, happy, neutral, sad trong 9 nhãn emotion2vec+
CONFIGS = {**{f"{m}_L{k}": {"model": m, "layer": k} for m in ("w2v2", "whisper") for k in range(N_LAYERS)},
           **{f"{m}_wavg": {"model": m, "layer": "wavg"} for m in ("w2v2", "whisper")},
           "e2v_lr": {"model": "e2v", "layer": "emb"}, "e2v_zeroshot": {"model": "e2v", "layer": "zeroshot"}}
LR_GRID = (0.01, 0.1, 1.0)
EPOCHS, BATCH, LR, WEIGHT_DECAY, PATIENCE = 50, 32, 1e-3, 1e-4, 8

_MODELS: dict = {}


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(model: str):
    if model in _MODELS:
        return _MODELS[model]
    if model == "w2v2":
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model
        fe = Wav2Vec2FeatureExtractor.from_pretrained(HF_IDS[model])
        net = Wav2Vec2Model.from_pretrained(HF_IDS[model])
    elif model == "whisper":
        from transformers import WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(HF_IDS[model])
        net = WhisperModel.from_pretrained(HF_IDS[model]).encoder
    elif model == "e2v":
        try:
            from funasr import AutoModel
        except ImportError as e:
            raise ImportError("emotion2vec+ cần funasr: pip install -U funasr modelscope") from e
        fe, net = None, AutoModel(model=HF_IDS[model], hub="hf", disable_update=True)
    else:
        raise ValueError(model)
    if net is not None and hasattr(net, "eval"):
        net = net.eval().to(_device())
    _MODELS[model] = (fe, net)
    return _MODELS[model]


def extract_embedding(model: str, index: int, condition: str) -> np.ndarray:
    """w2v2/whisper -> (13, 768); e2v -> (768 + 9,)."""
    y = D.load_audio(index, condition)
    fe, net = _load(model)
    if model == "e2v":
        r = net.generate(y, granularity="utterance", extract_embedding=True, disable_pbar=True)[0]
        return np.concatenate([np.asarray(r["feats"]).reshape(-1), np.asarray(r["scores"]).reshape(-1)])
    dev = _device()
    with torch.no_grad():
        if model == "w2v2":
            inp = fe(y, sampling_rate=D.SR, return_tensors="pt").input_values.to(dev)
            hs = net(inp, output_hidden_states=True).hidden_states
            n = hs[0].shape[1]
        else:
            inp = fe(y, sampling_rate=D.SR, return_tensors="pt").input_features.to(dev)
            hs = net(inp, output_hidden_states=True).hidden_states
            n = min(hs[0].shape[1], max(1, math.ceil(len(y) / D.SR * 50)))   # 50 khung/giây
        H = torch.stack([h[0, :n] for h in hs]).mean(dim=1)                 # (13, 768)
    return H.float().cpu().numpy()


def features(config: str, condition: str, indices, n_jobs: int = 1) -> np.ndarray:
    cfg = CONFIGS[config]
    m = cfg["model"]
    # GPU/mô hình lớn: luôn chạy tuần tự trong một tiến trình (n_jobs bị bỏ qua)
    E = D.cached_features(f"pp3_{m}", condition, indices, partial(extract_embedding, m), dtype=np.float16)
    if m == "e2v":
        return E[:, :E2V_DIM] if cfg["layer"] == "emb" else E[:, E2V_DIM:]
    if cfg["layer"] == "wavg":
        return E
    return E[:, cfg["layer"]]


class LayerWeightedMLP(nn.Module):
    """Trọng số softmax trên các lớp -> tổng có trọng số -> MLP 768-256-4."""

    def __init__(self, n_layers=N_LAYERS, dim=768, hidden=256, dropout=0.3):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, len(D.LABELS)))

    def layer_weights(self):
        return torch.softmax(self.layer_logits, dim=0)

    def param_groups(self, lr):
        # 13 logit trọng số lớp: lr x50, không weight decay; nếu không, chúng gần như đứng yên ở 1/13
        return [{"params": [self.layer_logits], "lr": lr * 50, "weight_decay": 0.0},
                {"params": self.head.parameters()}]

    def forward(self, x):                              # x: (B, L, D)
        return self.head((self.layer_weights()[None, :, None] * x).sum(dim=1))


def train(config, Xtr, ytr, Xva, yva, seed):
    cfg = CONFIGS[config]
    if cfg["layer"] == "zeroshot":
        def predict(S):
            P = np.asarray(S, dtype=np.float64)[:, E2V_TO_OURS]
            return P / np.maximum(P.sum(axis=1, keepdims=True), 1e-9)
        return predict
    if cfg["layer"] == "wavg":
        Xf = Xtr.astype(np.float32)
        mu, sd = Xf.mean(axis=0), Xf.std(axis=0) + 1e-5          # (13, 768), thống kê của TRAIN
        net = LayerWeightedMLP(n_layers=Xtr.shape[1], dim=Xtr.shape[2])

        def prep(b):
            return torch.from_numpy((b.astype(np.float32) - mu) / sd)

        predict = X.train_torch(net, Xtr, ytr, Xva, yva, prep=prep, seed=seed, epochs=EPOCHS,
                                batch_size=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE)
        w = net.layer_weights().detach().cpu().numpy()
        print("    trọng số các lớp:", " ".join(f"{v:.2f}" for v in w), f"(lớn nhất: lớp {w.argmax()})")
        return predict

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make(C):
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000))
    return X.fit_select(make, LR_GRID, Xtr.astype(np.float32), ytr, Xva.astype(np.float32), yva)
