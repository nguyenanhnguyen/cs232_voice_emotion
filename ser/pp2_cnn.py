"""PP2: ảnh log-mel spectrogram + CNN nhỏ. Phụ trách: TV2.

Đầu vào: log-mel 64 dải × 400 khung (25 ms / 10 ms => 4 s). Đoạn dài hơn: lấy 4 s ở giữa.
Đoạn ngắn hơn: lặp lại (wrap) cho đủ 4 s, để pooling trung bình không bị pha loãng bởi phần đệm.
CNN 3 khối Conv-BN-ReLU-MaxPool (16-32-64 kênh) -> pooling trung bình toàn cục -> Linear(64, 4),
khoảng 24 nghìn tham số: cố ý nhỏ vì mỗi fold PB chỉ có khoảng 4 nghìn đoạn để học, hơn một nửa từ người nói 0
(logmel_wide: 32-64-128 để đối chứng).
"""
from __future__ import annotations

import numpy as np

from . import data as D
from . import experiment as X

N_MELS, N_FRAMES, N_FFT, HOP = 64, 400, 400, 160
# width = số kênh khối đầu (khối sau gấp đôi). logmel_wide (~94 nghìn tham số) là ablation dung lượng mô hình
CONFIGS = {"logmel": {"specaug": False, "width": 16}, "logmel_specaug": {"specaug": True, "width": 16},
           "logmel_wide": {"specaug": False, "width": 32}}
CACHE_BLOCKS = ("pp2_logmel",)                                 # thư mục con trong results/cache/
# Cố định trước, không chọn theo test: val dao động mạnh giữa các epoch => patience lớn + lr cosine (train_torch)
EPOCHS, BATCH, LR, WEIGHT_DECAY, PATIENCE = 40, 32, 1e-3, 1e-4, 10


def logmel(index: int, condition: str) -> np.ndarray:
    import librosa
    y = D.load_audio(index, condition)
    S = librosa.feature.melspectrogram(y=y, sr=D.SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    L = np.log(S + 1e-6)
    T = L.shape[1]
    if T >= N_FRAMES:
        s = (T - N_FRAMES) // 2
        L = L[:, s:s + N_FRAMES]
    else:
        L = np.pad(L, ((0, 0), (0, N_FRAMES - T)), mode="wrap")
    return L.astype(np.float16)


def features(config: str, condition: str, indices, n_jobs: int = 1) -> np.ndarray:
    return D.cached_features("pp2_logmel", condition, indices, logmel, n_jobs=n_jobs, dtype=np.float16)


def build_model(width: int = 16):
    from torch import nn

    def block(cin, cout):
        return [nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(2)]

    w = width
    return nn.Sequential(*block(1, w), *block(w, 2 * w), *block(2 * w, 4 * w),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(4 * w, len(D.LABELS)))


def spec_augment(x, max_f=8, max_t=40):
    """SpecAugment đơn giản: mỗi ảnh che 1 dải tần và 1 đoạn thời gian (gán 0 = giá trị trung bình sau chuẩn hóa)."""
    import torch
    B, _, F, T = x.shape
    x = x.clone()
    fw = torch.randint(0, max_f + 1, (B,))
    tw = torch.randint(0, max_t + 1, (B,))
    for i in range(B):
        f0 = int(torch.randint(0, F - int(fw[i]) + 1, (1,)))
        t0 = int(torch.randint(0, T - int(tw[i]) + 1, (1,)))
        x[i, :, f0:f0 + int(fw[i]), :] = 0
        x[i, :, :, t0:t0 + int(tw[i])] = 0
    return x


def train(config, Xtr, ytr, Xva, yva, seed):
    import torch
    torch.manual_seed(seed)
    # chuẩn hóa từng dải mel bằng thống kê của TRAIN (cộng dồn theo lô cho đỡ tốn RAM)
    s1, s2 = np.zeros(N_MELS), np.zeros(N_MELS)
    for c in range(0, len(Xtr), 512):
        b = Xtr[c:c + 512].astype(np.float64)
        s1 += b.sum(axis=(0, 2))
        s2 += (b ** 2).sum(axis=(0, 2))
    n = len(Xtr) * Xtr.shape[2]
    mu = (s1 / n)[:, None].astype(np.float32)
    sd = (np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0)) + 1e-5)[:, None].astype(np.float32)

    def prep(batch):
        return torch.from_numpy(((batch.astype(np.float32) - mu) / sd)[:, None])

    return X.train_torch(build_model(CONFIGS[config]["width"]), Xtr, ytr, Xva, yva, prep=prep, seed=seed,
                         epochs=EPOCHS, batch_size=BATCH, lr=LR, weight_decay=WEIGHT_DECAY, patience=PATIENCE,
                         augment=spec_augment if CONFIGS[config]["specaug"] else None)
