"""Chạy thí nghiệm và đánh giá. Phụ trách: TV2.

  1. Độ đo: UA (chính), WA, macro-F1, CI 95% bootstrap theo người nói, so sánh cặp.
  2. Huấn luyện dùng chung: fit_select (sklearn, chọn siêu tham số trên val), train_torch.
  3. run(): vòng lặp chung giao thức × seed × fold × điều kiện cho MỌI phương pháp.
     Một phương pháp chỉ cần 2 hàm:
       features(config, condition, indices, n_jobs) -> X (thứ tự theo indices)
       train(config, Xtr, ytr, Xva, yva, seed)     -> predict(X) trả về xác suất (n, 4)
     Mô hình luôn học trên âm thanh SẠCH, rồi được test trên từng điều kiện làm xấu.
  4. report(): gom results/runs.csv + results/preds/ thành results/report.md và hình.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from . import data as D

CHANCE_UA = 100 / len(D.LABELS)
PROB_COLS = [f"p_{name}" for name in D.LABELS]
RUN_KEY = ["method", "config", "protocol", "seed", "condition"]
RUN_COLS = ["time", *RUN_KEY, "n_test", "n_spk", "UA", "WA", "F1", "UA_lo", "UA_hi",
            *[f"R_{name}" for name in D.LABELS]]


# ---------------------------------------------------------------------------
# 1. Độ đo (đơn vị: %)
# ---------------------------------------------------------------------------
def ua_score(y_true, y_pred) -> float:
    """UA = trung bình recall của các lớp có mặt trong y_true (= balanced accuracy)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    k = len(D.LABELS)
    total = np.bincount(y_true, minlength=k)
    hit = np.bincount(y_true[y_true == y_pred], minlength=k)
    present = total > 0
    return float(np.mean(hit[present] / total[present]) * 100) if present.any() else float("nan")


def scores(y_true, y_pred) -> dict:
    return {
        "UA": balanced_accuracy_score(y_true, y_pred) * 100,
        "WA": accuracy_score(y_true, y_pred) * 100,
        "F1": f1_score(y_true, y_pred, average="macro", labels=range(len(D.LABELS)), zero_division=0) * 100,
    }


def _cluster_resampler(groups, n_boot, seed):
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(len(members), size=len(members))
        yield np.concatenate([members[j] for j in pick])


def bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=0) -> tuple[float, float]:
    """CI 95% của UA, lấy mẫu lại theo NGƯỜI NÓI (các đoạn cùng người không độc lập)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = [ua_score(y_true[ii], y_pred[ii]) for ii in _cluster_resampler(groups, n_boot, seed)]
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def paired_bootstrap(y_true, pred_a, pred_b, groups, n_boot=1000, seed=0) -> dict:
    """Hiệu UA(b) - UA(a) trên CÙNG các đoạn test: ước lượng, CI 95%, p hai phía."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    diffs = np.array([ua_score(y_true[ii], pred_b[ii]) - ua_score(y_true[ii], pred_a[ii])
                      for ii in _cluster_resampler(groups, n_boot, seed)])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": ua_score(y_true, pred_b) - ua_score(y_true, pred_a), "lo": lo, "hi": hi, "p": min(p, 1.0)}


def mcnemar(y_true, pred_a, pred_b) -> float:
    """p-value McNemar chính xác (đúng/sai từng đoạn). Bổ sung cho paired_bootstrap."""
    from scipy.stats import binomtest
    a_ok, b_ok = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    n01, n10 = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue


def summarize(pred: pd.DataFrame, meta: pd.DataFrame | None = None, n_boot=1000) -> dict:
    meta = D.load_meta() if meta is None else meta
    yt, yp = pred.y_true.to_numpy(), pred.y_pred.to_numpy()
    groups = meta.speaker_id.loc[pred["index"]].to_numpy()
    lo, hi = bootstrap_ci(yt, yp, groups, n_boot)
    cm = confusion_matrix(yt, yp, labels=range(len(D.LABELS)))
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1) * 100
    return {"n_test": len(pred), "n_spk": len(np.unique(groups)), **scores(yt, yp), "UA_lo": lo, "UA_hi": hi,
            **{f"R_{name}": r for name, r in zip(D.LABELS, recall)}}


# ---------------------------------------------------------------------------
# 2. Huấn luyện dùng chung
# ---------------------------------------------------------------------------
def full_proba(model, X) -> np.ndarray:
    """predict_proba luôn đủ 4 cột theo thứ tự LABELS (kể cả khi train thiếu lớp)."""
    P = np.zeros((len(X), len(D.LABELS)))
    P[:, model.classes_] = model.predict_proba(X)
    return P


def fit_select(make_model, grid, Xtr, ytr, Xva, yva, refit=True):
    """Thử từng giá trị trong grid, chọn theo UA trên val, rồi học lại trên train+val."""
    best_p, best_ua = None, -1.0
    for p in grid:
        ua = ua_score(yva, full_proba(make_model(p).fit(Xtr, ytr), Xva).argmax(1))
        if ua > best_ua:
            best_p, best_ua = p, ua
    final = make_model(best_p).fit(np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva])) if refit \
        else make_model(best_p).fit(Xtr, ytr)
    print(f"    chọn tham số {best_p} (UA val {best_ua:.1f})")
    return lambda X: full_proba(final, X)


def train_torch(model, Xtr, ytr, Xva, yva, *, prep, seed=0, epochs=30, batch_size=32, lr=1e-3,
                weight_decay=1e-4, patience=5, augment=None):
    """AdamW + lịch lr cosine + CrossEntropy có trọng số lớp; dừng sớm theo UA val; giữ trọng số tốt nhất.
    prep(numpy batch) -> torch tensor; augment(tensor) chỉ dùng lúc train."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    counts = np.bincount(ytr, minlength=len(D.LABELS))
    weight = torch.tensor(len(ytr) / (len(D.LABELS) * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    # mô hình có thể tự khai báo nhóm tham số riêng (vd. trọng số các lớp của PP3 cần lr lớn hơn)
    groups = model.param_groups(lr) if hasattr(model, "param_groups") else model.parameters()
    opt = torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)   # lr giảm dần => val bớt dao động

    def predict(X):
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 256):
                out.append(torch.softmax(model(prep(X[s:s + 256]).to(dev)), dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(D.LABELS)))

    best_ua, best_state, best_ep, bad, ep = -1.0, None, 0, 0, 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        for s in range(0, len(perm), batch_size):
            b = perm[s:s + batch_size]
            if len(b) < 2:      # BatchNorm cần >= 2 mẫu
                continue
            xb = prep(Xtr[b]).to(dev)
            if augment is not None:
                xb = augment(xb)
            opt.zero_grad()
            loss_fn(model(xb), torch.as_tensor(ytr[b], device=dev)).backward()
            opt.step()
        sched.step()
        ua = ua_score(yva, predict(Xva).argmax(1))
        if ua > best_ua:
            best_ua, best_state, best_ep, bad = ua, copy.deepcopy(model.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    print(f"    epoch tốt nhất {best_ep + 1}/{ep + 1}, UA val {best_ua:.1f}")
    return predict


# ---------------------------------------------------------------------------
# 3. Vòng lặp thí nghiệm chung
# ---------------------------------------------------------------------------
def run(module, method: str, config: str, protocols=("PB",), seeds=D.SEEDS, folds=range(D.N_FOLDS),
        conditions=("clean",), limit=None, n_jobs=1, out_dir=None) -> pd.DataFrame:
    out = Path(out_dir or D.PATHS.results)
    meta = D.load_meta()
    y = meta.y
    rows = []
    for protocol in protocols:
        for seed in seeds:
            parts = {c: [] for c in conditions}
            for k in folds:
                t0 = time.time()
                tr, va, te = D.get_fold(protocol, seed, k, limit)
                Xtv = module.features(config, "clean", np.concatenate([tr, va]), n_jobs=n_jobs)
                predict = module.train(config, Xtv[:len(tr)], y.loc[tr].to_numpy(),
                                       Xtv[len(tr):], y.loc[va].to_numpy(), seed)
                for c in conditions:
                    P = predict(module.features(config, c, te, n_jobs=n_jobs))
                    df = pd.DataFrame(np.round(P, 4), columns=PROB_COLS)
                    df.insert(0, "index", te)
                    df.insert(1, "fold", k)
                    df.insert(2, "y_true", y.loc[te].to_numpy())
                    df.insert(3, "y_pred", P.argmax(1))
                    parts[c].append(df)
                first = parts[conditions[0]][-1]
                print(f"  {method}/{config} {protocol} seed {seed} fold {k}: train {len(tr)} val {len(va)} "
                      f"test {len(te)} | UA {conditions[0]} {ua_score(first.y_true, first.y_pred):.1f} "
                      f"| {time.time() - t0:.0f}s")
            for c in conditions:
                pred = pd.concat(parts[c], ignore_index=True)
                save_preds(out, method, config, protocol, seed, c, pred)
                res = {"time": time.strftime("%Y-%m-%d %H:%M"), "method": method, "config": config,
                       "protocol": protocol, "seed": seed, "condition": c, **summarize(pred, meta)}
                append_run(out, res)
                rows.append(res)
                print(f"=> {method}/{config} {protocol} s{seed} {c:7s} UA {res['UA']:.1f} "
                      f"[{res['UA_lo']:.1f}, {res['UA_hi']:.1f}]  WA {res['WA']:.1f}  F1 {res['F1']:.1f}")
    return pd.DataFrame(rows)


def preds_path(out: Path, method: str, config: str, protocol: str) -> Path:
    return Path(out) / "preds" / f"{method}_{config}_{protocol}.csv"


def save_preds(out, method, config, protocol, seed, condition, pred: pd.DataFrame) -> None:
    """Một file cho mỗi (phương pháp, cấu hình, giao thức); chạy lại thì thay đúng (seed, điều kiện)."""
    path = preds_path(out, method, config, protocol)
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = pred.assign(seed=seed, condition=condition)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old.seed == seed) & (old.condition == condition))]
        pred = pd.concat([old, pred], ignore_index=True)
    cols = ["seed", "condition", "index", "fold", "y_true", "y_pred", *PROB_COLS]
    pred[cols].to_csv(path, index=False)


def append_run(out, res: dict) -> None:
    path = Path(out) / "runs.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([res])[RUN_COLS]
    row.round(2).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_runs(out=None) -> pd.DataFrame:
    path = Path(out or D.PATHS.results) / "runs.csv"
    if not path.exists():
        return pd.DataFrame(columns=RUN_COLS)
    return pd.read_csv(path).drop_duplicates(RUN_KEY, keep="last")


def load_preds(out, method, config, protocol, condition="clean") -> pd.DataFrame | None:
    """condition=None: mọi điều kiện."""
    path = preds_path(out, method, config, protocol)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df if condition is None else df[df.condition == condition]


# ---------------------------------------------------------------------------
# 4. Báo cáo tự sinh: results/report.md + robustness.png + confusion.png
# ---------------------------------------------------------------------------
# So cặp trên cùng đoạn test, ở MỌI điều kiện cả hai cùng có (ngoài ra: cấu hình tốt nhất mỗi phương pháp, sạch)
PAIRS = [("pp1", "mfcc", "mfcc+pitch"), ("pp1", "egemaps", "egemaps+pitch"),          # E4 pitch
         ("pp2", "logmel", "logmel_specaug"), ("pp2", "logmel", "logmel_wide"),       # ablation PP2
         ("pp3", "w2v2_wavg", "whisper_wavg")]                                        # 2 mô hình học sẵn
ABLATIONS = {f"{m}/{b}" for m, _, b in PAIRS[:4]}       # chỉ để so với bản gốc, không làm đại diện phương pháp
FAMILIES = {"Nhiễu trắng (SNR dB)": ["clean", "snr20", "snr10", "snr5", "snr0"],
            "Nhiễu môi trường DEMAND (SNR dB)": ["clean", "env20", "env10", "env5", "env0"],
            "MP3 (kbps)": ["clean", "mp3_64", "mp3_32", "mp3_16"],
            "Tần số lấy mẫu": ["clean", "sr8k", "sr4k"]}


def _md(df: pd.DataFrame, index=True) -> str:
    df = df.reset_index() if index else df
    cells = [[("" if pd.isna(v) else f"{v:.1f}" if isinstance(v, float) else str(v)) for v in r]
             for r in df.itertuples(index=False)]
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    return "\n".join([head, "|" + "---|" * len(df.columns), *["| " + " | ".join(r) + " |" for r in cells]])


def _pm(mean, std, n):
    return f"{mean:.1f} ± {0 if pd.isna(std) else std:.1f} ({n})"


def _relabel_section() -> list[str]:
    """E0: so nhãn gốc với nhãn nhóm gán lại (mù) trong dataset/relabel_100.csv, nếu đã điền."""
    from sklearn.metrics import cohen_kappa_score
    if not D.PATHS.relabel.exists():
        return []
    sheet = pd.read_csv(D.PATHS.relabel, encoding="utf-8-sig")
    sheet = sheet[sheet.emotion_moi.isin(D.LABELS)]
    if sheet.empty:
        return []
    orig = D.load_meta().emotion.loc[sheet["index"]].to_numpy()
    new = sheet.emotion_moi.to_numpy()
    tab = pd.crosstab(pd.Series(orig, name="hàng: gốc, cột: gán lại"), pd.Series(new, name=None)).reindex(
        index=D.LABELS, columns=D.LABELS, fill_value=0)
    return ["## 6. Kiểm tra nhãn (E0, gán lại mù)", "",
            f"{len(sheet)} đoạn | trùng nhãn gốc {np.mean(orig == new) * 100:.1f}% | "
            f"Cohen κ = {cohen_kappa_score(orig, new):.2f}", "", _md(tab.astype(int)), ""]


def report(out_dir=None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir or D.PATHS.results)
    runs = load_runs(out)
    if runs.empty:
        raise SystemExit(f"Chưa có kết quả trong {out / 'runs.csv'}")
    runs["name"] = runs.method + "/" + runs.config
    g = runs.groupby(["name", "protocol", "condition"])
    agg = g.agg(UA=("UA", "mean"), UA_sd=("UA", "std"), n=("UA", "size"), WA=("WA", "mean"), F1=("F1", "mean"),
                lo=("UA_lo", "mean"), hi=("UA_hi", "mean")).reset_index()
    md = ["# Báo cáo kết quả (tự sinh từ runs.csv, đừng sửa tay)", "",
          f"Đơn vị %. Mốc đoán bừa: UA {CHANCE_UA:.0f}. `UA ± std (số seed)`; CI 95% bootstrap theo người nói "
          "(trung bình qua seed). Giao thức: PA ngẫu nhiên (bản trùng chung fold), PB theo người nói (chính), "
          "PC = PB bỏ người nói 0, PN ngẫu nhiên không xử lý bản trùng.", ""]

    clean = agg[agg.condition == "clean"].copy()
    clean["UA ± std (n)"] = [_pm(a, b, c) for a, b, c in zip(clean.UA, clean.UA_sd, clean.n)]
    clean["CI 95%"] = [f"[{a:.1f}, {b:.1f}]" for a, b in zip(clean.lo, clean.hi)]
    is_layer = clean.name.str.contains(r"_L\d+$")          # cấu hình 1 lớp của PP3: gom thành bảng riêng
    md += ["## 1. Âm thanh sạch (E1, E2, E4)", "",
           _md(clean[~is_layer].sort_values(["protocol", "UA"], ascending=[True, False])
               [["name", "protocol", "UA ± std (n)", "CI 95%", "WA", "F1"]], index=False), ""]
    layers = clean[is_layer & (clean.protocol == "PB")].copy()
    if not layers.empty:
        layers[["model", "layer"]] = layers.name.str.extract(r"^(.*)_L(\d+)$")
        lp = layers.pivot(index="model", columns="layer", values="UA")
        lp = lp[sorted(lp.columns, key=int)].rename(columns=lambda k: f"L{k}")
        n = int(layers.n.min())
        md += [f"### UA theo lớp (E2, P-B, LogReg trên từng lớp, trung bình {n} seed)", "", _md(lp), ""]
        if n > 1:
            sd = layers.pivot(index="model", columns="layer", values="UA_sd")
            md += ["Độ lệch chuẩn giữa các seed:", "",
                   _md(sd[sorted(sd.columns, key=int)].rename(columns=lambda k: f"L{k}")), ""]
    clean = clean[~is_layer]

    piv = clean.pivot(index="name", columns="protocol", values="UA")
    piv = piv[piv.notna().sum(axis=1) > 1]                  # chỉ cấu hình chạy >= 2 giao thức
    if {"PA", "PB"} <= set(piv.columns):
        piv["PA − PB"] = piv.PA - piv.PB
    if {"PC", "PB"} <= set(piv.columns):
        piv["PC − PB"] = piv.PC - piv.PB
    if {"PN", "PA"} <= set(piv.columns):
        piv["PN − PA"] = piv.PN - piv.PA
    md += ["## 2. Ảnh hưởng của cách chia (E3)", "",
           "PA − PB > 0: điểm bị thổi phồng khi người nói xuất hiện ở cả train và test. "
           "PN − PA > 0: thổi phồng thêm do bản trùng hệt nhau nằm ở cả train và test.", "", _md(piv), ""]

    pb = agg[agg.protocol == "PB"]
    rob = pb.pivot(index="name", columns="condition", values="UA")
    rob = rob[[c for c in D.CONDITIONS if c in rob.columns]]
    rob = rob[rob.notna().sum(axis=1) > 1]                  # chỉ cấu hình có chạy điều kiện làm xấu
    if rob.shape[1] > 1 and "clean" in rob.columns:
        kept = rob.drop(columns="clean").sub(CHANCE_UA).div(rob["clean"] - CHANCE_UA, axis=0) * 100
        md += ["## 3. Độ bền trên P-B (E5–E7)", "", "UA tuyệt đối:", "", _md(rob), "",
               "Phần trên mức ngẫu nhiên còn giữ được = (UA − 25) / (UA_sạch − 25), %:", "", _md(kept), ""]
        fig, axes = plt.subplots(1, len(FAMILIES), figsize=(4.3 * len(FAMILIES), 3.8))
        for ax, (title, conds) in zip(axes, FAMILIES.items()):
            for name, r in rob.iterrows():
                cs = [c for c in conds if c in r.index and not pd.isna(r[c])]
                if len(cs) > 1:
                    ax.plot(cs, r[cs].to_numpy(), marker="o", label=name)
            ax.axhline(CHANCE_UA, color="gray", ls="--", lw=1)
            ax.set_title(title)
            ax.set_ylabel("UA (%)")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "robustness.png", dpi=150)
        plt.close(fig)
        md += ["![độ bền](robustness.png)", ""]

    # So sánh cặp trên P-B, gộp các seed: PAIRS ở mọi điều kiện + cấu hình tốt nhất mỗi phương pháp (sạch)
    meta = D.load_meta()
    pbc = clean[clean.protocol == "PB"]                     # (đã bỏ cấu hình 1 lớp)
    best = {}
    for name, ua in zip(pbc.name, pbc.UA):
        m = name.split("/")[0]
        if name in ABLATIONS:
            continue
        if m not in best or ua > best[m][1]:
            best[m] = (name, ua)
    pairs = {(f"{m}/{a}", f"{m}/{b}"): None for m, a, b in PAIRS}          # None = mọi điều kiện
    names = [v[0] for v in best.values()]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            pairs.setdefault((a, b), ("clean",))
    lines = []
    for (a, b), conds in pairs.items():
        pa, pb_ = (load_preds(out, *n.split("/", 1), "PB", condition=None) for n in (a, b))
        if pa is None or pb_ is None:
            continue
        mrg = pa.merge(pb_, on=["seed", "index", "condition"], suffixes=("_a", "_b"))
        for c in [c for c in D.CONDITIONS if c in set(mrg.condition) and (conds is None or c in conds)]:
            d = mrg[mrg.condition == c]
            r = paired_bootstrap(d.y_true_a, d.y_pred_a, d.y_pred_b, meta.speaker_id.loc[d["index"]])
            lines.append({"A": a, "B": b, "điều kiện": c, "UA(B) − UA(A)": r["diff"], "CI lo": r["lo"],
                          "CI hi": r["hi"], "p bootstrap": f"{r['p']:.3f}",
                          "p McNemar": f"{mcnemar(d.y_true_a, d.y_pred_a, d.y_pred_b):.4f}"})
    if lines:
        md += ["## 4. So sánh cặp trên cùng đoạn test (P-B, gộp seed)", "",
               "Kết luận theo CI bootstrap theo người nói: CI không chứa 0 => khác biệt có ý nghĩa. "
               "McNemar coi từng đoạn là độc lập (bỏ qua việc cùng người nói) nên p thường nhỏ hơn, "
               "chỉ để tham khảo. Đại diện mỗi phương pháp = cấu hình UA cao nhất, không tính các biến thể ablation.",
               "", _md(pd.DataFrame(lines), index=False), ""]

    if best:
        top = max(best.values(), key=lambda v: v[1])[0]
        p = load_preds(out, *top.split("/", 1), "PB")
        cm = confusion_matrix(p.y_true, p.y_pred, labels=range(len(D.LABELS)), normalize="true") * 100
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(D.LABELS)):
            for j in range(len(D.LABELS)):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center",
                        color="white" if cm[i, j] > 60 else "black")
        ax.set_xticks(range(4), D.LABELS)
        ax.set_yticks(range(4), D.LABELS)
        ax.set_xlabel("Dự đoán")
        ax.set_ylabel("Nhãn thật")
        ax.set_title(f"{top} (P-B, % theo hàng)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "confusion.png", dpi=150)
        plt.close(fig)
        sub = p.join(meta[["speaker_id", "accent", "gender"]], on="index")
        grp = []
        for col in ("accent", "gender"):
            for val, d in sub.groupby(col):
                grp.append({"nhóm": f"{col}={val}", "số đoạn/seed": len(d) // d.seed.nunique(),
                            "số người": d.speaker_id.nunique(),
                            "UA": ua_score(d.y_true, d.y_pred)})
        md += [f"## 5. Phân tích lỗi: {top} (P-B, sạch, gộp seed)", "", "![ma trận nhầm lẫn](confusion.png)", "",
               "Nhóm ít người nói thì UA dao động mạnh, đọc thận trọng.", "", _md(pd.DataFrame(grp), index=False), ""]

    md += _relabel_section()
    path = out / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print(f"Đã ghi {path}")
    return path
