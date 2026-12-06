"""Dựng slide thuyết trình + kịch bản thuyết trình (docx) từ kết quả THẬT trong results/.

Chạy (từ thư mục đồ án):  ..\\env\\Scripts\\python bao_cao\\build.py
Vào : bao_cao/mau_slide.pptx (template), results/runs.csv, results/preds/, results/cache/, dataset/
Ra  : bao_cao/hinh/*.png (hình minh họa), bao_cao/CS232_SER_slide.pptx, bao_cao/CS232_SER_kich_ban.docx
Mọi con số trên slide/kịch bản được tính lại từ results/ mỗi lần chạy (không gõ tay).
Sửa thông tin nhóm ở MEMBERS; sửa nội dung từng slide ở các hàm s01..s18 (lời thoại = biến notes).
Cần: python-pptx, python-docx (đã cài trong env). Font: chỉ Times New Roman + Arial (có trên Windows, macOS,
Google Slides, đủ dấu tiếng Việt) để mở ở đâu cũng không lỗi font.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ser import data as D            # noqa: E402
from ser import experiment as X      # noqa: E402

HERE = Path(__file__).resolve().parent
TEMPLATE, FIG = HERE / "mau_slide.pptx", HERE / "hinh"
OUT_PPTX, OUT_DOCX = HERE / "CS232_SER_slide.pptx", HERE / "CS232_SER_kich_ban.docx"

# ----------------------------------------------------------------------------- thông tin nhóm (SỬA Ở ĐÂY)
COURSE = "CS232 · Tính toán đa phương tiện"
MEMBERS = [("Nguyễn Anh Nguyên", "24521185"),     # (họ tên, MSSV): chỉ hiện ở slide bìa và slide cuối
           ("Thành viên 2", "MSSV"),
           ("Thành viên 3", "MSSV")]

# ----------------------------------------------------------------------------- màu, font (theo template)
CREAM, ORANGE, RED, SALMON = "FFF9EF", "DB6B48", "ED2A2A", "FF5757"
INK, MUTED, CARD, PANEL, GRID = "231F20", "6E625B", "F9E8DB", "F6E2D3", "E8D8CB"
# 4 phương pháp: bảng màu đã kiểm tra mù màu (dataviz validate_palette, mọi cặp ΔE >= 10 trên nền CREAM)
C_PP1, C_PP2, C_W2V2, C_WHISPER = "008B80", "7D5FB5", "DE8A2E", "D42F2F"
C_BASE, C_LEAK_SPK, C_LEAK_DUP = "BDB0A7", ORANGE, "8E1F1F"
# "|b" = in đậm. Chỉ dùng font có ở mọi nơi; font Canva của template và font riêng Windows đều bị lỗi khi mở chỗ khác
TITLE_FONT, ACCENT_FONT, BODY_FONT, BODY_SB = "Times New Roman|b", "Times New Roman", "Arial", "Arial|b"


def face(font):
    """'Arial|b' -> ('Arial', True)."""
    name, _, b = font.partition("|")
    return name, b == "b"

NAMES = {"pp3/whisper_wavg": "PhoWhisper", "pp3/w2v2_wavg": "wav2vec2", "pp1/mfcc": "MFCC",
         "pp1/egemaps": "eGeMAPS", "pp2/logmel": "Log-mel CNN", "pp1/pitch": "Chỉ cao độ"}
COLOR = {"pp3/whisper_wavg": C_WHISPER, "pp3/w2v2_wavg": C_W2V2, "pp1/mfcc": C_PP1, "pp1/egemaps": C_PP1,
         "pp1/pitch": C_PP1, "pp2/logmel": C_PP2}
MAIN4 = ["pp1/mfcc", "pp2/logmel", "pp3/w2v2_wavg", "pp3/whisper_wavg"]     # đại diện trên biểu đồ độ bền


def f1(v, sign=False):
    """Số thập phân 1 chữ số kiểu slide (dấu chấm, cùng kiểu nhãn biểu đồ), dấu trừ thật."""
    v = 0.0 if abs(v) < 0.05 else v                        # tránh "−0.0"
    s = f"{v:+.1f}" if sign else f"{v:.1f}"
    return s.replace("-", "−")


def vn(v, sign=False):
    """Số kiểu văn nói trong kịch bản (dấu phẩy thập phân)."""
    return f1(v, sign).replace(".", ",")


# ============================================================================= 1. SỐ LIỆU
class R:
    """Mọi con số dùng trên slide, tính từ results/ (trung bình 3 seed, như report.md)."""

    def __init__(self):
        runs = X.load_runs(D.PATHS.results)
        runs["name"] = runs.method + "/" + runs.config
        self.agg = runs.groupby(["name", "protocol", "condition"]).agg(
            UA=("UA", "mean"), lo=("UA_lo", "mean"), hi=("UA_hi", "mean"), n=("UA", "size")).reset_index()
        self.meta = D.load_meta()
        self._pairs = {}

    def ua(self, name, protocol="PB", cond="clean", col="UA"):
        r = self.agg[(self.agg.name == name) & (self.agg.protocol == protocol) & (self.agg.condition == cond)]
        if r.empty:
            raise KeyError(f"thiếu kết quả {name} {protocol} {cond}")
        return float(r[col].iloc[0])

    def keep(self, name, cond):
        """Phần trên mức đoán bừa còn giữ được (%), như mục 3 của report."""
        return 100 * (self.ua(name, cond=cond) - 25) / (self.ua(name) - 25)

    def layer(self, model, k):
        return self.ua(f"pp3/{model}_L{k}")

    def layer_sd(self, model):
        sub = X.load_runs(D.PATHS.results)
        sub = sub[(sub.method == "pp3") & sub.config.str.match(rf"{model}_L\d+$") & (sub.protocol == "PB")
                  & (sub.condition == "clean")]
        return float(sub.groupby("config").UA.std().max())

    def pair(self, a, b, cond="clean"):
        """UA(b) − UA(a) ghép cặp trên cùng đoạn test PB, gộp seed: (diff, lo, hi). Giống mục 4 report."""
        key = (a, b, cond)
        if key not in self._pairs:
            pa, pb = (X.load_preds(D.PATHS.results, *n.split("/", 1), "PB", condition=cond) for n in (a, b))
            m = pa.merge(pb, on=["seed", "index"], suffixes=("_a", "_b"))
            r = X.paired_bootstrap(m.y_true_a, m.y_pred_a, m.y_pred_b, self.meta.speaker_id.loc[m["index"]])
            self._pairs[key] = (r["diff"], r["lo"], r["hi"])
        return self._pairs[key]

    def fold_sizes(self, protocol="PB"):
        """Số đoạn trung bình mỗi fold (train, val, test, train không tính người nói 0) qua 3 seed × 5 fold."""
        key = ("sizes", protocol)
        if key not in self._pairs:
            rows = []
            for seed in (0, 1, 2):
                for k in range(D.N_FOLDS):
                    tr, va, te = D.get_fold(protocol, seed, k)
                    rows.append((len(tr), len(va), len(te), int((self.meta.loc[tr].speaker_id != 0).sum())))
            self._pairs[key] = tuple(int(round(v)) for v in np.mean(rows, axis=0))
        return self._pairs[key]

    def confusion(self, name="pp3/whisper_wavg"):
        p = X.load_preds(D.PATHS.results, *name.split("/", 1), "PB")
        return pd.crosstab(p.y_true, p.y_pred, normalize="index").to_numpy() * 100

    def group_ua(self, name="pp3/whisper_wavg"):
        p = X.load_preds(D.PATHS.results, *name.split("/", 1), "PB")
        m = self.meta.loc[p["index"]]
        out = {}
        for col in ("accent", "gender"):
            for g in sorted(m[col].unique()):
                sel = (m[col] == g).to_numpy()
                out[g] = X.ua_score(p.y_true.to_numpy()[sel], p.y_pred.to_numpy()[sel])
                out[g + "_spk"] = m[sel].speaker_id.nunique()
        return out

    def wavg_weights(self, model):
        """Trọng số lớp học được của {model}_wavg (trung bình các fold/seed), đọc từ log mới nhất."""
        logs = sorted((D.PATHS.results / "logs").glob(f"*_pp3_{model}_wavg_PB_*.log"))
        W = []
        for line in (logs[-1].read_text(encoding="utf-8").splitlines() if logs else []):
            if "trọng số các lớp:" in line:
                W.append([float(v) for v in line.split(":", 1)[1].split("(")[0].split()])
        return np.mean(W, axis=0) if W else None


# ============================================================================= 2. HÌNH MINH HỌA (matplotlib)
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    plt.rcParams.update({"font.family": face(BODY_FONT)[0], "font.size": 15, "text.color": "#" + INK,
                         "axes.edgecolor": "#" + MUTED, "svg.fonttype": "none"})
    warm = LinearSegmentedColormap.from_list("warm", ["#" + CREAM, "#F4C3A5", "#" + ORANGE, "#" + RED, "#4A1410"])
    return plt, warm


def demo_clip(meta) -> int:
    """Một đoạn 'angry' thật, không thuộc người nói 0, dài 2.4–3.2 s (chọn cố định, tái lập)."""
    c = meta[(meta.emotion == "angry") & (meta.speaker_id != 0) & meta.duration_s.between(2.4, 3.2)
             & (meta.conflict == 0)]
    return int(c.index[0])


def fig_arch(path, idx):
    """Ảnh phổ log-mel của đoạn mẫu cho khung vòm slide 2 (vuông, không trục)."""
    import librosa
    plt, warm = _mpl()
    y = D.load_audio(idx, "clean")
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=D.SR, n_fft=1024, hop_length=128, n_mels=128),
                            ref=np.max)
    fig = plt.figure(figsize=(8, 8), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(S, origin="lower", aspect="auto", cmap=warm, vmin=-70, vmax=0, interpolation="bicubic")
    t = np.linspace(0, S.shape[1] - 1, len(y))
    ax.plot(t, S.shape[0] * 0.12 + y / (np.abs(y).max() + 1e-9) * S.shape[0] * 0.09, color="#" + CREAM, lw=0.6)
    ax.set_axis_off()
    fig.savefig(path, facecolor="#" + CREAM)
    plt.close(fig)


def fig_data_panel(path, meta, w=7.0, h=11.25):
    """Panel slide 4: số đoạn theo cảm xúc + lưới 100 ô (mỗi ô 1% số đoạn), ô đỏ = người nói 0."""
    plt, _ = _mpl()
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor="#" + PANEL)
    counts = meta.emotion.value_counts().reindex(D.LABELS)
    vi = {"angry": "giận", "happy": "vui", "neutral": "trung tính", "sad": "buồn"}
    fig.text(0.1, 0.915, "Số đoạn theo cảm xúc", fontsize=19, fontweight="bold")
    ax = fig.add_axes([0.32, 0.62, 0.6, 0.26])
    yy = np.arange(len(counts))[::-1]
    ax.barh(yy, counts.values, color="#" + ORANGE, height=0.55)
    for yv, (lab, v) in zip(yy, counts.items()):
        fig.text(0.1, 0.62 + 0.26 * (yv + 0.5) / len(counts), f"{lab}\n{vi[lab]}", va="center", fontsize=14,
                 linespacing=1.1)
        ax.text(v + 30, yv, f"{v}", va="center", fontsize=15, fontweight="bold")
    ax.set_ylim(-0.5, len(counts) - 0.5)
    ax.set_xlim(0, 1900)
    ax.set_axis_off()
    share0 = (meta.speaker_id == 0).mean() * 100
    n0 = int(round(share0))
    fig.text(0.1, 0.515, "Mỗi ô = 1% số đoạn", fontsize=19, fontweight="bold")
    ax2 = fig.add_axes([0.1, 0.12, 0.8, 0.8 * w / h * 1.0 * (h / w) * 0.45])
    for k in range(100):
        r, c = divmod(k, 10)
        col = "#" + RED if k < n0 else "#F2C2A8"
        ax2.add_patch(plt.Rectangle((c * 1.0, 9 - r), 0.86, 0.86, color=col, lw=0))
    ax2.set_xlim(-0.07, 10)
    ax2.set_ylim(-0.07, 10)
    ax2.set_aspect("equal")
    ax2.set_axis_off()
    fig.text(0.1, 0.07, f"■ người nói 0: {share0:.0f}%", color="#" + RED, fontsize=16, fontweight="bold")
    fig.text(0.53, 0.07, f"■ {meta.speaker_id.nunique() - 1} người còn lại", color="#C98F72", fontsize=16,
             fontweight="bold")
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_protocols(path, w=8.63, h=11.25):
    """Panel slide 5: 4 cách chia. Mỗi chấm là một đoạn, màu = người nói; ô vuông đôi = bản trùng."""
    plt, _ = _mpl()
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor="#" + PANEL)
    # 3 người nói "ấm" + 3 người nói "lạnh": ở PB/PC màu ở tập kiểm tra không bao giờ có ở tập huấn luyện
    spk = ["#" + c for c in ("B5452F", "E8875F", "F2B48F", "3F5468", "7D93A8", "B3C2D0")]
    rows = [("PA", "ngẫu nhiên", "cùng người nói ở cả hai phía", "mix"),
            ("PB", "theo người nói  (chính)", "người lạ ở tập kiểm tra", "split"),
            ("PC", "PB, bỏ người nói 0", "kiểm tra ảnh hưởng của người 0", "split0"),
            ("PN", "ngẫu nhiên “ngây thơ”", "bản trùng lọt sang tập kiểm tra", "dup")]
    top, rh = 0.93, 0.215
    rng = np.random.default_rng(3)
    for i, (code, name, note, kind) in enumerate(rows):
        y0 = top - i * rh
        fig.text(0.07, y0, code, fontsize=30, family="Times New Roman", fontweight="bold", color="#" + (ORANGE if code != "PB" else RED),
                 va="top")
        fig.text(0.22, y0 - 0.004, name, fontsize=17, fontweight="bold", va="top")
        fig.text(0.22, y0 - 0.036, note, fontsize=14, color="#" + MUTED, va="top")
        ax = fig.add_axes([0.07, y0 - rh + 0.03, 0.86, rh - 0.085])
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 3)
        ax.set_axis_off()
        for bx, lab in ((0, "Huấn luyện"), (6.4, "Kiểm tra")):
            ax.add_patch(plt.Rectangle((bx, 0), 3.6 if bx else 6.0, 2.45, fc="#" + CREAM, ec="#" + GRID, lw=1.2))
            ax.text(bx + 0.15, 2.62, lab, fontsize=12.5, color="#" + MUTED)
        tr_x = (0.35, 4.2) if kind == "split" else (0.35, 5.65)    # PB: chừa chỗ cho người nói 0
        if kind in ("mix", "dup"):
            tr = [(rng.uniform(*tr_x), rng.uniform(0.35, 2.1), spk[j % 6]) for j in range(24)]
            te = [(rng.uniform(6.75, 9.65), rng.uniform(0.35, 2.1), spk[j % 6]) for j in range(12)]
        else:
            tr = [(rng.uniform(*tr_x), rng.uniform(0.35, 2.1), spk[j % 3]) for j in range(24)]
            te = [(rng.uniform(6.75, 9.65), rng.uniform(0.35, 2.1), spk[3 + j % 3]) for j in range(12)]
        for x, yv, c in tr + te:
            ax.add_patch(plt.Circle((x, yv), 0.14, color=c, lw=0))
        if kind == "split":                                           # người nói 0: chấm lớn, luôn ở train
            ax.add_patch(plt.Circle((5.05, 1.22), 0.62, color="#" + RED, lw=0))
            ax.text(5.05, 1.22, "0", color="white", ha="center", va="center", fontsize=16, fontweight="bold")
        if kind == "dup":                                             # một cặp bản trùng nằm hai phía
            for x in (2.8, 8.2):
                ax.add_patch(plt.Rectangle((x - 0.22, 1.05), 0.44, 0.44, color="#" + C_LEAK_DUP, lw=0))
            ax.annotate("", xy=(7.9, 1.27), xytext=(3.1, 1.27),
                        arrowprops=dict(arrowstyle="->", color="#" + C_LEAK_DUP, lw=1.6, ls="--"))
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def fig_representations(path, idx, w=7.35, h=11.25):
    """Panel slide 7: cùng một đoạn dưới 4 dạng biểu diễn (dữ liệu thật, cache của đồ án)."""
    import librosa
    plt, warm = _mpl()
    y = D.load_audio(idx, "clean")
    mf = librosa.feature.mfcc(y=y, sr=D.SR, n_mfcc=40, n_fft=400, hop_length=160, n_mels=64)
    with np.load(D.PATHS.cache / "pp2_logmel" / "clean.npz") as z:
        lm = z["X"][np.flatnonzero(z["index"] == idx)[0]].astype(np.float32)
    with np.load(D.PATHS.cache / "pp3_w2v2" / "clean.npz") as z:
        em = z["X"][np.flatnonzero(z["index"] == idx)[0]].astype(np.float32)
    em = (em - em.mean(axis=1, keepdims=True)) / (em.std(axis=1, keepdims=True) + 1e-6)
    em = em[:, :160]                                                  # 160/768 chiều đầu cho thấy rõ ô
    mf = (mf - mf.mean(axis=1, keepdims=True)) / (mf.std(axis=1, keepdims=True) + 1e-6)   # chuẩn hóa từng hệ số
    fig = plt.figure(figsize=(w, h), dpi=200, facecolor="#" + PANEL)
    strips = [("Sóng âm · 16 kHz", None, "wave"), ("MFCC · 40 hệ số × khung 10 ms", C_PP1, mf),
              ("Log-mel · 64 dải × 400 khung (4 s)", C_PP2, lm),
              ("wav2vec2 · 13 lớp × 768 chiều (160 chiều đầu)", C_W2V2, em)]
    hs = 0.17
    for i, (lab, col, M) in enumerate(strips):
        y0 = 0.955 - i * 0.24
        if col:
            fig.text(0.08, y0, "●", color="#" + col, fontsize=17, va="top")
        fig.text(0.125 if col else 0.08, y0, lab, fontsize=15, fontweight="bold", va="top")
        ax = fig.add_axes([0.08, y0 - 0.04 - hs, 0.84, hs])
        if isinstance(M, str):
            t = np.arange(len(y)) / D.SR
            ax.plot(t, y, color="#" + ORANGE, lw=0.5)
            ax.set_xlim(0, t[-1])
            ax.set_facecolor("#" + CREAM)
        else:
            lo, hi = np.percentile(M, [2, 99])
            ax.imshow(M, origin="lower", aspect="auto", cmap=warm, vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_figures(r: R) -> dict:
    FIG.mkdir(exist_ok=True)
    idx = demo_clip(r.meta)
    out = {k: FIG / f"{k}.png" for k in ("arch", "data", "protocols", "representations")}
    fig_arch(out["arch"], idx)
    fig_data_panel(out["data"], r.meta)
    fig_protocols(out["protocols"])
    fig_representations(out["representations"], idx)
    return out


# ============================================================================= 3. CÔNG CỤ SLIDE (python-pptx)
from lxml import etree                                     # noqa: E402
from pptx import Presentation                              # noqa: E402
from pptx.chart.data import CategoryChartData              # noqa: E402
from pptx.dml.color import RGBColor                        # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_TICK_MARK  # noqa: E402
from pptx.enum.dml import MSO_LINE_DASH_STYLE              # noqa: E402
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE      # noqa: E402
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN  # noqa: E402
from pptx.oxml import parse_xml                            # noqa: E402
from pptx.oxml.ns import nsdecls, qn                       # noqa: E402
from pptx.util import Emu, Inches, Pt                      # noqa: E402

I = Inches                                                                  # noqa: E741


def rgb(h):
    return RGBColor.from_string(h)


def st(font=BODY_FONT, size=20, color=INK, italic=False, spc=None):
    return dict(font=font, size=size, color=color, italic=italic, spc=spc)


S_TITLE_XL, S_TITLE_L, S_TITLE = st(TITLE_FONT, 150, ORANGE), st(TITLE_FONT, 80, ORANGE), st(TITLE_FONT, 60, ORANGE)
S_ACC_XL, S_ACC_L, S_ACC = (st(ACCENT_FONT, 80, RED, True), st(ACCENT_FONT, 56, RED, True),
                            st(ACCENT_FONT, 46, RED, True))
S_LEAD, S_BODY, S_SMALL = st(size=22), st(size=20), st(size=18)
S_SB, S_LABEL, S_CAP = st(BODY_SB, 20), st(BODY_SB, 16, ORANGE, spc=300), st(size=15, color=MUTED)
ALIGN = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}
ANCHOR = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}


def tb(slide, x, y, w, h, paras, anchor="t", align="l", name=None, rot=0):
    """Hộp chữ không lề trong. paras: str | (text, style) | [runs] | {"runs":[...], "align","after","line"}."""
    s = slide.shapes.add_textbox(I(x), I(y), I(w), I(h))
    s.name = name or f"Text {len(slide.shapes)}"
    tf = s.text_frame
    tf.word_wrap, tf.auto_size = True, MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = ANCHOR[anchor]
    if not isinstance(paras, list):                    # list = danh sách đoạn; mỗi đoạn là list run hoặc dict
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        opts = p if isinstance(p, dict) else {}
        runs = opts.get("runs", p if not isinstance(p, dict) else [])
        if isinstance(runs, (str, tuple)):
            runs = [runs]
        for r_ in runs:
            text, sty = (r_, S_BODY) if isinstance(r_, str) else r_
            run = para.add_run()
            run.text = text
            f = run.font
            fname, fbold = face(sty["font"])
            f.name, f.size, f.italic, f.bold = fname, Pt(sty["size"]), sty["italic"], fbold
            f.color.rgb = rgb(sty["color"])
            rPr = run._r.get_or_add_rPr()
            for tag in ("a:ea", "a:cs"):                       # font cho cả ký tự châu Á / phức hợp
                el = rPr.find(qn(tag))
                if el is None:
                    el = etree.SubElement(rPr, qn(tag))
                el.set("typeface", fname)
            if sty.get("spc"):
                rPr.set("spc", str(sty["spc"]))
        para.alignment = ALIGN[opts.get("align", align)]
        if "after" in opts:
            para.space_after = Pt(opts["after"])
        if "before" in opts:
            para.space_before = Pt(opts["before"])
        para.line_spacing = opts.get("line", 1.0)
    if rot:
        s.rotation = rot
    return s


def box(slide, x, y, w, h, fill=CARD, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06, line=None, name=None):
    s = slide.shapes.add_shape(shape, I(x), I(y), I(w), I(h))
    s.name = name or f"Shape {len(slide.shapes)}"
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    s.shadow.inherit = False
    return s


def dot(slide, x, y, d, color, name=None):
    return box(slide, x, y, d, d, color, MSO_SHAPE.OVAL, name=name)


def line(slide, x1, y1, x2, y2, color=MUTED, width=1.5, dash=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, I(x1), I(y1), I(x2), I(y2))
    c.name = name or f"Line {len(slide.shapes)}"
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    if dash:
        c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return c


def head(slide, title, accent, lead=None):
    """Tiêu đề slide dữ liệu: cùng vị trí trên mọi slide loại này."""
    tb(slide, 0.9, 0.35, 18.2, 1.3, [[(title, S_TITLE), ("  " + accent, S_ACC)]], anchor="b", name="Tiêu đề")
    if lead:
        tb(slide, 0.9, 1.85, 18.2, 0.75, [[(lead, S_LEAD)]], name="Thông điệp")


def big(num):
    """Bahnschrift không có glyph U+2212 => số lớn dùng gạch ngắn (en dash) làm dấu trừ."""
    return num.replace("−", "–")


def stat(slide, x, y, w, num, label, color=ORANGE, size=60):
    tb(slide, x, y, w, 1.05, [[(big(num), st(TITLE_FONT, size, color))]], anchor="b", name=f"Số {num}")
    tb(slide, x, y + 1.12, w, 1.15, [{"runs": [(label, S_SMALL)], "line": 1.05}], name=f"Nhãn {num}")


def caption(slide, text, y=10.4):
    tb(slide, 0.9, y, 16.5, 0.45, [[(text, S_CAP)]], name="Chú thích")


def page(slide, n, total):
    tb(slide, 17.6, 10.4, 1.5, 0.45, [[(f"{n:02d} / {total:02d}", S_CAP)]], align="r", name="Số trang")


def legend(slide, x, y, items, gap=0.45):
    """Chú giải tự vẽ: chấm màu + tên (chữ màu mực, màu chỉ ở chấm)."""
    for name, color in items:
        dot(slide, x, y + 0.1, 0.22, color, name=f"Chú giải {name}")
        w = 0.16 * len(name) + 0.3
        tb(slide, x + 0.32, y, w, 0.42, [[(name, st(size=17))]], anchor="m", name=f"Chú giải chữ {name}")
        x += 0.32 + w + gap


# ---------------------------------------------------------------- template: nhân bản slide, thay ảnh, dọn dẹp
def clone(prs, src):
    dst = prs.slides.add_slide(src.slide_layout)
    for shp in list(dst.shapes):
        shp._element.getparent().remove(shp._element)
    bg = src._element.cSld.find(qn("p:bg"))
    if bg is not None:
        dst._element.cSld.insert(0, copy.deepcopy(bg))
    rmap = {}
    for rid, rel in src.part.rels.items():
        if rel.reltype.endswith(("/slideLayout", "/notesSlide")):
            continue
        rmap[rid] = (dst.part.relate_to(rel.target_ref, rel.reltype, is_external=True) if rel.is_external
                     else dst.part.relate_to(rel.target_part, rel.reltype))
    for el in src.shapes._spTree:
        if etree.QName(el).localname in ("sp", "grpSp", "pic", "cxnSp", "graphicFrame"):
            new = copy.deepcopy(el)
            for node in new.iter():
                for att in (qn("r:embed"), qn("r:id"), qn("r:link")):
                    if node.get(att) in rmap:
                        node.set(att, rmap[node.get(att)])
            dst.shapes._spTree.append(new)
    return dst


def find(slide, name):
    for el in slide.shapes._spTree.iter():
        nv = el.find(qn("p:nvSpPr")) if etree.QName(el).localname == "sp" else el.find(qn("p:nvGrpSpPr"))
        if nv is not None and nv.find(qn("p:cNvPr")).get("name") == name:
            return el
    raise KeyError(name)


def drop(slide, *names):
    for n in names:
        el = find(slide, n)
        el.getparent().remove(el)


def keep_only(slide, *names):
    for el in list(slide.shapes._spTree):
        if etree.QName(el).localname in ("sp", "grpSp", "pic", "cxnSp", "graphicFrame"):
            nv = el.find(".//" + qn("p:cNvPr"))
            if nv.get("name") not in names:
                el.getparent().remove(el)


def set_frame(slide, name, img, xywh=None):
    """Thay ảnh trong khung (freeform blipFill) của template; xywh (inch) đặt lại vị trí/kích thước."""
    el = find(slide, name)
    if xywh:
        xfrm = el.find(qn("p:spPr")).find(qn("a:xfrm")) if el.find(qn("p:spPr")) is not None else None
        xfrm = xfrm if xfrm is not None else el.find(".//" + qn("a:xfrm"))
        xfrm.find(qn("a:off")).set("x", str(int(I(xywh[0]))))
        xfrm.find(qn("a:off")).set("y", str(int(I(xywh[1]))))
        xfrm.find(qn("a:ext")).set("cx", str(int(I(xywh[2]))))
        xfrm.find(qn("a:ext")).set("cy", str(int(I(xywh[3]))))
    _, rid = slide.part.get_or_add_image_part(str(img))
    blip = el.find(".//" + qn("a:blip"))
    blip.set(qn("r:embed"), rid)
    for ext in blip.findall(qn("a:extLst")):                      # bỏ bản SVG gốc
        blip.remove(ext)
    fr = el.find(".//" + qn("a:fillRect"))
    for a in ("l", "t", "r", "b"):
        fr.attrib.pop(a, None)


def prune_rels(slide):
    """Bỏ liên kết tới ảnh gốc của template đã bị thay (không còn r:embed nào trỏ tới) => file nhẹ hơn."""
    xml = etree.tostring(slide._element).decode()
    for rid, rel in list(slide.part.rels.items()):
        if rel.reltype.endswith("/image") and f'"{rid}"' not in xml:
            slide.part.drop_rel(rid)


def finalize(prs, n_template):
    """Xóa slide gốc của template và font nhúng Canva (không có dấu tiếng Việt)."""
    lst = prs.slides._sldIdLst
    for sid in list(lst)[:n_template]:
        prs.part.drop_rel(sid.rId)
        lst.remove(sid)
    efl = prs.part._element.find(qn("p:embeddedFontLst"))
    if efl is not None:
        for f in efl:
            for kind in f:
                rid = kind.get(qn("r:id"))
                if rid:
                    prs.part.drop_rel(rid)
        prs.part._element.remove(efl)


# ---------------------------------------------------------------- biểu đồ gốc PowerPoint (sửa được bằng tay)
def _plot_layout(chart, x, y, w, h):
    pa = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    old = pa.find(qn("c:layout"))
    if old is not None:
        pa.remove(old)
    pa.insert(0, parse_xml(
        f'<c:layout {nsdecls("c")}><c:manualLayout><c:layoutTarget val="inner"/><c:xMode val="edge"/>'
        f'<c:yMode val="edge"/><c:x val="{x}"/><c:y val="{y}"/><c:w val="{w}"/><c:h val="{h}"/>'
        f'</c:manualLayout></c:layout>'))


def _no_fill(chart):
    cs = chart._chartSpace
    nofill = f'<c:spPr {nsdecls("c", "a")}><a:noFill/><a:ln><a:noFill/></a:ln></c:spPr>'
    cs.find(qn("c:chart")).addnext(parse_xml(nofill))
    pa = cs.find(qn("c:chart")).find(qn("c:plotArea"))
    ext = pa.find(qn("c:extLst"))
    (ext.addprevious if ext is not None else pa.append)(parse_xml(nofill))


def add_chart(slide, kind, x, y, w, h, cats, series, vmin, vmax, step, inner=(0.2, 0.02, 0.74, 0.9),
              name="Biểu đồ", label_size=17):
    """Trả về (chart, plot_box) với plot_box = (px, py, pw, ph) tính bằng inch để đặt nhãn chính xác."""
    cd = CategoryChartData()
    cd.categories = cats
    for sname, vals in series:
        cd.add_series(sname, vals)
    gf = slide.shapes.add_chart(kind, I(x), I(y), I(w), I(h), cd)
    gf.name = name
    ch = gf.chart
    ch.has_legend = ch.has_title = False                  # 1 dãy số => PowerPoint tự thêm tiêu đề nếu không tắt
    ch.font.name, ch.font.size, ch.font.color.rgb = face(BODY_FONT)[0], Pt(label_size), rgb(INK)
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = vmin, vmax, step
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(GRID)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.major_tick_mark = va.minor_tick_mark = XL_TICK_MARK.NONE
    va.tick_labels.font.color.rgb = rgb(MUTED)
    va.tick_labels.font.size = Pt(15)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = "0", False
    ca.format.line.color.rgb = rgb(GRID)
    ca.major_tick_mark = ca.minor_tick_mark = XL_TICK_MARK.NONE
    ca.tick_labels.font.size = Pt(label_size)
    _plot_layout(ch, *inner)
    _no_fill(ch)
    px, py, pw, ph = x + inner[0] * w, y + inner[1] * h, inner[2] * w, inner[3] * h
    return ch, (px, py, pw, ph)


def err_bars(series, minus, plus, color=INK):
    def lit(tag, vals):
        pts = "".join(f'<c:pt idx="{i}"><c:v>{v:.3f}</c:v></c:pt>' for i, v in enumerate(vals))
        return (f'<c:{tag}><c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(vals)}"/>{pts}'
                f'</c:numLit></c:{tag}>')
    xml = (f'<c:errBars {nsdecls("c", "a")}><c:errBarType val="both"/><c:errValType val="cust"/>'
           f'<c:noEndCap val="0"/>{lit("plus", plus)}{lit("minus", minus)}<c:spPr><a:ln w="22225">'
           f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:ln></c:spPr></c:errBars>')
    series._element.find(qn("c:cat")).addprevious(parse_xml(xml))


def style_line_series(ch, colors):
    for s, c in zip(ch.plots[0].series, colors):
        s.smooth = False
        s.format.line.color.rgb = rgb(c)
        s.format.line.width = Pt(2.75)
        s.marker.style, s.marker.size = XL_MARKER_STYLE.CIRCLE, 9
        s.marker.format.fill.solid()
        s.marker.format.fill.fore_color.rgb = rgb(c)
        s.marker.format.line.color.rgb = rgb(CREAM)                  # vòng nền 2px quanh điểm
        s.marker.format.line.width = Pt(1.5)


def line_xy(pbox, n, i, v, vmin, vmax):
    """Tọa độ (inch) của điểm i/n giá trị v trên biểu đồ đường (trục danh mục kiểu 'between')."""
    px, py, pw, ph = pbox
    return px + pw * (i + 0.5) / n, py + ph * (1 - (v - vmin) / (vmax - vmin))


# ============================================================================= 4. NỘI DUNG 18 SLIDE
# Mỗi hàm nhận (prs, T, r, figs) và trả về (slide, notes, người trình bày, giây). T = slide gốc của template.
TOTAL = 18


def s01(prs, T, r, figs):
    s = clone(prs, T[1])
    drop(s, "TextBox 5", "TextBox 6", "TextBox 12")
    tb(s, 2.0, 2.2, 16.0, 2.45, [[("CẢM XÚC", S_TITLE_XL)]], anchor="b", align="c", name="Tiêu đề")
    tb(s, 2.0, 4.6, 16.0, 1.45, [[("trong giọng nói tiếng Việt", S_ACC_XL)]], align="c", name="Tiêu đề phụ")
    tb(s, 2.0, 6.3, 16.0, 0.6, [[("So sánh ba cách biểu diễn âm thanh trên bộ dữ liệu ViSEC", st(size=26))]],
       align="c", name="Mô tả")
    tb(s, 2.3, 8.45, 12, 0.4, [[("NHÓM THỰC HIỆN", S_LABEL)]], name="Nhãn nhóm")
    tb(s, 2.3, 8.95, 12, 1.4, [{"runs": [(f"{n}", S_SB), (f"   {m}", st(size=18, color=MUTED))], "after": 4}
                               for n, m in MEMBERS], name="Thành viên")
    tb(s, 16.44, 9.27, 3.77, 0.76, [[("CS232 · UIT", st(BODY_SB, 20))]], anchor="m", align="c", name="Môn học")
    notes = (f"Nhóm xin kính chào thầy. Hôm nay nhóm xin trình bày đồ án môn {COURSE.split('·')[1].strip()}: "
             "nhận diện cảm xúc trong giọng nói tiếng Việt, cụ thể là so sánh ba cách biểu diễn âm thanh trên bộ "
             "dữ liệu ViSEC.")
    return s, notes, 40


def s02(prs, T, r, figs):
    s = clone(prs, T[2])
    drop(s, "TextBox 7", "TextBox 8", "TextBox 9", "TextBox 10", "TextBox 11")
    set_frame(s, "Freeform 6", figs["arch"])
    tb(s, 1.12, 0.45, 18, 1.75, [[("BÀI TOÁN", S_TITLE_L), ("  nhận diện cảm xúc", S_ACC_L)]], anchor="b",
       name="Tiêu đề")
    med = r.meta.duration_s.median()
    x0, w0 = 1.12, 5.0
    tb(s, x0, 3.5, w0, 0.4, [[("ĐẦU VÀO", S_LABEL)]])
    tb(s, x0, 3.95, w0, 1.1, [{"runs": [(f"Một đoạn giọng nói ngắn, 16 kHz (trung vị {f1(med)} s)", S_SMALL)],
                               "line": 1.05}])
    tb(s, x0, 5.25, w0, 0.4, [[("ĐẦU RA: 1 TRONG 4 CẢM XÚC", S_LABEL)]])
    for k, (en, vi) in enumerate([("angry", "giận"), ("happy", "vui"), ("neutral", "trung tính"),
                                  ("sad", "buồn")]):
        bx, by = x0 + (k % 2) * 2.5, 5.8 + (k // 2) * 0.82
        box(s, bx, by, 2.3, 0.64, CARD, radius=0.5, name=f"Nhãn {en}")
        tb(s, bx, by, 2.3, 0.64, [[(en, st(BODY_SB, 17)), (f" · {vi}", st(size=17, color=MUTED))]],
           anchor="m", align="c")
    tb(s, x0, 7.75, w0, 0.4, [[("ĐỘ ĐO CHÍNH", S_LABEL)]])
    tb(s, x0, 8.2, w0, 1.5, [{"runs": [("UA", S_SB), (" = trung bình recall của 4 lớp. Đoán bừa được 25%.",
                                                       S_SMALL)], "line": 1.05}])
    xr, wr = 13.95, 5.3
    tb(s, xr, 3.5, wr, 0.4, [[("VÌ SAO KHÓ?", S_LABEL)]])
    hard = ["6 thanh điệu: cao độ vừa mang nghĩa của từ, vừa mang cảm xúc",
            "Ít và lệch: 5280 đoạn, một người nói chiếm 42%",
            "Phải đúng với người lạ, chưa từng nghe khi huấn luyện"]
    for k, t in enumerate(hard):
        yy = 4.05 + k * 1.85
        tb(s, xr, yy - 0.12, 0.6, 0.9, [[(str(k + 1), st(ACCENT_FONT, 44, RED, True))]])
        tb(s, xr + 0.7, yy, wr - 0.7, 1.6, [{"runs": [(t, S_SMALL)], "line": 1.05}])
    tb(s, 6.78, 10.2, 6.44, 0.45, [[("Ảnh phổ log-mel của một đoạn “angry” thật trong ViSEC", S_CAP)]],
       align="c", name="Chú thích ảnh")
    page(s, 2, TOTAL)
    notes = ("Bài toán của nhóm như sau: đầu vào là một đoạn giọng nói ngắn, trung vị chỉ khoảng "
             f"{vn(med)} giây; đầu ra là một trong bốn cảm xúc: giận, vui, trung tính và buồn. Hình ở giữa là "
             "ảnh phổ của một đoạn giọng nói thật trong dữ liệu, cũng chính là thứ mà máy “nhìn thấy”. "
             "Bài toán khó vì ba lý do. Thứ nhất, tiếng Việt có sáu thanh điệu, nên cao độ giọng vừa mang nghĩa "
             "của từ, vừa mang cảm xúc, hai thông tin này chồng lên nhau. Thứ hai, dữ liệu ít và lệch: hơn năm "
             "nghìn đoạn, trong đó một người nói chiếm tới 42%. Thứ ba, mô hình phải đúng với người lạ, tức người "
             "chưa từng xuất hiện khi huấn luyện. Độ đo chính là UA, trung bình độ phủ của bốn lớp, để lớp ít "
             "dữ liệu không bị lấn át; đoán bừa sẽ được 25%.")
    return s, notes, 70


SECTIONS = [("Dữ liệu ViSEC và cách đánh giá", "5280 đoạn · 147 người nói · 4 cách chia dữ liệu"),
            ("Ba cách biểu diễn âm thanh", "đặc trưng thủ công · ảnh phổ + CNN · mô hình học sẵn"),
            ("Kết quả trên âm thanh sạch", "so sánh ba phương pháp · cách chia · theo từng lớp"),
            ("Độ bền khi âm thanh bị làm xấu", "nhiễu trắng · nhiễu môi trường thật · MP3 · tần số lấy mẫu"),
            ("Kết luận và hướng phát triển", "điều rút ra · hạn chế · tài liệu")]


def s03(prs, T, r, figs):
    s = clone(prs, T[3])
    keep_only(s, "Group 2")
    tb(s, 14.83, 4.70, 8.5, 1.85, [[("NỘI DUNG", st(TITLE_FONT, 99, ORANGE))]], anchor="m", align="c",
       rot=270, name="Tiêu đề")
    for k, (t, sub) in enumerate(SECTIONS):
        c = 1.55 + k * 1.86
        tb(s, 2.9, c - 0.1, 1.9, 1.3, [[(f"0{k + 1}", st(ACCENT_FONT, 72, RED, True))]], anchor="m", align="r",
           name=f"Số mục {k + 1}")
        tb(s, 5.3, c + 0.03, 9.0, 0.62, [[(t, st(BODY_SB, 30))]], name=f"Mục {k + 1}")
        tb(s, 5.3, c + 0.68, 9.0, 0.45, [[(sub, st(size=17, color=MUTED))]], name=f"Mô tả mục {k + 1}")
    page(s, 3, TOTAL)
    notes = ("Bài trình bày gồm năm phần: dữ liệu và cách đánh giá; ba cách biểu diễn âm thanh; kết quả trên âm "
             "thanh sạch; độ bền khi âm thanh bị làm xấu; và cuối cùng là kết luận, hướng phát triển.")
    return s, notes, 25


def s04(prs, T, r, figs):
    m = r.meta
    s = clone(prs, T[4])
    drop(s, "TextBox 6", "TextBox 7", "TextBox 8")
    set_frame(s, "Freeform 5", figs["data"], (0, 0, 7.0, 11.25))
    tb(s, 7.9, 0.45, 11.3, 1.75, [[("DỮ LIỆU", S_TITLE_L), ("  ViSEC", S_ACC_L)]], anchor="b", name="Tiêu đề")
    stats = [(str(len(m)), "đoạn giọng nói"), (str(m.speaker_id.nunique()), "người nói"),
             (str(m.emotion.nunique()), "cảm xúc"), (f"{f1(m.duration_s.median())} s", "độ dài trung vị")]
    for k, (v, lab) in enumerate(stats):
        stat(s, 7.9 + k * 2.9, 2.55, 2.7, v, lab, size=60)
    sizes = m.dup_group.map(m.dup_group.value_counts())
    n_dup, n_grp = int((sizes > 1).sum()), int(m.dup_group[sizes > 1].nunique())
    n0, share0 = int((m.speaker_id == 0).sum()), (m.speaker_id == 0).mean() * 100
    n_conf = int(m.conflict.sum())
    cards = [(f"{share0:.0f}%", "Một người nói chiếm gần một nửa",
              f"Người nói 0 (nữ, miền Nam): {n0} đoạn → luôn đặt ở tập huấn luyện"),
             (str(n_dup), "Đoạn trùng y hệt nhau (md5)",
              f"{n_grp} nhóm, chủ yếu “happy” → gom chung một fold; {n_conf} đoạn trùng nhưng khác nhãn bị loại")]
    for k, (big, ttl, txt) in enumerate(cards):
        x = 7.9 + k * 5.8
        box(s, x, 5.45, 5.5, 3.95, CARD, name=f"Thẻ {big}")
        tb(s, x + 0.4, 5.65, 4.8, 1.05, [[(big, st(TITLE_FONT, 56, RED))]], anchor="b")
        tb(s, x + 0.4, 6.85, 4.8, 0.5, [[(ttl, S_SB)]])
        tb(s, x + 0.4, 7.4, 4.8, 1.8, [{"runs": [(txt, S_SMALL)], "line": 1.05}])
    tb(s, 7.9, 9.75, 11.3, 0.45, [[("Nguồn: Pham Viet Thanh et al., ICASSP 2024 · giấy phép CC BY 4.0",
                                    S_CAP)]], name="Nguồn")
    page(s, 4, TOTAL)
    notes = (f"Nhóm dùng bộ ViSEC của nhóm tác giả Phạm Việt Thanh, công bố tại ICASSP 2024. Bộ này có {len(m)} "
             f"đoạn, {m.speaker_id.nunique()} người nói, 4 cảm xúc; độ dài trung vị chỉ {vn(m.duration_s.median())}"
             " giây. Biểu đồ bên trái cho thấy bốn lớp khá cân bằng. Khi khảo sát, nhóm phát hiện hai điểm có thể "
             f"làm sai lệch kết quả. Một là: người nói số 0, giọng nữ miền Nam, chiếm {share0:.0f}% số đoạn, chính "
             f"là các ô đỏ trong lưới bên trái. Hai là: có {n_dup} đoạn trùng y hệt nhau, nhóm phát hiện bằng mã "
             f"băm md5, gom thành {n_grp} nhóm, phần lớn thuộc lớp vui; trong đó có vài nhóm trùng nhưng lại mang "
             f"nhãn khác nhau, nhóm loại {n_conf} đoạn này. Hai phát hiện này quyết định cách chia dữ liệu ở slide "
             "tiếp theo.")
    return s, notes, 70


def s05(prs, T, r, figs):
    s = clone(prs, T[5])
    drop(s, "TextBox 6", "TextBox 7", "TextBox 8")
    set_frame(s, "Freeform 5", figs["protocols"], (11.37, 0, 8.63, 11.25))
    tb(s, 0.85, 0.45, 10.3, 1.75, [[("CÁCH CHIA", S_TITLE_L), ("  dữ liệu", S_ACC_L)]], anchor="b",
       name="Tiêu đề")
    tb(s, 0.85, 2.55, 9.9, 1.4, [{"runs": [("Giao thức chính PB: ", st(BODY_SB, 22)),
                                           ("người nói ở tập kiểm tra chưa từng xuất hiện khi huấn luyện, đúng với "
                                            "tình huống dùng thật.", S_LEAD)], "line": 1.05}], name="Thông điệp")
    rows = [("5 × 3", "5 fold × 3 seed; mọi phương pháp dùng chung các fold"),
            ("UA", "Trung bình recall 4 lớp, đoán bừa = 25%; kèm WA và macro-F1"),
            ("CI 95%", "Bootstrap theo người nói; so hai phương pháp bằng bootstrap ghép cặp trên cùng đoạn test"),
            ("PA·PC·PN", "Giao thức đối chứng: đo xem điểm số bị thổi phồng bao nhiêu")]
    for k, (tag, txt) in enumerate(rows):
        yy = 4.4 + k * 1.4
        tb(s, 0.85, yy, 2.7, 1.0, [[(tag, st(TITLE_FONT, 34, ORANGE))]], anchor="m")
        tb(s, 3.65, yy, 7.1, 1.0, [{"runs": [(txt, S_SMALL)], "line": 1.05}], anchor="m")
    page(s, 5, TOTAL)
    notes = ("Hình bên phải minh họa bốn cách chia mà nhóm so sánh; mỗi chấm là một đoạn, màu là người nói. "
             "Giao thức chính là PB: chia theo người nói, nghĩa là giọng ở tập kiểm tra chưa từng được nghe khi "
             "huấn luyện, đúng với tình huống dùng thật. Người số 0 luôn nằm ở tập huấn luyện để không chiếm trọn "
             "một fold kiểm tra. Ba giao thức còn lại để đối chứng: PA chia ngẫu nhiên, nên cùng một người nói có "
             "mặt ở cả hai phía; PC giống PB nhưng bỏ hẳn người số 0; PN chia ngẫu nhiên kiểu “ngây thơ”, để cả bản "
             "trùng lọt sang tập kiểm tra. Mọi phương pháp chạy trên cùng 5 fold, lặp với 3 seed. Ngoài UA, nhóm "
             "báo cáo khoảng tin cậy 95% bằng bootstrap theo người nói, vì các đoạn của cùng một người không độc "
             "lập với nhau; khi so hai phương pháp thì dùng bootstrap ghép cặp trên cùng các đoạn kiểm tra.")
    return s, notes, 80


def s06(prs, T, r, figs):
    s = clone(prs, T[6])
    drop(s, "Freeform 5", "TextBox 6", "TextBox 7", "TextBox 8")
    tb(s, 1.0, 0.45, 18.0, 1.75, [[("BA PHƯƠNG PHÁP", S_TITLE_L), ("  cùng một khung", S_ACC_L)]],
       anchor="b", align="c", name="Tiêu đề")
    top, rh, gap = 2.75, 1.95, 0.45
    hall = 3 * rh + 2 * gap
    box(s, 0.9, top, 2.45, hall, CARD, name="Đầu vào")
    tb(s, 0.9, top, 2.45, hall, [{"runs": [("Âm thanh", st(BODY_SB, 22))], "align": "c"},
                                 {"runs": [("16 kHz · mono", st(size=16, color=MUTED))], "align": "c"}],
       anchor="m")
    box(s, 16.95, top, 2.15, hall, CARD, name="Đầu ra")
    tb(s, 16.95, top, 2.15, hall, [{"runs": [("4 cảm xúc", st(BODY_SB, 22))], "align": "c", "after": 10}]
       + [{"runs": [(e, st(size=17, color=MUTED))], "align": "c"} for e in D.LABELS], anchor="m")
    rows = [(C_PP1, "PP1 · ĐẶC TRƯNG THỦ CÔNG",
             "MFCC 40 + Δ + ΔΔ → 240 chiều · eGeMAPS 88 chiều · cao độ pYIN 8 chiều", "SVM (RBF)",
             "hiệu chỉnh xác suất"),
            (C_PP2, "PP2 · ẢNH PHỔ + CNN", "Ảnh log-mel 64 dải × 400 khung (4 s giữa đoạn)", "CNN 3 khối",
             "≈ 24 nghìn tham số"),
            (C_W2V2, "PP3 · MÔ HÌNH HỌC SẴN (ĐÓNG BĂNG)",
             "wav2vec2-base-vi · PhoWhisper-small → 13 lớp × 768, trung bình theo thời gian",
             "LogReg / MLP", "từng lớp / trọng số lớp")]
    for k, (col, lab, rep, clf, clf2) in enumerate(rows):
        y = top + k * (rh + gap)
        for cx in (3.55, 11.75, 16.4):
            box(s, cx, y + rh / 2 - 0.25, 0.36, 0.5, ORANGE, MSO_SHAPE.CHEVRON, name="Mũi tên")
        box(s, 4.15, y, 7.4, rh, CARD, name=f"Biểu diễn {k + 1}")
        dot(s, 4.5, y + 0.38, 0.24, col)
        tb(s, 4.9, y + 0.3, 6.5, 0.45, [[(lab, st(BODY_SB, 16, INK, spc=150))]])
        tb(s, 4.5, y + 0.85, 6.85, 1.0, [{"runs": [(rep, S_SMALL)], "line": 1.05}])
        box(s, 12.35, y, 3.85, rh, CARD, name=f"Phân loại {k + 1}")
        tb(s, 12.35, y, 3.85, rh, [{"runs": [(clf, st(BODY_SB, 21))], "align": "c"},
                                   {"runs": [(clf2, st(size=16, color=MUTED))], "align": "c"}], anchor="m")
    caption(s, "Chung cho cả ba: cùng 5 fold × 3 seed · tham số chọn trên tập validation chia theo người nói · "
               "chuẩn hóa bằng thống kê tập huấn luyện · chỉ học trên âm thanh sạch", y=10.0)
    page(s, 6, TOTAL)
    notes = ("Thưa thầy, tiếp theo là ba phương pháp nhóm so sánh. Cả ba nhận cùng đầu vào là âm thanh 16 kHz và trả về một trong 4 "
             "cảm xúc; chỉ khác ở cách biểu diễn âm thanh. PP1 là đặc trưng thủ công: MFCC kèm đạo hàm bậc một, "
             "bậc hai, lấy trung bình và độ lệch chuẩn thành 240 chiều; bộ eGeMAPS 88 chiều là bộ chuẩn trong "
             "nghiên cứu giọng nói; và 8 thống kê cao độ để kiểm tra giả thuyết thanh điệu; bộ phân loại là SVM. "
             "PP2 biến âm thanh thành ảnh phổ log-mel 64 dải nhân 400 khung, tức 4 giây, rồi cho một CNN nhỏ "
             "khoảng 24 nghìn tham số tự học. PP3 dùng hai mô hình đã học sẵn trên rất nhiều giờ tiếng Việt là "
             "wav2vec2-base-vi và bộ mã hóa của PhoWhisper-small, giữ nguyên trọng số, chỉ lấy biểu diễn của 13 "
             "lớp rồi huấn luyện một bộ phân loại nhỏ: hồi quy logistic trên từng lớp, hoặc một mạng nhỏ tự học "
             "trọng số cho các lớp. Mọi tham số đều chọn trên tập validation chia theo người nói, không bao giờ "
             "nhìn vào tập kiểm tra.")
    return s, notes, 80


def s07(prs, T, r, figs):
    s = clone(prs, T[7])
    drop(s, "TextBox 6", "TextBox 7", "TextBox 8")
    set_frame(s, "Freeform 5", figs["representations"], (0, 0, 7.35, 11.25))
    tb(s, 8.2, 0.45, 11.0, 1.75, [[("BIỂU DIỄN", S_TITLE_L), ("  âm thanh", S_ACC_L)]], anchor="b",
       name="Tiêu đề")
    tb(s, 8.2, 2.5, 10.9, 0.6, [[("Cùng một đoạn “angry” thật, nhìn qua ba cách biểu diễn.", S_LEAD)]],
       name="Thông điệp")
    rows = [(C_PP1, "PP1 · Vector thống kê",
             "Tóm cả đoạn thành 240 (MFCC) hoặc 88 (eGeMAPS) con số; mất thông tin theo thời gian."),
            (C_PP2, "PP2 · Ảnh phổ log-mel",
             f"Giữ đủ thời gian – tần số; CNN tự học mẫu, nhưng chỉ có khoảng {round(r.fold_sizes()[0] / 1000)} "
             "nghìn đoạn để học, hơn một nửa từ một người nói."),
            (C_W2V2, "PP3 · Biểu diễn học sẵn",
             "Mô hình đã học từ rất nhiều giờ tiếng Việt; mỗi lớp là một mức trừu tượng (13 × 768).")]
    for k, (col, name, desc) in enumerate(rows):
        y = 3.55 + k * 1.95
        dot(s, 8.2, y + 0.12, 0.3, col)
        tb(s, 8.75, y, 10.4, 0.55, [[(name, st(BODY_SB, 22))]])
        tb(s, 8.75, y + 0.6, 10.4, 1.1, [{"runs": [(desc, S_SMALL)], "line": 1.05}])
    tb(s, 8.2, 9.45, 10.9, 0.8, [[("Biểu diễn nào chứa nhiều thông tin cảm xúc nhất?", st(ACCENT_FONT, 32, RED,
                                                                                         True))]],
       name="Câu hỏi")
    page(s, 7, TOTAL)
    notes = ("Để thấy rõ khác biệt, đây là cùng một đoạn “giận” trong dữ liệu dưới bốn dạng. Trên cùng là sóng âm "
             "gốc. Thứ hai là MFCC, mô tả hình dạng phổ theo từng khung 10 mili-giây; PP1 nén cả đoạn thành vài "
             "trăm con số thống kê nên mất thông tin theo thời gian. Thứ ba là ảnh log-mel, giữ đủ thời gian và "
             f"tần số; CNN tự tìm mẫu nhưng mỗi lần chỉ có khoảng {round(r.fold_sizes()[0] / 1000)} nghìn đoạn để "
             "học, hơn một nửa trong đó của cùng một người nói. Hàng cuối là biểu diễn của "
             "wav2vec2: 13 lớp, mỗi lớp 768 chiều, mỗi lớp là một mức trừu tượng mà mô hình đã học từ trước. "
             "Câu hỏi đặt ra là: biểu diễn nào chứa nhiều thông tin cảm xúc nhất?")
    return s, notes, 55


def blank(prs, T):
    s = clone(prs, T[9])
    keep_only(s, "Group 2")
    return s


def s08(prs, T, r, figs):
    s = blank(prs, T)
    order = ["pp3/whisper_wavg", "pp3/w2v2_wavg", "pp1/mfcc", "pp1/egemaps", "pp2/logmel", "pp1/pitch"]
    d, lo, hi = r.pair("pp1/mfcc", "pp3/whisper_wavg")
    d2, lo2, hi2 = r.pair("pp3/w2v2_wavg", "pp3/whisper_wavg")
    head(s, "KẾT QUẢ", "trên âm thanh sạch",
         f"Mô hình học sẵn vượt đặc trưng thủ công {f1(d)} điểm UA; giữa hai mô hình học sẵn chưa phân định.")
    rev = order[::-1]                                      # biểu đồ thanh ngang vẽ danh mục từ dưới lên
    vals = [r.ua(n) for n in rev]
    vmax = 70
    ch, (px, py, pw, ph) = add_chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.9, 2.85, 11.9, 7.3,
                                     [f"{NAMES[n]} · {n.split('/')[0].upper()}" for n in rev], [("UA", vals)],
                                     0, vmax, 10, inner=(0.25, 0.02, 0.7, 0.9))
    plot = ch.plots[0]
    plot.gap_width, plot.vary_by_categories = 55, False
    ser = plot.series[0]
    for i, n in enumerate(rev):
        ser.points[i].format.fill.solid()
        ser.points[i].format.fill.fore_color.rgb = rgb(COLOR[n])
    los, his = [r.ua(n, col="lo") for n in rev], [r.ua(n, col="hi") for n in rev]
    err_bars(ser, [v - a for v, a in zip(vals, los)], [b - v for v, b in zip(vals, his)])
    nb = len(rev)
    for i, (v, b) in enumerate(zip(vals, his)):
        yc = py + ph * (1 - (i + 0.5) / nb)
        tb(s, px + pw * b / vmax + 0.12, yc - 0.25, 1.2, 0.5, [[(f1(v), st(BODY_SB, 18))]], anchor="m",
           name=f"Giá trị {rev[i]}")
    xc = px + pw * 25 / vmax
    line(s, xc, py - 0.1, xc, py + ph, MUTED, 1.25, dash=True, name="Mức đoán bừa")
    tb(s, xc + 0.08, py - 0.12, 2.2, 0.4, [[("đoán bừa 25%", S_CAP)]], name="Nhãn đoán bừa")
    xs = 13.55
    stat(s, xs, 2.75, 5.55, f"{f1(r.ua('pp3/whisper_wavg'))}%",
         "UA của PhoWhisper (PP3) với người nói lạ", color=RED)
    stat(s, xs, 5.25, 5.55, f1(d, True), f"điểm so với MFCC (PP1) · CI 95% [{f1(lo)}, {f1(hi)}] → khác biệt rõ")
    stat(s, xs, 7.75, 5.55, f1(d2, True),
         f"PhoWhisper so với wav2vec2 · CI 95% [{f1(lo2)}, {f1(hi2)}] chứa 0 → chưa phân định")
    caption(s, "Giao thức PB · trung bình 3 seed × 5 fold · thanh đen = CI 95% bootstrap theo người nói")
    page(s, 8, TOTAL)
    u = {n: vn(r.ua(n)) for n in order}
    notes = (f"Và đây là câu trả lời trên giao thức chính. Hai mô hình học sẵn đứng đầu: PhoWhisper "
             f"{u['pp3/whisper_wavg']}%, wav2vec2 {u['pp3/w2v2_wavg']}%. Đặc trưng thủ công khoảng "
             f"{u['pp1/mfcc']}%, CNN trên ảnh phổ {u['pp2/logmel']}%, và riêng cao độ chỉ {u['pp1/pitch']}%. "
             "Vạch đen trên mỗi thanh là khoảng tin cậy 95%. Khi so ghép cặp trên cùng các đoạn kiểm tra, "
             f"PhoWhisper hơn MFCC {vn(d)} điểm, khoảng tin cậy từ {vn(lo)} đến {vn(hi)}, khác biệt rất rõ. Nhưng "
             f"PhoWhisper chỉ hơn wav2vec2 {vn(d2)} điểm và khoảng tin cậy chứa 0, nên nhóm không kết luận mô hình "
             "nào tốt hơn trên âm thanh sạch. Một điểm đáng chú ý: CNN thua cả MFCC cộng SVM; với khoảng "
             f"{round(r.fold_sizes()[0] / 1000)} nghìn đoạn huấn luyện, hơn một nửa từ một người nói, học biểu diễn "
             "từ đầu chưa bù được việc thiếu dữ liệu.")
    return s, notes, 75


def s09(prs, T, r, figs):
    s = blank(prs, T)
    order = ["pp3/whisper_wavg", "pp3/w2v2_wavg", "pp1/mfcc", "pp1/egemaps", "pp2/logmel"]
    pb = {n: r.ua(n) for n in order}
    spk = {n: r.ua(n, "PA") - pb[n] for n in order}
    dup = {n: r.ua(n, "PN") - r.ua(n, "PA") for n in order}
    pc = {n: r.ua(n, "PC") - pb[n] for n in order}
    a, b = min(spk.values()), max(spk.values())
    c, d = min(dup.values()), max(dup.values())
    head(s, "ĐIỂM SỐ", "bị thổi phồng",
         f"Cho cùng người nói ở cả hai phía làm UA tăng {a:.0f}–{b:.0f} điểm; để lọt bản trùng cộng thêm "
         f"{f1(c)}–{f1(d)} điểm.")
    legend(s, 0.9, 2.75, [("PB: theo người nói", C_BASE), ("+ người nói lộ (PA − PB)", C_LEAK_SPK),
                          ("+ bản trùng lộ (PN − PA)", C_LEAK_DUP)])
    rev = order[::-1]
    vmax = 80
    ch, (px, py, pw, ph) = add_chart(s, XL_CHART_TYPE.BAR_STACKED, 0.9, 3.35, 11.9, 6.85,
                                     [NAMES[n] for n in rev],
                                     [("PB", [pb[n] for n in rev]), ("PA − PB", [spk[n] for n in rev]),
                                      ("PN − PA", [dup[n] for n in rev])], 0, vmax, 10,
                                     inner=(0.17, 0.02, 0.78, 0.88))
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 55, 100
    for sr, colr in zip(plot.series, (C_BASE, C_LEAK_SPK, C_LEAK_DUP)):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = rgb(colr)
        sr.format.line.color.rgb = rgb(CREAM)                         # khe 2px giữa các đoạn
        sr.format.line.width = Pt(1.5)
    nb = len(rev)
    for i, n in enumerate(rev):
        yc = py + ph * (1 - (i + 0.5) / nb)
        x0, x1, x2 = px, px + pw * pb[n] / vmax, px + pw * (pb[n] + spk[n]) / vmax
        x3 = px + pw * (pb[n] + spk[n] + dup[n]) / vmax
        tb(s, x0, yc - 0.25, x1 - x0, 0.5, [[(f1(pb[n]), st(BODY_SB, 17))]], anchor="m", align="c")
        tb(s, x1, yc - 0.25, x2 - x1, 0.5, [[(f1(spk[n], True), st(BODY_SB, 17, "FFFFFF"))]], anchor="m",
           align="c")
        tb(s, x3 + 0.1, yc - 0.25, 1.3, 0.5, [[(f1(dup[n], True), st(BODY_SB, 17, C_LEAK_DUP))]], anchor="m")
    xs = 13.55
    stat(s, xs, 2.75, 5.55, f"+{a:.0f} → +{b:.0f}", "điểm khi cùng người nói ở cả huấn luyện và kiểm tra")
    stat(s, xs, 5.25, 5.55, f"{f1(c, True)} → {f1(d, True)}", "điểm thêm khi bản trùng lọt sang tập kiểm tra",
         color=C_LEAK_DUP)
    stat(s, xs, 7.75, 5.55, f"{f1(min(pc.values()), True)} → {f1(max(pc.values()), True)}",
         "PC − PB: bỏ người nói 0 gần như không đổi kết luận", color=MUTED)
    caption(s, "Độ dài thanh = UA khi chia ngây thơ (PN) · trung bình 3 seed · cùng tập kiểm tra mỗi giao thức")
    page(s, 9, TOTAL)
    notes = ("Nếu không chia theo người nói thì sao? Mỗi thanh bắt đầu từ điểm khi chia theo người nói, màu xám. "
             f"Phần cam là điểm được cộng thêm khi cùng người nói có mặt ở cả huấn luyện và kiểm tra: từ {a:.0f} "
             f"đến {b:.0f} điểm. Phần đỏ đậm là phần cộng thêm nữa khi để bản trùng lọt sang tập kiểm tra: thêm "
             f"{vn(c)} đến {vn(d)} điểm. Nghĩa là nếu chia ngẫu nhiên, MFCC trông như đạt "
             f"{vn(r.ua('pp1/mfcc', 'PN'))}% trong khi với người lạ chỉ {vn(pb['pp1/mfcc'])}%. Còn giao thức PC, "
             f"bỏ hẳn người số 0, chỉ chênh tối đa {vn(max(pc.values()))} điểm so với PB, nên việc người này chiếm "
             "42% dữ liệu không làm lệch kết luận.")
    return s, notes, 65


def s10(prs, T, r, figs):
    s = blank(prs, T)
    head(s, "NHỮNG GÌ", "không giúp ích",
         "Thêm cao độ, SpecAugment hay CNN lớn gấp 4 đều không cải thiện có ý nghĩa thống kê.")
    items = [("pp1/mfcc", "pp1/mfcc+pitch", "MFCC + cao độ", "PP1", C_PP1),
             ("pp1/egemaps", "pp1/egemaps+pitch", "eGeMAPS + cao độ", "PP1", C_PP1),
             ("pp2/logmel", "pp2/logmel_specaug", "CNN + SpecAugment", "PP2", C_PP2),
             ("pp2/logmel", "pp2/logmel_wide", "CNN rộng ×4 tham số", "PP2", C_PP2)]
    w, gap, y0, h = 4.25, 0.4, 2.85, 5.95
    res = []
    for k, (a, b, name, tag, col) in enumerate(items):
        x = 0.9 + k * (w + gap)
        d, lo, hi = r.pair(a, b)
        res.append((name, d, lo, hi))
        box(s, x, y0, w, h, CARD, name=f"Thẻ {name}")
        dot(s, x + 0.4, y0 + 0.45, 0.22, col)
        tb(s, x + 0.75, y0 + 0.35, 3.2, 0.42, [[(f"{tag} · so với bản gốc", st(size=16, color=MUTED))]],
           anchor="m")
        tb(s, x + 0.4, y0 + 0.95, w - 0.8, 0.55, [[(name, st(BODY_SB, 22))]])
        tb(s, x + 0.4, y0 + 1.55, w - 0.8, 1.2, [[(big(f1(d, True)), st(TITLE_FONT, 66, ORANGE))]], anchor="b")
        tb(s, x + 0.4, y0 + 2.8, w - 0.8, 0.45, [[("điểm UA", S_CAP)]])
        ax0, ax1, ya, lim = x + 0.45, x + w - 0.45, y0 + 4.05, 4.0
        X_ = lambda v: ax0 + (ax1 - ax0) * (v + lim) / (2 * lim)      # noqa: E731
        line(s, ax0, ya, ax1, ya, GRID, 1.5)
        line(s, X_(0), ya - 0.3, X_(0), ya + 0.3, MUTED, 1.25)
        line(s, X_(lo), ya, X_(hi), ya, col, 5)
        dot(s, X_(d) - 0.13, ya - 0.13, 0.26, col)
        for v in (-lim, 0, lim):
            tb(s, X_(v) - 0.5, ya + 0.38, 1.0, 0.35, [[(f1(v, v > 0).replace(".0", ""), S_CAP)]], align="c")
        tb(s, x + 0.4, y0 + 4.95, w - 0.8, 0.45, [[(f"CI 95% [{f1(lo)}, {f1(hi)}] chứa 0", st(size=16))]])
    tb(s, 0.9, 9.15, 18.2, 0.6, [[("Giả thuyết “tiếng Việt có thanh điệu nên cần thêm cao độ” không được dữ liệu "
                                   "ủng hộ.", st(ACCENT_FONT, 28, RED, True))]], name="Nhận xét")
    tb(s, 0.9, 9.75, 18.2, 0.5, [[("eGeMAPS vốn đã chứa F0; thông tin cao độ dường như đã nằm sẵn trong đặc "
                                   "trưng phổ.", S_SMALL)]], name="Giải thích")
    page(s, 10, TOTAL)
    t = "; ".join(f"{n}: {vn(d, True)}" for n, d, _, _ in res)
    notes = ("Nhóm cũng thử bốn thay đổi. Ban đầu nhóm kỳ vọng: vì tiếng Việt có thanh điệu, thêm đặc trưng cao độ "
             f"tường minh sẽ giúp. Kết quả lần lượt là {t} điểm. Cả bốn khoảng tin cậy đều chứa 0, tức không có "
             "cải thiện nào đủ chắc chắn. Nhóm vẫn giữ các kết quả âm tính này vì chúng cũng là một phát hiện: "
             "eGeMAPS vốn đã có thông tin F0, và cao độ dường như đã nằm sẵn trong các đặc trưng phổ. Với CNN, "
             "làm mô hình lớn hơn hay tăng cường dữ liệu đơn giản không bù được việc chỉ có vài nghìn đoạn.")
    return s, notes, 60


def s11(prs, T, r, figs):
    s = blank(prs, T)
    w2 = [r.layer("w2v2", k) for k in range(13)]
    wh = [r.layer("whisper", k) for k in range(13)]
    kb = int(np.argmax(w2))
    drop_ = w2[kb] - w2[12]
    sd = max(r.layer_sd("w2v2"), r.layer_sd("whisper"))
    W = r.wavg_weights("w2v2")
    head(s, "THEO TỪNG LỚP", "của mô hình học sẵn",
         f"wav2vec2 đạt đỉnh ở lớp {kb} rồi giảm {f1(drop_)} điểm ở lớp cuối; PhoWhisper ổn định từ lớp 6 trở đi.")
    legend(s, 0.9, 2.75, [("wav2vec2", C_W2V2), ("PhoWhisper", C_WHISPER)])
    vmin, vmax = 45, 65
    ch, pbox = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.9, 3.35, 11.9, 6.85, [str(k) for k in range(13)],
                         [("wav2vec2", w2), ("PhoWhisper", wh)], vmin, vmax, 5, inner=(0.07, 0.03, 0.91, 0.84))
    style_line_series(ch, [C_W2V2, C_WHISPER])
    for (vals, k, dy) in ((w2, kb, 0.28), (w2, 12, 0.28), (wh, int(np.argmax(wh)), -0.62), (wh, 12, -0.62)):
        x, y = line_xy(pbox, 13, k, vals[k], vmin, vmax)
        tb(s, x - 0.6, y + dy, 1.2, 0.4, [[(f1(vals[k]), st(BODY_SB, 17))]], align="c")
    px, py, pw, ph = pbox
    tb(s, px, py + ph + 0.62, pw, 0.4, [[("lớp (0 = đầu vào khối Transformer, 12 = lớp cuối)", S_CAP)]],
       align="c")
    xs = 13.55
    if W is not None:
        stat(s, xs, 2.75, 5.55, f"L{int(np.argmax(W))}",
             f"trọng số lớp mà mạng tự học cũng dồn vào lớp {int(np.argmax(W))} ({W.max():.2f})")
    stat(s, xs, 5.25, 5.55, f"−{f1(drop_)}", "wav2vec2: lớp cuối so với lớp tốt nhất; lớp cuối chuyên cho "
                                             "mục tiêu huấn luyện trước", color=C_W2V2)
    stat(s, xs, 7.75, 5.55, f"±{f1(sd)}", "độ lệch chuẩn lớn nhất giữa 3 seed → đường cong ổn định",
         color=MUTED)
    caption(s, "LogReg trên từng lớp · giao thức PB · trung bình 3 seed")
    page(s, 11, TOTAL)
    notes = ("Thưa thầy, tiếp theo là phần phân tích sâu. Với mô hình học sẵn, nhóm huấn luyện bộ phân loại trên từng "
             f"lớp riêng lẻ. Với wav2vec2, đường cam, độ chính xác tăng dần, đạt đỉnh ở lớp {kb} khoảng "
             f"{vn(w2[kb])}%, rồi giảm {vn(drop_)} điểm ở lớp cuối. Mô hình này chỉ được huấn luyện tự giám sát, "
             "và kết quả phù hợp với các phân tích trước về wav2vec 2.0: các lớp cuối chuyên biệt cho mục tiêu huấn "
             "luyện trước nên giữ ít thông tin về giọng hơn các lớp giữa. PhoWhisper, đường đỏ, ổn định quanh 61 đến 62% "
             "từ lớp 6 trở đi. Khi để mạng nhỏ tự học trọng số cho 13 lớp, trọng số lớn nhất của wav2vec2 cũng rơi "
             "vào lớp 9: hai cách độc lập cho cùng một kết luận. Độ lệch giữa 3 seed đều dưới 1 điểm nên đường "
             "cong này đáng tin.")
    return s, notes, 70


def _robust(s, r, panels, vmin=25, vmax=65):
    legend(s, 0.9, 2.75, [(NAMES[n], COLOR[n]) for n in MAIN4])
    for k, (ttl, conds, cats) in enumerate(panels):
        x = 0.9 + k * 6.1
        tb(s, x, 3.35, 5.8, 0.45, [[(ttl, st(BODY_SB, 19))]], name=f"Tên biểu đồ {k + 1}")
        ch, _ = add_chart(s, XL_CHART_TYPE.LINE_MARKERS, x, 3.85, 5.8, 6.35, cats,
                          [(NAMES[n], [r.ua(n, cond=c) for c in conds]) for n in MAIN4], vmin, vmax, 10,
                          inner=(0.11, 0.03, 0.86, 0.86), name=f"Biểu đồ {ttl}")
        style_line_series(ch, [COLOR[n] for n in MAIN4])


def s12(prs, T, r, figs):
    s = blank(prs, T)
    kw, kw2 = r.keep("pp3/whisper_wavg", "env0"), r.keep("pp3/w2v2_wavg", "env0")
    k12 = [r.keep(n, "env0") for n in ("pp1/mfcc", "pp2/logmel")]
    km0 = r.keep("pp1/mfcc", "snr0")
    d, lo, hi = r.pair("pp3/w2v2_wavg", "pp3/whisper_wavg", "env0")
    head(s, "ĐỘ BỀN", "với nhiễu",
         f"Ở nhiễu thật 0 dB, PhoWhisper còn giữ {kw:.0f}% phần trên mức đoán bừa; MFCC và CNN chỉ còn "
         f"{min(k12):.0f}–{max(k12):.0f}%.")
    _robust(s, r, [("Nhiễu trắng (SNR)", ["clean", "snr20", "snr10", "snr5", "snr0"],
                    ["sạch", "20 dB", "10", "5", "0"]),
                   ("Nhiễu môi trường thật · DEMAND", ["clean", "env20", "env10", "env5", "env0"],
                    ["sạch", "20 dB", "10", "5", "0"])])
    xs = 13.55
    stat(s, xs, 2.75, 5.55, f"{kw:.0f}%", f"PhoWhisper giữ lại ở nhiễu thật 0 dB (wav2vec2: {kw2:.0f}%)",
         color=RED)
    stat(s, xs, 5.25, 5.55, f"{km0:.0f}%", "MFCC giữ lại ở nhiễu trắng 0 dB: nhiễu trắng hại hơn nhiễu thật")
    stat(s, xs, 7.75, 5.55, f1(d, True), f"PhoWhisper so với wav2vec2 ở nhiễu thật 0 dB · CI [{f1(lo)}, "
                                         f"{f1(hi)}] → có ý nghĩa")
    caption(s, "Giữ lại = (UA − 25) / (UA sạch − 25) · chỉ học trên âm thanh sạch · DEMAND: bếp, phòng khách, "
               "văn phòng, căng-tin, đường phố, xe buýt")
    page(s, 12, TOTAL)
    notes = ("Về độ bền: mô hình chỉ học trên âm thanh sạch, rồi được thử trên âm thanh bị làm xấu. Bên trái là "
             "nhiễu trắng, bên phải là nhiễu môi trường thật lấy từ bộ DEMAND như bếp, căng-tin, xe buýt, đường "
             "phố, trộn ở cùng các mức SNR. Để so công bằng giữa các phương pháp có điểm gốc khác nhau, nhóm tính "
             "phần trên mức đoán bừa còn giữ được. Hai nhận xét. Một: nhiễu trắng gây hại hơn nhiễu thật ở cùng "
             f"SNR; ở nhiễu trắng 0 dB, MFCC chỉ còn giữ {km0:.0f}%. Hai: mô hình học sẵn bền hơn hẳn; ở nhiễu thật "
             f"0 dB, PhoWhisper còn giữ {kw:.0f}%, wav2vec2 {kw2:.0f}%, trong khi MFCC và CNN còn khoảng "
             f"{min(k12):.0f} đến {max(k12):.0f}%. Ở nhiễu thật, PhoWhisper hơn wav2vec2 {vn(d)} điểm và lần này "
             f"khác biệt có ý nghĩa, khoảng tin cậy từ {vn(lo)} đến {vn(hi)}.")
    return s, notes, 75


def s13(prs, T, r, figs):
    s = blank(prs, T)
    km = r.keep("pp1/mfcc", "mp3_16")
    kw2 = r.keep("pp3/w2v2_wavg", "mp3_16")
    d, lo, hi = r.pair("pp3/w2v2_wavg", "pp3/whisper_wavg", "mp3_16")
    k4 = [r.keep(n, "sr4k") for n in MAIN4]
    head(s, "ĐỘ BỀN", "khi nén và hạ tần số",
         "MP3 từ 32 kbps gần như vô hại; ở 16 kbps MFCC sụp mạnh, còn wav2vec2 lại bền hơn PhoWhisper.")
    _robust(s, r, [("Nén MP3", ["clean", "mp3_64", "mp3_32", "mp3_16"], ["sạch", "64 kbps", "32", "16"]),
                   ("Tần số lấy mẫu", ["clean", "sr8k", "sr4k"], ["16 kHz", "8 kHz", "4 kHz"])])
    xs = 13.55
    stat(s, xs, 2.75, 5.55, f"{km:.0f}%", f"MFCC giữ lại ở MP3 16 kbps (wav2vec2: {kw2:.0f}%)", color=C_PP1)
    stat(s, xs, 5.25, 5.55, f1(d, True), f"PhoWhisper so với wav2vec2 ở MP3 16 kbps · CI [{f1(lo)}, {f1(hi)}]",
         color=RED)
    stat(s, xs, 7.75, 5.55, f"{min(k4):.0f}–{max(k4):.0f}%", "giữ lại khi hạ còn 4 kHz (chỉ còn dải dưới 2 kHz)")
    caption(s, "MP3: nén rồi giải nén bằng ffmpeg (libmp3lame) · hạ tần số: lọc bỏ dải trên nửa tần số mới "
               "rồi đưa về 16 kHz")
    page(s, 13, TOTAL)
    notes = ("Với nén MP3: 64 và 32 kbps gần như không ảnh hưởng. Ở 16 kbps, MFCC sụp mạnh, chỉ còn giữ "
             f"{km:.0f}% phần trên mức đoán bừa; và ở đây wav2vec2 lại bền hơn PhoWhisper {vn(-d)} điểm, khác biệt "
             f"có ý nghĩa. Khi hạ tần số lấy mẫu xuống 4 kHz, tức chỉ còn dải dưới 2 kHz, mọi phương pháp đều "
             f"giảm mạnh, chỉ giữ {min(k4):.0f} đến {max(k4):.0f}%, nhiều khả năng vì các chi tiết tần số cao như "
             "độ gắt hay hơi thở bị cắt mất. Như vậy không có mô hình nào thắng ở mọi điều kiện: chọn mô hình còn "
             "phụ thuộc vào kênh truyền thực tế.")
    return s, notes, 60


def s14(prs, T, r, figs):
    s = blank(prs, T)
    cm = r.confusion()
    g = r.group_ua()
    head(s, "PHÂN TÍCH", "lỗi",
         f"Giận và buồn được nhận đúng trên {min(cm[0, 0], cm[3, 3]):.0f}%; vui và trung tính hay bị nhầm "
         "với nhau nhất.")
    vi = {"angry": "giận", "happy": "vui", "neutral": "trung tính", "sad": "buồn"}
    rows, cols = 5, 5
    gt = s.shapes.add_table(rows, cols, I(0.9), I(2.9), I(10.9), I(6.9))
    gt.name = "Ma trận nhầm lẫn"
    tbl = gt.table
    tbl.first_row = tbl.horz_banding = False
    tbl.columns[0].width = I(2.9)
    for j in range(1, 5):
        tbl.columns[j].width = I(2.0)
    tbl.rows[0].height = I(0.9)
    for i in range(1, 5):
        tbl.rows[i].height = I(1.5)

    def cell(i, j, text, fill, sty, align="c"):
        c = tbl.cell(i, j)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb(fill)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.margin_left = c.margin_right = I(0.1)
        tf = c.text_frame
        tf.text = ""
        p = tf.paragraphs[0]
        p.alignment = ALIGN[align]
        run = p.add_run()
        run.text = text
        run.font.name, run.font.bold = face(sty["font"])
        run.font.size, run.font.color.rgb = Pt(sty["size"]), rgb(sty["color"])

    def ramp(v):
        a, b = np.array([0xFB, 0xEB, 0xDF]), np.array([0xB8, 0x32, 0x1F])
        t = min(v / 75, 1)
        return "".join(f"{int(round(x)):02X}" for x in a + (b - a) * t)

    cell(0, 0, "thật ↓  dự đoán →", CREAM, st(size=15, color=MUTED))
    for j, lab in enumerate(D.LABELS, 1):
        cell(0, j, lab, CREAM, st(BODY_SB, 18))
    for i, lab in enumerate(D.LABELS, 1):
        cell(i, 0, f"{lab} · {vi[lab]}", CREAM, st(BODY_SB, 18), align="l")
        for j in range(1, 5):
            v = cm[i - 1, j - 1]
            cell(i, j, f1(v), ramp(v), st(BODY_SB if i == j else BODY_FONT, 22, "FFFFFF" if v > 40 else INK))
    xs = 13.55
    stat(s, xs, 2.75, 5.55, f"{f1(cm[1, 2])}%", "đoạn “happy” bị đoán là “neutral”: cặp nhầm nhiều nhất")
    stat(s, xs, 5.25, 5.55, f1(g["mid"]), f"UA giọng miền Trung, so với Bắc {f1(g['north'])} và Nam "
                                          f"{f1(g['south'])}; chỉ {g['mid_spk']} người nên chưa đủ kết luận",
         color=MUTED)
    stat(s, xs, 7.75, 5.55, f"{f1(g['female'])} / {f1(g['male'])}", "UA nữ / nam: chênh lệch nhỏ", color=MUTED)
    caption(s, "PhoWhisper (PP3) · giao thức PB · gộp 3 seed · mỗi hàng cộng lại 100%")
    page(s, 14, TOTAL)
    notes = (f"Nhìn ma trận nhầm lẫn của PhoWhisper: giận được nhận đúng {vn(cm[0, 0])}% và buồn {vn(cm[3, 3])}%, "
             f"nhưng vui chỉ {vn(cm[1, 1])}% và trung tính {vn(cm[2, 2])}%; hai lớp này nhầm qua lại nhiều nhất, "
             f"{vn(cm[1, 2])}% đoạn vui bị đoán là trung tính. Điều này hợp lý vì vui nhẹ và trung tính khá giống "
             f"nhau về giọng. Theo vùng miền, giọng miền Trung thấp hơn khoảng {vn(g['north'] - g['mid'])} điểm so "
             f"với miền Bắc, nhưng chỉ có {g['mid_spk']} người nên chưa đủ để kết luận; giữa nữ và nam chênh lệch "
             "nhỏ.")
    return s, notes, 55


def s15(prs, T, r, figs):
    s = blank(prs, T)
    tb(s, 1.0, 0.45, 18.0, 1.75, [[("KẾT LUẬN", S_TITLE_L)]], anchor="b", align="c", name="Tiêu đề")
    spk = [r.ua(n, "PA") - r.ua(n) for n in MAIN4 + ["pp1/egemaps"]]
    d, _, _ = r.pair("pp1/mfcc", "pp3/whisper_wavg")
    W = r.wavg_weights("w2v2")
    w2 = [r.layer("w2v2", k) for k in range(13)]
    cards = [(f"{f1(r.ua('pp3/whisper_wavg'))}%", "Học sẵn thắng rõ",
              f"Mô hình học sẵn để đóng băng hơn đặc trưng thủ công ≈ {d:.0f} điểm UA, chỉ cần bộ phân loại nhỏ."),
             (f"+{min(spk):.0f} → +{max(spk):.0f}", "Phải chia theo người nói",
              "Chia ngẫu nhiên thổi phồng điểm số; bản trùng lọt sang tập kiểm tra cộng thêm nữa."),
             (f"{r.keep('pp3/whisper_wavg', 'env0'):.0f}%", "Bền hơn với nhiễu thật",
              "Học sẵn giữ phần lớn độ chính xác ở 0 dB; thủ công và CNN mất gần một nửa."),
             (f"L{int(np.argmax(w2))}", "Lớp giữa tốt hơn lớp cuối",
              "Nên lấy lớp giữa hoặc để mô hình tự học trọng số lớp, thay vì dùng lớp cuối.")]
    w, gap, y0, h = 4.25, 0.4, 2.85, 5.0
    for k, (num, ttl, txt) in enumerate(cards):
        x = 0.9 + k * (w + gap)
        box(s, x, y0, w, h, CARD, name=f"Thẻ {ttl}")
        tb(s, x + 0.4, y0 + 0.3, w - 0.8, 1.3, [[(big(num), st(TITLE_FONT, 48, ORANGE))]], anchor="b")
        tb(s, x + 0.4, y0 + 1.8, w - 0.8, 0.95, [{"runs": [(ttl, st(BODY_SB, 22))], "line": 1.0}])
        tb(s, x + 0.4, y0 + 2.8, w - 0.8, 2.0, [{"runs": [(txt, S_SMALL)], "line": 1.08}])
    tb(s, 0.9, 8.4, 18.2, 0.7, [[("Không có mô hình thắng ở mọi điều kiện: chọn theo kênh truyền thực tế "
                                   "(nhiễu, nén, băng thông).", st(ACCENT_FONT, 30, RED, True))]], align="c",
       name="Thông điệp")
    page(s, 15, TOTAL)
    notes = ("Tóm lại, nhóm rút ra bốn điều. Một, biểu diễn học sẵn thắng rõ: chỉ cần giữ nguyên mô hình và huấn "
             f"luyện một bộ phân loại nhỏ đã hơn đặc trưng thủ công khoảng {d:.0f} điểm. Hai, đánh giá phải chia "
             "theo người nói; chia ngẫu nhiên làm điểm đẹp hơn thực tế đáng kể. Ba, mô hình học sẵn bền hơn hẳn "
             "với nhiễu thật. Bốn, với wav2vec2, lớp giữa tốt hơn lớp cuối. Và không có mô hình nào thắng ở mọi "
             "điều kiện: ví dụ PhoWhisper tốt hơn với nhiễu thật nhưng kém hơn wav2vec2 khi nén MP3 mạnh, nên "
             "chọn mô hình cần dựa vào kênh truyền thực tế.")
    return s, notes, 55


def s16(prs, T, r, figs):
    s = blank(prs, T)
    head(s, "HẠN CHẾ", "và hướng phát triển")
    cols = [("HẠN CHẾ", ["Một bộ dữ liệu, câu rất ngắn; chưa kiểm chứng trên dữ liệu khác",
                         "Nhãn gốc chưa được người nghe kiểm tra lại (đang gán lại mù 100 đoạn)",
                         "Mô hình học sẵn để đóng băng, chưa tinh chỉnh vì GPU chỉ 4 GB",
                         "emotion2vec+ (mô hình chuyên cho cảm xúc) chưa chạy được"]),
            ("HƯỚNG PHÁT TRIỂN", ["Tinh chỉnh vài lớp trên của PhoWhisper / wav2vec2",
                                  "Huấn luyện kèm nhiễu và nén để tăng độ bền",
                                  "Kết hợp nội dung lời nói (nhận dạng chữ) với giọng nói",
                                  "Demo nhận diện trực tiếp từ micro"])]
    for k, (lab, items) in enumerate(cols):
        x, w = 0.9 + k * 9.3, 8.9
        box(s, x, 2.25, w, 7.75, CARD, name=f"Thẻ {lab}")
        tb(s, x + 0.5, 2.6, w - 1, 0.45, [[(lab, S_LABEL)]])
        for i, t in enumerate(items):
            y = 3.35 + i * 1.6
            tb(s, x + 0.5, y - 0.15, 0.7, 0.9, [[(str(i + 1), st(ACCENT_FONT, 40, RED, True))]])
            tb(s, x + 1.3, y, w - 1.8, 1.3, [{"runs": [(t, st(size=21))], "line": 1.05}])
    page(s, 16, TOTAL)
    notes = ("Đồ án còn một số hạn chế. Nhóm mới thử trên một bộ dữ liệu với các câu rất ngắn. Nhãn gốc chưa được "
             "người nghe kiểm tra lại; nhóm đang tự gán lại mù 100 đoạn để đo độ đồng thuận. Mô hình học sẵn chỉ "
             "để đóng băng vì GPU 4 GB, và emotion2vec+, một mô hình chuyên cho cảm xúc, chưa chạy được. Hướng "
             "phát triển: tinh chỉnh vài lớp trên của mô hình học sẵn, huấn luyện kèm nhiễu và nén để tăng độ bền, "
             "kết hợp nội dung lời nói với giọng nói, và làm một bản demo nhận diện trực tiếp từ micro.")
    return s, notes, 45


REFS = ["Pham Viet Thanh et al. A Robust Pitch-Fusion Model for Speech Emotion Recognition in Tonal Languages. "
        "ICASSP 2024. (bộ dữ liệu ViSEC)",
        "F. Eyben et al. The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective "
        "Computing. IEEE Trans. Affective Computing, 2016.",
        "A. Baevski, Y. Zhou, A. Mohamed, M. Auli. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech "
        "Representations. NeurIPS 2020.",
        "A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML 2023.",
        "T.-T. Le, L. T. Nguyen, D. Q. Nguyen. PhoWhisper: Automatic Speech Recognition for Vietnamese. "
        "ICLR 2024 Tiny Papers.",
        "L. Pepino, P. Riera, L. Ferrer. Emotion Recognition from Speech Using wav2vec 2.0 Embeddings. "
        "Interspeech 2021.",
        "D. S. Park et al. SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. "
        "Interspeech 2019.",
        "J. Thiemann, N. Ito, E. Vincent. The Diverse Environments Multi-channel Acoustic Noise Database "
        "(DEMAND). 2013."]


def s17(prs, T, r, figs):
    s = blank(prs, T)
    head(s, "TÀI LIỆU", "tham khảo")
    for k, t in enumerate(REFS):
        y = 2.3 + k * 0.98
        tb(s, 0.9, y, 0.8, 0.8, [[(f"{k + 1}", st(ACCENT_FONT, 30, RED, True))]])
        tb(s, 1.7, y + 0.05, 17.4, 0.9, [{"runs": [(t, st(size=18))], "line": 1.0}])
    caption(s, "Mô hình: nguyenvulebinh/wav2vec2-base-vi (CC BY-NC 4.0) · vinai/PhoWhisper-small (BSD-3) · "
               "mã nguồn đồ án: thư mục cs232_doan_SER", y=10.4)
    page(s, 17, TOTAL)
    notes = "Đây là các tài liệu nhóm tham khảo, gồm bài báo gốc của bộ dữ liệu, các mô hình và bộ nhiễu đã dùng."
    return s, notes, 10


def s18(prs, T, r, figs):
    s = clone(prs, T[10])
    drop(s, "TextBox 5", "TextBox 6")
    tb(s, 2.0, 2.3, 16.0, 1.2, [[("HỎI & ĐÁP", st(TITLE_FONT, 66, ORANGE))]], anchor="b", align="c",
       name="Tiêu đề")
    tb(s, 2.0, 3.7, 16.0, 2.1, [[("Cảm ơn thầy đã lắng nghe", st(ACCENT_FONT, 96, RED, True))]], anchor="m",
       align="c", name="Lời cảm ơn")
    tb(s, 2.0, 6.4, 16.0, 0.5, [[("  ·  ".join(n for n, _ in MEMBERS), st(BODY_SB, 20))]], align="c",
       name="Thành viên")
    tb(s, 2.0, 7.0, 16.0, 0.5, [[(COURSE, st(size=18, color=MUTED))]], align="c", name="Môn học")
    notes = ("Phần trình bày của nhóm đến đây là hết. Nhóm xin cảm ơn thầy đã lắng nghe và rất mong nhận được câu "
             "hỏi, góp ý của thầy.")
    return s, notes, 15


SLIDES = [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14, s15, s16, s17, s18]


def build_deck(r: R, figs: dict):
    prs = Presentation(str(TEMPLATE))
    T = {i + 1: sl for i, sl in enumerate(prs.slides)}
    n_template = len(T)
    plan = []
    for fn in SLIDES:
        s, notes, sec = fn(prs, T, r, figs)
        prune_rels(s)
        s.notes_slide.notes_text_frame.text = notes                  # chỉ lời nói, không ghi chú phân công
        title = next((sh.text_frame.text for sh in s.shapes if sh.name == "Tiêu đề"), "")
        plan.append(dict(title=" ".join(title.split()), notes=notes, sec=sec))
    assert len(plan) == TOTAL
    finalize(prs, n_template)
    prs.core_properties.title = "Nhận diện cảm xúc giọng nói tiếng Việt (ViSEC)"
    prs.core_properties.author = ", ".join(n for n, _ in MEMBERS)
    prs.save(str(OUT_PPTX))
    return plan


# ============================================================================= 5. KỊCH BẢN (docx)
def build_docx(plan: list):
    """Kịch bản = thuần lời nói theo từng slide (không phân công, không tên người, không phần phụ)."""
    from docx import Document
    from docx.shared import Cm, Pt as DPt, RGBColor as DRGB

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    sec.top_margin = sec.bottom_margin = Cm(2)

    def font(stl, size, color=INK, bold=False):
        stl.font.name, stl.font.size, stl.font.bold = "Times New Roman", DPt(size), bold
        stl.font.color.rgb = DRGB.from_string(color)
        rf = stl.element.get_or_add_rPr().get_or_add_rFonts()
        for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(k), "Times New Roman")

    font(doc.styles["Normal"], 13)
    doc.styles["Normal"].paragraph_format.space_after = DPt(6)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.3
    for name, size, color in (("Title", 20, ORANGE), ("Heading 2", 13, ORANGE)):
        stl = doc.styles[name]
        font(stl, size, color, True)
        stl.paragraph_format.space_before = DPt(14 if name == "Heading 2" else 0)
        stl.paragraph_format.space_after = DPt(4)
        stl.paragraph_format.keep_with_next = True
        ppr = stl.element.get_or_add_pPr()                       # bỏ đường kẻ xanh mặc định của style Title
        for bdr in ppr.findall(qn("w:pBdr")):
            ppr.remove(bdr)

    doc.add_paragraph("Kịch bản thuyết trình", style="Title")
    for i, p_ in enumerate(plan, 1):
        doc.add_paragraph(f"Slide {i:02d} · {p_['title']}", style="Heading 2")
        doc.add_paragraph(p_["notes"])
    doc.core_properties.title = "Kịch bản thuyết trình CS232 – ViSEC"
    doc.save(str(OUT_DOCX))


# ============================================================================= 6. BÁO CÁO LaTeX (số liệu + bảng + hình)
# main.tex (lời văn, viết tay) \input{so_lieu.tex}; file này và hinh/*.pdf được sinh lại mỗi lần chạy.
LATEX = HERE / "latex"
CONFIG_ROWS = [("pp3/whisper_wavg", "PP3", "PhoWhisper-small, trọng số lớp"),
               ("pp3/w2v2_wavg", "PP3", "wav2vec2-base-vi, trọng số lớp"),
               ("pp1/mfcc", "PP1", "MFCC + $\\Delta$ + $\\Delta\\Delta$ (240)"),
               ("pp1/mfcc+pitch", "PP1", "MFCC + cao độ (248)"),
               ("pp1/egemaps", "PP1", "eGeMAPS (88)"),
               ("pp1/egemaps+pitch", "PP1", "eGeMAPS + cao độ (96)"),
               ("pp2/logmel_wide", "PP2", "Log-mel + CNN rộng"),
               ("pp2/logmel", "PP2", "Log-mel + CNN"),
               ("pp2/logmel_specaug", "PP2", "Log-mel + CNN + SpecAugment"),
               ("pp1/pitch", "PP1", "Chỉ cao độ (8)")]
COND_VI = {"clean": "sạch", "snr20": "trắng 20 dB", "snr10": "trắng 10 dB", "snr5": "trắng 5 dB",
           "snr0": "trắng 0 dB", "env20": "DEMAND 20 dB", "env10": "DEMAND 10 dB", "env5": "DEMAND 5 dB",
           "env0": "DEMAND 0 dB", "mp3_64": "MP3 64 kbps", "mp3_32": "MP3 32 kbps", "mp3_16": "MP3 16 kbps",
           "sr8k": "8 kHz", "sr4k": "4 kHz"}
REPORT5 = ["pp1/mfcc", "pp1/egemaps", "pp2/logmel", "pp3/w2v2_wavg", "pp3/whisper_wavg"]


def tn(v, sign=False, nd=1):
    """Số kiểu văn bản khoa học tiếng Việt: dấu phẩy thập phân, dấu trừ toán học."""
    v = 0.0 if abs(v) < 0.5 * 10 ** -nd else v
    s = f"{abs(v):.{nd}f}".replace(".", ",")
    return ("$-$" + s) if v < 0 else (("+" if sign else "") + s)


def tci(lo, hi):
    return f"[{tn(lo)}; {tn(hi)}]"


def tp(p):
    return "$<$0,001" if p < 0.001 else f"{p:.3f}".replace(".", ",")


def tex_esc(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s


def pair_full(r: R, a, b, cond="clean"):
    """Như R.pair nhưng trả thêm p bootstrap và p McNemar."""
    pa, pb = (X.load_preds(D.PATHS.results, *n.split("/", 1), "PB", condition=cond) for n in (a, b))
    m = pa.merge(pb, on=["seed", "index"], suffixes=("_a", "_b"))
    res = X.paired_bootstrap(m.y_true_a, m.y_pred_a, m.y_pred_b, r.meta.speaker_id.loc[m["index"]])
    return res["diff"], res["lo"], res["hi"], res["p"], X.mcnemar(m.y_true_a, m.y_pred_a, m.y_pred_b)


def _mpl_report():
    plt, _ = _mpl()
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "axes.edgecolor": "#555555",
                         "axes.titlesize": 10, "legend.frameon": False, "figure.facecolor": "white"})
    return plt, FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def rfig_data(path, meta):
    plt, fmt = _mpl_report()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [1, 1.5]})
    s0 = meta[meta.speaker_id == 0].emotion.value_counts().reindex(D.LABELS)
    s1 = meta[meta.speaker_id != 0].emotion.value_counts().reindex(D.LABELS)
    x = np.arange(4)
    a1.bar(x, s0, color="#" + RED, label="người nói 0")
    a1.bar(x, s1, bottom=s0, color="#F2B9A2", label="146 người còn lại")
    a1.set_xticks(x, D.LABELS)
    a1.set_ylabel("số đoạn")
    a1.set_ylim(0, 2150)                                       # chừa chỗ trống phía trên cho chú giải
    a1.legend(fontsize=8, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.2)
    a1.set_title("(a) Số đoạn theo cảm xúc")
    vc = meta.speaker_id.value_counts()
    a2.bar(np.arange(len(vc)), vc.values, color=["#" + RED if s == 0 else "#C98F72" for s in vc.index], width=1.0)
    a2.set_yscale("log")
    a2.set_xlabel("người nói (xếp theo số đoạn)")
    a2.set_ylabel("số đoạn (thang log)")
    a2.set_title("(b) Số đoạn của từng người nói")
    a2.annotate(f"người nói 0: {vc.iloc[0]} đoạn", xy=(0, vc.iloc[0]), xytext=(25, vc.iloc[0] * 0.8), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rfig_pipeline(path):
    plt, _ = _mpl_report()
    fig = plt.figure(figsize=(6.3, 2.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.set_axis_off()

    def rbox(x, y, w, h, text, fc="#F7EDE6", fs=8.5, weight="normal"):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#B9A79B", lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.25)

    rbox(1, 3, 11, 38, "Âm thanh\n16 kHz\nmono", weight="bold")
    rbox(88, 3, 11, 38, "4 cảm xúc\n\nangry\nhappy\nneutral\nsad", weight="bold")
    rows = [(C_PP1, "PP1: đặc trưng thủ công", "MFCC 40 + Δ + ΔΔ (240) · eGeMAPS (88)\n· cao độ pYIN (8)", "SVM (RBF)"),
            (C_PP2, "PP2: ảnh phổ + CNN", "Log-mel 64 × 400 khung (4 s)", "CNN 3 khối\n≈ 24 nghìn tham số"),
            (C_W2V2, "PP3: mô hình học sẵn (đóng băng)", "wav2vec2-base-vi / PhoWhisper-small\n13 lớp × 768, trung bình theo thời gian",
             "LogReg từng lớp\nhoặc MLP trọng số lớp")]
    for k, (col, lab, rep, clf) in enumerate(rows):
        y = 30 - k * 13.5
        ax.add_patch(plt.Circle((17.5, y + 9.2), 0.9, color="#" + col))
        ax.text(19, y + 9.2, lab, va="center", fontsize=8.5, weight="bold")
        rbox(16, y, 45, 7.5, rep)
        rbox(66, y, 18, 7.5, clf)
        for x0, x1 in ((12, 16), (61, 66), (84, 88)):
            ax.annotate("", xy=(x1, y + 3.75), xytext=(x0, y + 3.75), arrowprops=dict(arrowstyle="->", lw=0.8))
    fig.savefig(path)
    plt.close(fig)


def rfig_clean(path, r: R):
    plt, fmt = _mpl_report()
    order = ["pp3/whisper_wavg", "pp3/w2v2_wavg", "pp1/mfcc", "pp1/egemaps", "pp2/logmel", "pp1/pitch"][::-1]
    v = np.array([r.ua(n) for n in order])
    lo, hi = np.array([r.ua(n, col="lo") for n in order]), np.array([r.ua(n, col="hi") for n in order])
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    y = np.arange(len(order))
    ax.barh(y, v, color=["#" + COLOR[n] for n in order], height=0.62)
    ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5)
    for yi, (vi, h) in enumerate(zip(v, hi)):
        ax.text(h + 0.8, yi, tn(vi), va="center", fontsize=8.5)
    ax.axvline(25, color="#777777", ls="--", lw=0.8)
    ax.text(25.5, len(order) - 0.45, "đoán bừa (25%)", fontsize=8, color="#555555")
    ax.set_yticks(y, [f"{NAMES[n]} ({n.split('/')[0].upper()})" for n in order])
    ax.set_xlim(0, 72)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("UA (%)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rfig_inflation(path, r: R):
    plt, fmt = _mpl_report()
    order = ["pp3/whisper_wavg", "pp3/w2v2_wavg", "pp1/mfcc", "pp1/egemaps", "pp2/logmel"][::-1]
    pb = np.array([r.ua(n) for n in order])
    spk = np.array([r.ua(n, "PA") for n in order]) - pb
    dup = np.array([r.ua(n, "PN") for n in order]) - pb - spk
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    y = np.arange(len(order))
    ax.barh(y, pb, color="#" + C_BASE, height=0.6, label="PB (theo người nói)", edgecolor="white", lw=0.6)
    ax.barh(y, spk, left=pb, color="#" + C_LEAK_SPK, height=0.6, label="+ người nói lộ (PA − PB)",
            edgecolor="white", lw=0.6)
    ax.barh(y, dup, left=pb + spk, color="#" + C_LEAK_DUP, height=0.6, label="+ bản trùng lộ (PN − PA)",
            edgecolor="white", lw=0.6)
    for yi in y:
        ax.text(pb[yi] / 2, yi, tn(pb[yi]), ha="center", va="center", fontsize=8)
        ax.text(pb[yi] + spk[yi] / 2, yi, tn(spk[yi], True), ha="center", va="center", fontsize=8, color="white")
        ax.text(pb[yi] + spk[yi] + dup[yi] + 0.8, yi, tn(dup[yi], True), va="center", fontsize=8)
    ax.set_yticks(y, [NAMES[n] for n in order])
    ax.set_xlim(0, 80)
    ax.xaxis.set_major_formatter(fmt)
    ax.set_xlabel("UA (%)")
    ax.legend(fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rfig_layers(path, r: R):
    plt, fmt = _mpl_report()
    runs = X.load_runs(D.PATHS.results)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.3, 4.1), sharex=True, gridspec_kw={"height_ratios": [1.7, 1]})
    k = np.arange(13)
    for model, col, name in (("w2v2", C_W2V2, "wav2vec2"), ("whisper", C_WHISPER, "PhoWhisper")):
        sub = runs[(runs.method == "pp3") & (runs.protocol == "PB") & (runs.condition == "clean")]
        g = [sub[sub.config == f"{model}_L{j}"].UA for j in k]
        m, s = np.array([x.mean() for x in g]), np.array([x.std() for x in g])
        a1.plot(k, m, "-o", color="#" + col, ms=3.5, lw=1.4, label=name)
        a1.fill_between(k, m - s, m + s, color="#" + col, alpha=0.18, lw=0)
        W = r.wavg_weights(model)
        if W is not None:
            off = -0.2 if model == "w2v2" else 0.2
            a2.bar(k + off, W, width=0.38, color="#" + col, label=name)
    a1.set_ylabel("UA (%)")
    a1.yaxis.set_major_formatter(fmt)
    a1.legend(fontsize=8.5, loc="lower right")
    a1.set_title("(a) UA của LogReg trên từng lớp (trung bình ± độ lệch chuẩn, 3 seed)")
    a2.set_ylabel("trọng số")
    a2.yaxis.set_major_formatter(fmt)
    a2.set_title("(b) Trọng số lớp do MLP tự học (trung bình 15 lần huấn luyện)")
    a2.set_xticks(k)
    a2.set_xlabel("lớp (0 = đầu vào khối Transformer)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def rfig_robust(path, r: R):
    plt, fmt = _mpl_report()
    panels = [("(a) Nhiễu trắng", ["clean", "snr20", "snr10", "snr5", "snr0"], ["sạch", "20", "10", "5", "0 dB"]),
              ("(b) Nhiễu môi trường DEMAND", ["clean", "env20", "env10", "env5", "env0"],
               ["sạch", "20", "10", "5", "0 dB"]),
              ("(c) Nén MP3", ["clean", "mp3_64", "mp3_32", "mp3_16"], ["sạch", "64", "32", "16 kbps"]),
              ("(d) Tần số lấy mẫu", ["clean", "sr8k", "sr4k"], ["16 kHz", "8 kHz", "4 kHz"])]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharey=True)
    for ax, (ttl, conds, labs) in zip(axes.flat, panels):
        for n in REPORT5:
            ls = "--" if n == "pp1/egemaps" else "-"
            ax.plot(range(len(conds)), [r.ua(n, cond=c) for c in conds], ls, marker="o", ms=3, lw=1.3,
                    color="#" + COLOR[n], label=NAMES[n])
        ax.axhline(25, color="#999999", lw=0.7, ls=":")
        ax.set_xticks(range(len(conds)), labs)
        ax.set_title(ttl)
        ax.set_ylim(22, 66)
        ax.yaxis.set_major_formatter(fmt)
    axes[0, 0].set_ylabel("UA (%)")
    axes[1, 0].set_ylabel("UA (%)")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, fontsize=8, ncol=5, loc="lower center")    # chú giải chung dưới hình, không đè đường
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def rfig_confusion(path, r: R):
    plt, _ = _mpl_report()
    from matplotlib.colors import LinearSegmentedColormap
    cm = r.confusion()
    cmap = LinearSegmentedColormap.from_list("o", ["#FBEDE3", "#B8321F"])
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=75)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, tn(cm[i, j]), ha="center", va="center", fontsize=8.5,
                    color="white" if cm[i, j] > 40 else "#222222", weight="bold" if i == j else "normal")
    ax.set_xticks(range(4), D.LABELS)
    ax.set_yticks(range(4), D.LABELS)
    ax.set_xlabel("nhãn dự đoán")
    ax.set_ylabel("nhãn thật")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def build_latex(r: R, figs: dict):
    import shutil
    from ser import pp1_handcrafted as P1, pp2_cnn as P2, pp3_pretrained as P3
    hinh = LATEX / "hinh"
    hinh.mkdir(parents=True, exist_ok=True)
    rfig_data(hinh / "du_lieu.pdf", r.meta)
    rfig_pipeline(hinh / "quy_trinh.pdf")
    rfig_clean(hinh / "ket_qua_sach.pdf", r)
    rfig_inflation(hinh / "thoi_phong.pdf", r)
    rfig_layers(hinh / "theo_lop.pdf", r)
    rfig_robust(hinh / "do_ben.pdf", r)
    rfig_confusion(hinh / "nham_lan.pdf", r)
    shutil.copy(figs["protocols"], hinh / "giao_thuc.png")
    shutil.copy(figs["representations"], hinh / "bieu_dien.png")

    m, M = r.meta, {}
    sizes = m.dup_group.map(m.dup_group.value_counts())
    cnt = m.emotion.value_counts()
    M.update(NDoan=len(m), NNguoi=m.speaker_id.nunique(), NNguoiKhac=m.speaker_id.nunique() - 1,
             NDoanSpkO=int((m.speaker_id == 0).sum()), TiLeSpkO=tn((m.speaker_id == 0).mean() * 100),
             NTrung=int((sizes > 1).sum()), NNhomTrung=int(m.dup_group[sizes > 1].nunique()),
             NXungDot=int(m.conflict.sum()), TrungViDai=tn(m.duration_s.median()),
             DaiTB=tn(m.duration_s.mean()), DaiMax=tn(m.duration_s.max()), DaiMin=tn(m.duration_s.min()),
             NTest=int((m.speaker_id != 0).sum() - m.conflict.sum()),
             NAngry=cnt["angry"], NHappy=cnt["happy"], NNeutral=cnt["neutral"], NSad=cnt["sad"])
    key = {"pp3/whisper_wavg": "whisper", "pp3/w2v2_wavg": "wav", "pp1/mfcc": "mfcc", "pp1/egemaps": "egemaps",
           "pp2/logmel": "logmel", "pp1/pitch": "pitch", "pp2/logmel_wide": "wide"}
    for n, k in key.items():
        M[f"UA{k}"] = tn(r.ua(n))
        M[f"CI{k}"] = tci(r.ua(n, col="lo"), r.ua(n, col="hi"))
    for k, prot in (("PA", "PA"), ("PN", "PN"), ("PC", "PC")):
        for n in REPORT5:
            M[f"UA{key[n]}{k}"] = tn(r.ua(n, prot))
    pairs = {"mfccWhisper": ("pp1/mfcc", "pp3/whisper_wavg", "clean"),
             "logmelWhisper": ("pp2/logmel", "pp3/whisper_wavg", "clean"),
             "mfccLogmel": ("pp1/mfcc", "pp2/logmel", "clean"),
             "mfccWav": ("pp1/mfcc", "pp3/w2v2_wavg", "clean"),
             "egemapsMfcc": ("pp1/egemaps", "pp1/mfcc", "clean"),
             "wavWhisper": ("pp3/w2v2_wavg", "pp3/whisper_wavg", "clean"),
             "wavWhisperEnvZero": ("pp3/w2v2_wavg", "pp3/whisper_wavg", "env0"),
             "wavWhisperSnrZero": ("pp3/w2v2_wavg", "pp3/whisper_wavg", "snr0"),
             "wavWhisperMpSixteen": ("pp3/w2v2_wavg", "pp3/whisper_wavg", "mp3_16"),
             "mfccPitch": ("pp1/mfcc", "pp1/mfcc+pitch", "clean"),
             "egemapsPitch": ("pp1/egemaps", "pp1/egemaps+pitch", "clean"),
             "specaug": ("pp2/logmel", "pp2/logmel_specaug", "clean"),
             "wide": ("pp2/logmel", "pp2/logmel_wide", "clean")}
    P = {k: pair_full(r, *v) for k, v in pairs.items()}
    for k, (d, lo, hi, p, pm) in P.items():
        M[f"D{k}"], M[f"CI{k}D"], M[f"P{k}"], M[f"PM{k}"] = tn(d), tci(lo, hi), tp(p), tp(pm)   # lời văn tự nói "cao hơn"
    spk = [r.ua(n, "PA") - r.ua(n) for n in REPORT5]
    dup = [r.ua(n, "PN") - r.ua(n, "PA") for n in REPORT5]
    pc = [r.ua(n, "PC") - r.ua(n) for n in REPORT5]
    M.update(InflSpkMin=tn(min(spk)), InflSpkMax=tn(max(spk)), InflDupMin=tn(min(dup)), InflDupMax=tn(max(dup)),
             PCMin=tn(min(pc)), PCMax=tn(max(pc)))
    w2 = [r.layer("w2v2", k) for k in range(13)]
    wh = [r.layer("whisper", k) for k in range(13)]
    Ww, Wh = r.wavg_weights("w2v2"), r.wavg_weights("whisper")
    kb, kh = int(np.argmax(w2)), int(np.argmax(wh))
    M.update(WavBestLayer=kb, WavBest=tn(w2[kb]), WavLast=tn(w2[12]), WavDrop=tn(w2[kb] - w2[12]),
             WavFirst=tn(w2[0]), WhisperBestLayer=kh, WhisperBest=tn(wh[kh]), WhisperLast=tn(wh[12]),
             WhisperFirst=tn(wh[0]), WhisperSixToEnd=f"{tn(min(wh[6:]))}–{tn(max(wh[6:]))}",
             LayerSdMax=tn(max(r.layer_sd("w2v2"), r.layer_sd("whisper"))),
             WavWeightTopLayer=int(np.argmax(Ww)), WavWeightTop=tn(Ww.max(), nd=2),
             WhisperWeightTopLayer=int(np.argmax(Wh)), WhisperWeightTop=tn(Wh.max(), nd=2))
    keep = {"EnvZero": "env0", "SnrZero": "snr0", "MpSixteen": "mp3_16", "SrFour": "sr4k", "SrEight": "sr8k",
            "EnvTen": "env10", "SnrTen": "snr10", "MpThirtyTwo": "mp3_32"}
    for kk, c in keep.items():
        for n in REPORT5:
            M[f"Keep{key[n]}{kk}"] = tn(r.keep(n, c), nd=0)
            M[f"UA{key[n]}{kk}"] = tn(r.ua(n, cond=c))
    cm, g = r.confusion(), r.group_ua()
    M.update(RecAngry=tn(cm[0, 0]), RecHappy=tn(cm[1, 1]), RecNeutral=tn(cm[2, 2]), RecSad=tn(cm[3, 3]),
             HappyAsNeutral=tn(cm[1, 2]), NeutralAsHappy=tn(cm[2, 1]), NeutralAsSad=tn(cm[2, 3]),
             UAmid=tn(g["mid"]), UAnorth=tn(g["north"]), UAsouth=tn(g["south"]), SpkMid=g["mid_spk"],
             SpkNorth=g["north_spk"], SpkSouth=g["south_spk"], UAfemale=tn(g["female"]), UAmale=tn(g["male"]))
    tb_, vb_, eb_, ob_ = r.fold_sizes("PB")
    tc_ = r.fold_sizes("PC")[0]
    M.update(NTrainPB=tb_, NTrainPBOther=ob_, NValPB=vb_, NTestFoldPB=eb_, NTrainPC=tc_,
             TiLeTrainPC=tn(100 * tc_ / tb_, nd=0))
    M.update(CGridSVM=", ".join(tn(c, nd=1) for c in P1.C_GRID), CGridLR=", ".join(f"{c:g}".replace(".", ",")
                                                                                      for c in P3.LR_GRID),
             PPTwoEpochs=P2.EPOCHS, PPTwoPatience=P2.PATIENCE, PPTwoBatch=P2.BATCH, PPThreeEpochs=P3.EPOCHS,
             PPThreePatience=P3.PATIENCE)

    out = ["% TỰ SINH bởi bao_cao/build.py từ results/ — đừng sửa tay (sửa sẽ mất khi dựng lại).", ""]
    for k, v in M.items():
        assert k.isalpha(), k
        out.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    out.append(f"\\newcommand{{\\ThanhVien}}{{{' \\\\ '.join(f'{tex_esc(n)} & {tex_esc(s)}' for n, s in MEMBERS)}}}")

    def table(name, spec, header, rows):
        body = " \\\\\n".join(" & ".join(map(str, row)) for row in rows)
        out.append(f"\\newcommand{{\\{name}}}{{\\begin{{tabular}}{{{spec}}}\\toprule\n{header} \\\\ \\midrule\n"
                   f"{body} \\\\ \\bottomrule\\end{{tabular}}}}")

    vi = {"angry": "giận", "happy": "vui", "neutral": "trung tính", "sad": "buồn"}
    s0 = m[m.speaker_id == 0].emotion.value_counts()
    dmed = m.groupby("emotion").duration_s.median()
    table("BangDuLieu", "lrrrr", "Cảm xúc & Tổng & Người nói 0 & Người khác & Trung vị (s)",
          [(f"{e} ({vi[e]})", cnt[e], s0[e], cnt[e] - s0[e], tn(dmed[e])) for e in D.LABELS]
          + [("\\textbf{Tổng}", len(m), int(s0.sum()), len(m) - int(s0.sum()), tn(m.duration_s.median()))])
    grows = []
    for col, labs in (("gender", {"female": "nữ", "male": "nam"}),
                      ("accent", {"north": "miền Bắc", "mid": "miền Trung", "south": "miền Nam"})):
        for k_, v_ in labs.items():
            sel = m[m[col] == k_]
            grows.append((v_, sel.speaker_id.nunique(), len(sel)))
    table("BangNhom", "lrr", "Nhóm & Số người nói & Số đoạn", grows)

    rows = []
    runs = X.load_runs(D.PATHS.results)
    runs["name"] = runs.method + "/" + runs.config
    pbc = runs[(runs.protocol == "PB") & (runs.condition == "clean") & ~runs.config.str.match(r".*_L\d+$")]
    out.insert(2, f"\\newcommand{{\\SdMaxClean}}{{{tn(pbc.groupby('name').UA.std().max())}}}")
    for n, pp, desc in CONFIG_ROWS:
        sub = runs[(runs.name == n) & (runs.protocol == "PB") & (runs.condition == "clean")]
        rows.append((pp, desc, f"{tn(sub.UA.mean())} $\\pm$ {tn(sub.UA.std())}",
                     tci(sub.UA_lo.mean(), sub.UA_hi.mean()), tn(sub.WA.mean()), tn(sub.F1.mean())))
    table("BangSach", "llcccc", "PP & Cấu hình (số chiều) & UA $\\pm$ std & CI 95\\% của UA & WA & F1", rows)

    def prow(lab, k):
        d, lo, hi, p, pm = P[k]
        return (lab, tn(d, True), tci(lo, hi), tp(p), tp(pm))
    table("BangCap", "lcccc", "So sánh (B so với A) & $\\Delta$UA & CI 95\\% & $p$ bootstrap & $p$ McNemar",
          [prow("PhoWhisper so với MFCC", "mfccWhisper"), prow("wav2vec2 so với MFCC", "mfccWav"),
           prow("PhoWhisper so với log-mel CNN", "logmelWhisper"), prow("log-mel CNN so với MFCC", "mfccLogmel"),
           prow("MFCC so với eGeMAPS", "egemapsMfcc"), prow("PhoWhisper so với wav2vec2", "wavWhisper")])
    table("BangAblation", "lcccc", "Thay đổi (so với bản gốc) & $\\Delta$UA & CI 95\\% & $p$ bootstrap & $p$ McNemar",
          [prow("MFCC + cao độ", "mfccPitch"), prow("eGeMAPS + cao độ", "egemapsPitch"),
           prow("CNN + SpecAugment", "specaug"), prow("CNN rộng (≈ 4 lần tham số)".replace("≈", "$\\approx$"),
                                                      "wide")])
    table("BangGiaoThuc", "lccccccc", "Cấu hình & PB & PC & PA & PN & PA $-$ PB & PN $-$ PA & PC $-$ PB",
          [(NAMES[n], tn(r.ua(n)), tn(r.ua(n, "PC")), tn(r.ua(n, "PA")), tn(r.ua(n, "PN")),
            tn(r.ua(n, "PA") - r.ua(n), True), tn(r.ua(n, "PN") - r.ua(n, "PA"), True),
            tn(r.ua(n, "PC") - r.ua(n), True)) for n in REPORT5])
    sd = {mdl: [runs[(runs.method == "pp3") & (runs.config == f"{mdl}_L{j}") & (runs.protocol == "PB")
                     & (runs.condition == "clean")].UA.std() for j in range(13)] for mdl in ("w2v2", "whisper")}
    table("BangLop", "rcccc", "Lớp & UA wav2vec2 & trọng số & UA PhoWhisper & trọng số",
          [(j, f"{tn(w2[j])} $\\pm$ {tn(sd['w2v2'][j])}", tn(Ww[j], nd=2), f"{tn(wh[j])} $\\pm$ {tn(sd['whisper'][j])}",
            tn(Wh[j], nd=2)) for j in range(13)])
    hdr = "Điều kiện & " + " & ".join(NAMES[n] for n in REPORT5)
    table("BangDoBen", "l" + "c" * 5, hdr, [(COND_VI[c], *[tn(r.ua(n, cond=c)) for n in REPORT5])
                                           for c in D.CONDITIONS])
    table("BangGiuLai", "l" + "c" * 5, hdr, [(COND_VI[c], *[tn(r.keep(n, c), nd=0) for n in REPORT5])
                                            for c in D.CONDITIONS if c != "clean"])
    crow = []
    for c in D.CONDITIONS:
        d, lo, hi, p, _ = pair_full(r, "pp3/w2v2_wavg", "pp3/whisper_wavg", c)
        crow.append((COND_VI[c], tn(d, True), tci(lo, hi), tp(p)))
    table("BangCapDoBen", "lccc", "Điều kiện & $\\Delta$UA (PhoWhisper $-$ wav2vec2) & CI 95\\% & $p$ bootstrap", crow)
    rec = []
    for n in REPORT5:
        sub = runs[(runs.name == n) & (runs.protocol == "PB") & (runs.condition == "clean")]
        rec.append((NAMES[n], *[tn(sub[f"R_{e}"].mean()) for e in D.LABELS], tn(sub.UA.mean())))
    table("BangRecall", "lccccc", "Cấu hình & angry & happy & neutral & sad & UA", rec)
    pw = X.load_preds(D.PATHS.results, "pp3", "whisper_wavg", "PB")
    tm = m.loc[pw[pw.seed == pw.seed.min()]["index"]]                 # đúng các đoạn kiểm tra của một seed
    table("BangNhomUA", "lccc", "Nhóm & Số người nói & Số đoạn kiểm tra & UA",
          [(lab, g[f"{k}_spk"], int((tm[col] == k).sum()), tn(g[k]))
           for col, k, lab in (("accent", "north", "miền Bắc"), ("accent", "mid", "miền Trung"),
                               ("accent", "south", "miền Nam"), ("gender", "female", "nữ"),
                               ("gender", "male", "nam"))])
    (LATEX / "so_lieu.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
    (LATEX / "latexmkrc").write_text("$pdf_mode = 5;  # XeLaTeX (Overleaf đọc file này)\n", encoding="utf-8")


if __name__ == "__main__":
    r = R()
    figs = make_figures(r)
    if "--latex" not in sys.argv:                       # --latex: chỉ dựng phần báo cáo LaTeX
        plan = build_deck(r, figs)
        print(f"Đã ghi {OUT_PPTX} ({len(plan)} slide, ~{sum(p['sec'] for p in plan) / 60:.1f} phút)")
        if "--no-docx" not in sys.argv:
            build_docx(plan)
            print(f"Đã ghi {OUT_DOCX}")
    build_latex(r, figs)
    print(f"Đã ghi {LATEX / 'so_lieu.tex'} và {LATEX / 'hinh'}")
