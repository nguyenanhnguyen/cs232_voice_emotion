"""Lệnh duy nhất của đồ án. Chạy trong thư mục cs232_doan_SER:

  python run.py prepare                         # parquet -> dataset/wav, meta.csv, splits.csv
  python run.py noise                           # tải nhiễu DEMAND -> dataset/noise/demand/ (cho env*)
  python run.py relabel                         # tạo phiếu gán nhãn lại dataset/relabel_100.csv (E0)
  python run.py info                            # dữ liệu, cấu hình, MỌI nơi chứa dữ liệu sinh ra + dung lượng
  python run.py pp1 --config mfcc               # P-B, 3 seed, 5 fold, âm thanh sạch
  python run.py pp1 --config mfcc+pitch --protocol PA PB PC PN
  python run.py pp2 --config logmel --conditions all       # sạch + mọi điều kiện làm xấu
  python run.py pp3 --config w2v2_wavg --conditions noise env mp3 sr
  python run.py pp1 --config mfcc --seeds 0 --folds 0 --limit 500   # chạy thử nhanh (nhãn pp1_limit500)
  python run.py report                          # results/report.md + hình
  python run.py archive v1                      # chụp lại kết quả hiện tại -> results/archive/v1/
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
import time
from pathlib import Path

from ser import data as D

METHODS = {"pp1": "ser.pp1_handcrafted", "pp2": "ser.pp2_cnn", "pp3": "ser.pp3_pretrained"}
GROUPS = {"all": D.CONDITIONS,
          "noise": ("snr20", "snr10", "snr5", "snr0"),
          "env": ("env20", "env10", "env5", "env0"),
          "mp3": ("mp3_64", "mp3_32", "mp3_16"),
          "sr": ("sr8k", "sr4k")}


def expand_conditions(items) -> tuple[str, ...]:
    out = ["clean"]                       # luôn có âm thanh sạch để tính mức suy giảm
    for it in items:
        for c in GROUPS.get(it, (it,)):
            if c not in D.CONDITIONS:
                raise SystemExit(f"Điều kiện lạ: {c}. Hợp lệ: {', '.join(D.CONDITIONS)} hoặc {', '.join(GROUPS)}")
            if c not in out:
                out.append(c)
    return tuple(out)


# --------------------------------------------------------------------------- nơi chứa dữ liệu
def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else 0


def _mb(n: int) -> str:
    return f"{n / 2**20:8.1f} MB"


def storage() -> None:
    """Liệt kê mọi nơi đồ án ghi dữ liệu. Dòng có 'KHÔNG CÒN DÙNG' là xóa được an toàn."""
    P = D.PATHS
    print("\nNơi chứa dữ liệu (ngoài các nơi này, code không ghi file nào khác):")
    rows = [(P.raw_parquet, "tải tay; nguồn để `prepare` tạo wav, xóa được nếu đã có wav"),
            (P.wav, "`prepare`; xóa thì chạy lại prepare"),
            (P.meta, "`prepare`"), (P.splits, "`prepare`; quyết định mọi fold, đừng sửa tay"),
            (P.noise, "`noise`; cần cho điều kiện env*"),
            (P.relabel, "`relabel`; nhóm điền tay, KHÔNG xóa"),
            (P.cache, "đặc trưng đã trích; xóa được, chạy lại sẽ trích lại (chậm)"),
            (P.results / "preds", "dự đoán từng đoạn của lần chạy hiện tại"),
            (P.results / "runs.csv", "điểm từng lần chạy"),
            (P.results / "logs", "log từng lệnh pp1/pp2/pp3"),
            (P.results / "archive", "`archive`: ảnh chụp kết quả các đợt trước"),
            (D.ROOT / "bao_cao" / "mau_slide.pptx", "template slide (chép tay); KHÔNG xóa"),
            (D.ROOT / "bao_cao" / "hinh", "`bao_cao/build.py`: hình minh họa cho slide; xóa được, dựng lại"),
            (D.ROOT / "bao_cao" / "CS232_SER_slide.pptx", "`bao_cao/build.py`; sửa tay sẽ mất khi dựng lại"),
            (D.ROOT / "bao_cao" / "CS232_SER_kich_ban.docx", "`bao_cao/build.py`: kịch bản thuyết trình"),
            (D.ROOT / "bao_cao" / "latex" / "main.tex", "báo cáo LaTeX, viết tay; KHÔNG xóa"),
            (D.ROOT / "bao_cao" / "latex" / "hinh", "`bao_cao/build.py`: hình + so_lieu.tex của báo cáo; dựng lại được")]
    for path, note in rows:
        state = _mb(_size(path)) if path.exists() else "     (chưa có)"
        print(f"  {state}  {path.relative_to(D.ROOT) if path.is_relative_to(D.ROOT) else path}  — {note}")
    known = {b: m for m, mod in METHODS.items() for b in importlib.import_module(mod).CACHE_BLOCKS}
    if P.cache.exists():
        for block in sorted(p for p in P.cache.iterdir() if p.is_dir()):
            conds = sorted(f.name.removesuffix(".npz") for f in block.glob("*.npz"))
            stale = [c for c in conds if c not in D.CONDITIONS]
            flag = "  KHÔNG CÒN DÙNG" if block.name not in known else (f"  KHÔNG CÒN DÙNG: {stale}" if stale else "")
            print(f"     {_mb(_size(block))}  cache/{block.name}: {len(conds)} điều kiện{flag}")
        for f in P.cache.rglob("*.tmp.npz"):
            print(f"     {_mb(_size(f))}  {f.relative_to(P.results)}  KHÔNG CÒN DÙNG (file dở do bị ngắt)")
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        pp3 = importlib.import_module(METHODS["pp3"])
        for rid in pp3.HF_IDS.values():
            path = Path(HF_HUB_CACHE) / f"models--{rid.replace('/', '--')}"
            if path.exists():
                print(f"  {_mb(_size(path))}  {path}  — trọng số mô hình PP3 (ngoài đồ án, dùng chung HF)")
    except ImportError:
        pass


def cmd_info(_):
    import torch
    print(f"Dữ liệu: {D.PATHS.data}")
    print(f"  parquet: {'có' if D.PATHS.raw_parquet.exists() else 'CHƯA có'} | "
          f"wav: {len(list(D.PATHS.wav.glob('*.wav'))) if D.PATHS.wav.exists() else 0} file | "
          f"nhiễu môi trường: {len(D._noise_files())} file (0 => chưa chạy được env*)")
    if D.PATHS.meta.exists():
        print(D.describe(D.load_meta()))
        for p in D.PROTOCOLS:
            for s in D.SEEDS:
                D.check_splits(p, s)
        print("  splits.csv: đã kiểm tra; P-A/B/C không tách bản trùng, P-B/C không trùng người nói")
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'không có (chạy CPU)'}")
    for m, path in METHODS.items():
        print(f"{m} cấu hình: {', '.join(importlib.import_module(path).CONFIGS)}")
    storage()


def cmd_archive(args):
    """Chép mọi thứ trong results/ TRỪ cache/ và archive/ sang results/archive/<tên>/."""
    src = D.PATHS.results
    dst = src / "archive" / args.name
    if dst.exists():
        raise SystemExit(f"{dst} đã có, chọn tên khác")
    items = [p for p in src.iterdir() if p.name not in ("cache", "archive")]
    if not items:
        raise SystemExit("results/ chưa có kết quả nào để lưu")
    dst.mkdir(parents=True)
    for p in items:
        (shutil.copytree if p.is_dir() else shutil.copy2)(p, dst / p.name)
    (dst / "GHI_CHU.txt").write_text(f"Ảnh chụp results/ lúc {time.strftime('%Y-%m-%d %H:%M')}.\n"
                                     f"{args.note or ''}\n", encoding="utf-8")
    print(f"Đã lưu {len(items)} mục ({_mb(_size(dst)).strip()}) vào {dst}")


# --------------------------------------------------------------------------- log tự động
class _Tee:
    def __init__(self, stream, fh):
        self.stream, self.fh = stream, fh

    def write(self, s):
        self.stream.write(s)
        self.fh.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()
        self.fh.flush()

    def __getattr__(self, name):                       # isatty, encoding, fileno... lấy từ luồng gốc
        return getattr(self.stream, name)


def _start_log(args) -> Path:
    tag = "_".join([args.cmd, args.config.replace("+", "-"), *args.protocol, *args.conditions])
    path = D.PATHS.results / "logs" / f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "w", encoding="utf-8", buffering=1)
    fh.write(f"$ python run.py {' '.join(sys.argv[1:])}\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, fh), _Tee(sys.stderr, fh)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("prepare", help="xuất wav + meta.csv + splits.csv từ parquet")
    sp.add_argument("--parquet", help="mặc định dataset/raw/visec_train.parquet")
    sp.add_argument("--overwrite", action="store_true")
    sub.add_parser("noise", help="tải nhiễu môi trường DEMAND cho env*")
    sub.add_parser("relabel", help="tạo phiếu gán nhãn lại 100 đoạn (E0)")
    sub.add_parser("info", help="trạng thái dữ liệu, cấu hình, nơi chứa dữ liệu")
    sp = sub.add_parser("report", help="tổng hợp kết quả")
    sp.add_argument("--out", help="thư mục kết quả (mặc định results/)")
    sp = sub.add_parser("archive", help="lưu ảnh chụp results/ (trừ cache) vào results/archive/<tên>")
    sp.add_argument("name")
    sp.add_argument("--note", help="ghi chú ngắn về đợt kết quả này")
    for m in METHODS:
        sp = sub.add_parser(m, help=f"chạy {m}")
        sp.add_argument("--config", required=True)
        sp.add_argument("--protocol", nargs="+", default=["PB"], choices=D.PROTOCOLS)
        sp.add_argument("--seeds", nargs="+", type=int, default=list(D.SEEDS))
        sp.add_argument("--folds", nargs="+", type=int, default=list(range(D.N_FOLDS)))
        sp.add_argument("--conditions", nargs="+", default=["clean"],
                        help=f"tên điều kiện hoặc nhóm: {', '.join(GROUPS)}")
        sp.add_argument("--limit", type=int, help="chỉ dùng N đoạn cố định (chạy thử), kết quả mang nhãn {pp}_limitN")
        sp.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                        help="số tiến trình trích đặc trưng (PP1, PP2)")
    args = ap.parse_args(argv)

    if args.cmd == "prepare":
        D.prepare(args.parquet, overwrite=args.overwrite)
    elif args.cmd == "noise":
        D.fetch_noise()
    elif args.cmd == "relabel":
        print(f"Đã tạo {D.relabel_sheet()}: nghe từng file, điền emotion_moi "
              f"({'/'.join(D.LABELS)}), rồi chạy report")
    elif args.cmd == "info":
        cmd_info(args)
    elif args.cmd == "archive":
        cmd_archive(args)
    elif args.cmd == "report":
        from ser import experiment as X
        X.report(args.out)
    else:
        from ser import experiment as X
        module = importlib.import_module(METHODS[args.cmd])
        if args.config not in module.CONFIGS:
            raise SystemExit(f"Cấu hình lạ '{args.config}'. Có: {', '.join(module.CONFIGS)}")
        if os.name == "nt":   # Windows: không cho máy tự ngủ khi đang chạy (tự hết khi tiến trình kết thúc)
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        log = _start_log(args)
        # chạy thử với --limit vẫn ghi vào results/ nhưng mang nhãn riêng (vd. pp1_limit500)
        method = f"{args.cmd}_limit{args.limit}" if args.limit else args.cmd
        X.run(module, method, args.config, protocols=args.protocol, seeds=args.seeds, folds=args.folds,
              conditions=expand_conditions(args.conditions), limit=args.limit, n_jobs=args.jobs)
        try:
            X.report()
        except Exception as e:      # tiến trình khác có thể đang ghi runs.csv; kết quả đã lưu, chỉ báo cáo lỗi
            print(f"(bỏ qua report: {e}; chạy lại `python run.py report` sau)")
        print(f"Log: {log}")


if __name__ == "__main__":
    main()
