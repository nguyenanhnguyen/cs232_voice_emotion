# Đồ án CS232: Nhận diện cảm xúc giọng nói tiếng Việt (ViSEC)

So sánh 3 cách biểu diễn âm thanh cho bài toán phân loại 4 cảm xúc (angry, happy, neutral, sad), chia dữ liệu theo người nói, và đo độ bền khi âm thanh bị nhiễu, nén MP3, hạ tần số lấy mẫu.

## Cấu trúc

```
cs232_doan_SER/
├── run.py                   lệnh duy nhất: prepare | noise | relabel | info | pp1 | pp2 | pp3 | report | archive
├── ser/
│   ├── data.py              TV1 (+ TV3 mục 5): chuẩn bị dữ liệu, chia fold, đọc audio, làm xấu audio, cache, nhiễu, phiếu E0
│   ├── experiment.py        TV2: độ đo, CI bootstrap, vòng lặp thí nghiệm chung, huấn luyện chung, báo cáo
│   ├── pp1_handcrafted.py   TV1: MFCC / eGeMAPS / pitch + SVM
│   ├── pp2_cnn.py           TV2: log-mel + CNN nhỏ
│   └── pp3_pretrained.py    TV3: wav2vec2-base-vi / PhoWhisper / emotion2vec+ (đóng băng) + LogReg / MLP
├── tests/test_pipeline.py   kiểm thử trên dữ liệu tổng hợp (~1 phút, không cần mạng)
├── bao_cao/build.py         dựng slide + kịch bản thuyết trình từ results/ (template: bao_cao/mau_slide.pptx)
├── demo/                    web demo: app.py (server + học mô hình demo), index.html; media/ chứa ảnh chụp, video quay demo
├── requirements.txt
├── dataset/                 dữ liệu VÀO (xem bảng "Dữ liệu nằm ở đâu")
└── results/                 dữ liệu RA, toàn bộ do code sinh
```

Mỗi phương pháp chỉ có 2 hàm: `features()` và `train()`. Chia fold, lặp qua điều kiện, lưu dự đoán, tính độ đo đều nằm ở `experiment.run()`, nên 3 phương pháp luôn được so sánh trên **cùng fold, cùng độ đo**. Mô hình luôn học trên âm thanh sạch, rồi được thử trên từng điều kiện làm xấu.

## Dữ liệu nằm ở đâu

Code chỉ ghi vào các chỗ dưới đây. `python run.py info` in đúng danh sách này kèm dung lượng hiện tại, và đánh dấu **KHÔNG CÒN DÙNG** cho cache không thuộc cấu hình nào nữa (xóa tay được an toàn).

| Đường dẫn | Do đâu tạo | Xóa được không |
|---|---|---|
| `dataset/raw/visec_train.parquet` | tải tay (mục Dữ liệu) | được, sau khi đã `prepare` (cần lại nếu muốn tạo lại wav) |
| `dataset/wav/`, `meta.csv` | `run.py prepare` | được, chạy lại `prepare` |
| `dataset/splits.csv` | `run.py prepare` | **không nên**: quyết định mọi fold; tạo lại cho kết quả y hệt nhưng đừng sửa tay |
| `dataset/noise/demand/*.wav` | `run.py noise` (6 môi trường DEMAND, kênh 1, ~60 MB) | được, tải lại bằng `noise` |
| `dataset/relabel_100.csv` | `run.py relabel`, rồi nhóm điền tay | **không**: là công sức gán nhãn |
| `results/cache/{khối}/{điều kiện}.npz` | tự sinh khi chạy pp1/2/3 | được; chạy lại sẽ trích lại (PP3 cần GPU cho nhanh) |
| `results/preds/`, `runs.csv`, `logs/`, `report.md`, `*.png` | pp1/2/3, `report` | được, nhưng nên `archive` trước |
| `results/archive/<tên>/` | `run.py archive <tên>` | tùy nhóm; mỗi thư mục là một đợt kết quả hoàn chỉnh |
| `bao_cao/mau_slide.pptx` | chép tay (template Canva) | **không**: đầu vào của `bao_cao/build.py` |
| `bao_cao/hinh/`, `CS232_SER_slide.pptx`, `CS232_SER_kich_ban.docx` | `python bao_cao/build.py` | được, dựng lại; sửa tay trong pptx/docx sẽ mất khi dựng lại |
| `bao_cao/latex/main.tex` | viết tay (lời văn báo cáo) | **không** |
| `bao_cao/latex/so_lieu.tex`, `latexmkrc`, `hinh/` | `python bao_cao/build.py` (hoặc `--latex`) | được, dựng lại; biên dịch bằng XeLaTeX (Overleaf: tải cả thư mục `latex/`) |
| `demo/models/`, `demo/samples/` | `python demo/app.py --train` | được, chạy lại `--train` (vài phút) |
| `demo/media/` | nhóm tự lưu ảnh chụp màn hình, video quay demo | tùy nhóm |
| `~/.cache/huggingface/hub/models--*` | lần đầu chạy pp3 | được, tải lại khi cần (ngoài đồ án) |

Nguyên tắc: `dataset/` là đầu vào (không code nào ghi vào đó ngoài `prepare`, `noise`, `relabel`), `results/` là đầu ra. Thư mục tạm khi tải nhiễu tự xóa.

## Cài đặt (Windows, Python 3.13)

Dùng môi trường có sẵn `code\env` (cùng cấp với thư mục đồ án), không cài vào Python toàn cục:

```powershell
cd D:\z_DaiHoc\HK-V\CS232-TTDPT\code
env\Scripts\activate
pip install -r cs232_doan_SER\requirements.txt
cd cs232_doan_SER
# GPU NVIDIA: requirements cài torch bản CPU; thay bằng bản CUDA cùng phiên bản (~2 GB), vd. driver >= CUDA 13.4:
#   pip install --no-deps --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu134
# Chỉ khi chạy emotion2vec+ (pp3 e2v_*):
#   pip install funasr modelscope
```

Máy khác chưa có `env` thì tạo bằng `python -m venv env` ở cùng chỗ rồi làm như trên.

Kiểm thử: `python -m pytest -q` (phải qua hết trước khi chạy thật).

## Dữ liệu

1. Tải `data/train-00000-of-00001.parquet` (367 MB) từ https://huggingface.co/datasets/Dennis290/ViSEC, đổi tên thành `dataset/raw/visec_train.parquet`.
2. `python run.py prepare` → xuất 5.280 file wav, `meta.csv`, `splits.csv`.
3. `python run.py noise` → nhiễu môi trường DEMAND cho các điều kiện `env*`.
4. `python run.py info` → thống kê, tự kiểm tra cách chia, liệt kê nơi chứa dữ liệu.

Trích dẫn bắt buộc: Pham Viet Thanh et al., *A Robust Pitch-Fusion Model for Speech Emotion Recognition in Tonal Languages*, ICASSP 2024, doi 10.1109/ICASSP48485.2024.10448373 (dữ liệu CC BY 4.0). Nhiễu: J. Thiemann, N. Ito, E. Vincent, *The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)*, 2013 (CC BY-SA 3.0).

## Quy ước chung (không ai được tự đổi)

| Hạng mục | Quy ước |
|---|---|
| Nhãn | `LABELS = ["angry", "happy", "neutral", "sad"]` → id 0–3 |
| Giao thức | **PB** theo người nói, người 0 (42% dữ liệu) luôn ở train (**chính**); **PC** như PB nhưng bỏ người 0, cùng tập test với PB; **PA** ngẫu nhiên phân tầng; **PN** ngẫu nhiên "ngây thơ", không xử lý bản trùng (chỉ để đo mức thổi phồng) |
| Fold | 5 fold × seed 0, 1, 2. Validation lấy ~20% **người nói** của phần train (PA, PN: ~20% số đoạn) |
| Bản trùng | ViSEC có 555 đoạn trùng y hệt (md5), gom thành 277 nhóm, phần lớn là `happy`. Ở PA/PB/PC bản trùng luôn nằm **cùng fold**; 2 người nói chung 1 bản trùng bị gộp thành 1 nhóm người nói; 3 nhóm trùng khác nhãn (6 đoạn) bị loại |
| Điều kiện | `clean`; `snr20..snr0` nhiễu trắng; `env20..env0` nhiễu môi trường DEMAND; `mp3_64/32/16`; `sr8k/4k`. Nhóm tắt: `all, noise, env, mp3, sr` |
| Độ đo chính | UA (trung bình recall 4 lớp), mốc đoán bừa 25%; kèm WA, macro-F1, CI 95% bootstrap theo người nói |
| Cấm | chọn tham số trên test; chuẩn hóa bằng thống kê của test (mọi scaler học trên train) |

## Chạy thí nghiệm

Mỗi lệnh pp1/pp2/pp3 tự ghi log vào `results/logs/`, tự cập nhật `report.md`, và (Windows) giữ máy không ngủ khi đang chạy. Chạy thử nhanh (kết quả mang nhãn `pp1_limit500`, không lẫn kết quả thật):

```powershell
python run.py pp1 --config mfcc --seeds 0 --folds 0 --limit 500
```

| Thí nghiệm | Lệnh |
|---|---|
| E0 dữ liệu, nhãn | `python run.py info` (thống kê, bản trùng). `python run.py relabel` → nghe 100 đoạn, điền `emotion_moi` → report tự thêm mục 6 (độ đồng thuận, Cohen κ) |
| E1 đặc trưng thủ công / log-mel | `python run.py pp1 --config mfcc` · `--config egemaps` · `python run.py pp2 --config logmel` (đối chứng: `logmel_specaug`, `logmel_wide`) |
| E2 học sẵn, UA theo lớp | `0..12 \| % { python run.py pp3 --config w2v2_L$_ }` rồi `python run.py pp3 --config w2v2_wavg`; tương tự `whisper_*`, `e2v_lr`, `e2v_zeroshot` |
| E3 cách chia | thêm `--protocol PA PB PC PN` vào lệnh của cấu hình tốt nhất mỗi phương pháp |
| E4 pitch | `python run.py pp1 --config mfcc+pitch` và `--config egemaps+pitch` (report tự so cặp) |
| E5–E7 độ bền | thêm `--conditions all` (hoặc `noise`, `env`, `mp3`, `sr`) |
| Tổng hợp | `python run.py report` → `results/report.md` |
| Lưu một đợt | `python run.py archive v2 --note "..."` → `results/archive/v2/` (không chép cache) |
| Demo web | `python demo/app.py --train` (một lần) rồi `python demo/app.py` → http://127.0.0.1:8000 |
| Slide + kịch bản | `python bao_cao/build.py` (cần `pip install python-pptx python-docx`; sửa tên nhóm ở `MEMBERS`) |

Danh sách cấu hình: `python run.py info`. Đặc trưng được cache, nên chạy lại hay đổi bộ phân loại không phải trích lại. Ngắt giữa chừng thì phần đã trích vẫn được giữ.

## Ghi chú

- **Thời gian (RTX 2050):** PP3 trích embedding wav2vec2 ~4 phút/điều kiện, PhoWhisper ~20 phút/điều kiện (luôn đệm tới 30 s); PP2 ~4–5 phút/fold. Không có GPU thì PP3 chậm hơn 5–10 lần. pYIN (pitch) và MP3 (ffmpeg 2 lần/đoạn) là phần CPU chậm nhất.
- **Tham số PP2** (40 epoch, patience 10, lr cosine) được cố định sau khi thấy UA val dao động mạnh giữa các epoch; `logmel_wide` là đối chứng dung lượng mô hình, không dùng để chọn.
- **Giấy phép mô hình:** wav2vec2-base-vi CC BY-NC 4.0 (chỉ phi thương mại), PhoWhisper BSD-3, emotion2vec+ xem model card. Ghi nguồn trong slide.
- **Thêm cấu hình mới:** thêm 1 dòng vào `CONFIGS` của phương pháp. Thêm phương pháp mới: tạo file có `CONFIGS`, `CACHE_BLOCKS`, `features()`, `train()` và khai báo trong `METHODS` của `run.py`.
