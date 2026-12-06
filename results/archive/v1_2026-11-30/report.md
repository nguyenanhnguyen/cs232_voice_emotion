# Báo cáo kết quả (tự sinh từ runs.csv, đừng sửa tay)

Đơn vị %. Mốc đoán bừa: UA 25. `UA ± std (số seed)`; CI 95% bootstrap theo người nói (trung bình qua seed).

## 1. Âm thanh sạch (E1, E2, E4)

| name | protocol | UA ± std (n) | CI 95% | WA | F1 |
|---|---|---|---|---|---|
| pp3/whisper_wavg | PA | 71.5 ± 0.2 (3) | [64.1, 75.4] | 71.6 | 71.4 |
| pp3/w2v2_wavg | PA | 68.1 ± 0.6 (3) | [63.0, 70.2] | 68.3 | 67.9 |
| pp1/egemaps | PA | 56.4 ± 0.2 (3) | [50.3, 58.3] | 57.0 | 56.2 |
| pp1/mfcc | PA | 56.3 ± 0.2 (3) | [49.8, 58.4] | 56.9 | 55.8 |
| pp2/logmel | PA | 53.7 ± 1.1 (3) | [47.5, 55.8] | 53.8 | 52.8 |
| pp3/whisper_wavg | PB | 62.3 ± 0.8 (3) | [59.4, 65.0] | 60.7 | 61.5 |
| pp3/w2v2_wavg | PB | 60.5 ± 1.3 (3) | [57.9, 63.2] | 59.2 | 60.0 |
| pp1/mfcc | PB | 44.2 ± 0.3 (3) | [41.4, 46.5] | 43.7 | 42.9 |
| pp1/mfcc+pitch | PB | 44.1 ± 0.1 (3) | [41.2, 46.7] | 43.7 | 42.9 |
| pp1/egemaps | PB | 43.7 ± 0.8 (3) | [40.6, 46.9] | 44.1 | 43.1 |
| pp1/egemaps+pitch | PB | 43.7 ± 0.5 (3) | [40.0, 47.4] | 44.0 | 43.0 |
| pp2/logmel | PB | 39.8 ± 1.3 (3) | [35.8, 43.6] | 40.7 | 39.4 |
| pp2/logmel_specaug | PB | 39.1 ± 0.9 (3) | [34.6, 43.4] | 40.6 | 38.1 |
| pp1/pitch | PB | 33.4 ± 0.2 (3) | [30.2, 36.7] | 35.9 | 29.2 |
| pp3/whisper_wavg | PC | 63.4 ± 0.9 (3) | [60.3, 66.5] | 62.0 | 62.7 |
| pp3/w2v2_wavg | PC | 62.0 ± 0.2 (3) | [59.6, 64.3] | 60.6 | 61.0 |
| pp1/mfcc | PC | 45.2 ± 0.4 (3) | [41.7, 48.6] | 44.9 | 43.5 |
| pp1/egemaps | PC | 43.7 ± 0.1 (3) | [40.5, 46.6] | 43.6 | 42.6 |
| pp2/logmel | PC | 40.9 ± 1.4 (3) | [36.2, 45.3] | 40.8 | 39.6 |

### UA theo lớp (E2, P-B, LogReg trên từng lớp)

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp3/w2v2 | 48.7 | 54.2 | 55.6 | 56.0 | 57.9 | 58.7 | 59.0 | 59.1 | 59.2 | 59.8 | 59.9 | 55.1 | 53.0 |
| pp3/whisper | 47.9 | 53.4 | 55.3 | 56.4 | 57.8 | 60.0 | 61.9 | 61.9 | 61.5 | 61.8 | 61.0 | 60.6 | 60.7 |

## 2. Ảnh hưởng của cách chia (E3)

PA − PB > 0: điểm bị thổi phồng khi người nói xuất hiện ở cả train và test.

| name | PA | PB | PC | PA − PB | PC − PB |
|---|---|---|---|---|---|
| pp1/egemaps | 56.4 | 43.7 | 43.7 | 12.7 | 0.0 |
| pp1/mfcc | 56.3 | 44.2 | 45.2 | 12.1 | 1.1 |
| pp2/logmel | 53.7 | 39.8 | 40.9 | 13.9 | 1.1 |
| pp3/w2v2_wavg | 68.1 | 60.5 | 62.0 | 7.6 | 1.4 |
| pp3/whisper_wavg | 71.5 | 62.3 | 63.4 | 9.2 | 1.1 |

## 3. Độ bền trên P-B (E5–E7)

UA tuyệt đối:

| name | clean | snr20 | snr10 | snr5 | snr0 | mp3_64 | mp3_32 | mp3_16 | sr8k | sr4k |
|---|---|---|---|---|---|---|---|---|---|---|
| pp1/egemaps | 43.7 | 40.1 | 35.0 | 32.2 | 30.9 | 43.6 | 43.1 | 40.4 | 38.5 | 32.8 |
| pp1/mfcc | 44.2 | 38.6 | 34.4 | 30.8 | 28.2 | 41.7 | 40.4 | 30.7 | 37.3 | 33.6 |
| pp2/logmel | 39.8 | 34.8 | 32.3 | 31.4 | 31.1 | 38.6 | 37.7 | 34.9 | 36.8 | 30.5 |
| pp3/w2v2_wavg | 60.5 | 56.4 | 54.4 | 53.0 | 49.8 | 60.3 | 60.4 | 58.9 | 57.8 | 54.2 |
| pp3/whisper_wavg | 62.3 | 59.1 | 56.0 | 53.0 | 50.2 | 61.6 | 61.2 | 56.1 | 58.0 | 52.5 |

Phần trên mức ngẫu nhiên còn giữ được = (UA − 25) / (UA_sạch − 25), %:

| name | snr20 | snr10 | snr5 | snr0 | mp3_64 | mp3_32 | mp3_16 | sr8k | sr4k |
|---|---|---|---|---|---|---|---|---|---|
| pp1/egemaps | 80.9 | 53.5 | 38.7 | 31.8 | 99.5 | 96.9 | 82.5 | 72.1 | 41.8 |
| pp1/mfcc | 70.9 | 48.8 | 30.3 | 16.6 | 87.0 | 80.1 | 29.9 | 64.4 | 45.0 |
| pp2/logmel | 65.7 | 49.2 | 43.1 | 41.3 | 91.6 | 85.4 | 66.8 | 79.8 | 37.2 |
| pp3/w2v2_wavg | 88.4 | 82.6 | 78.7 | 69.7 | 99.4 | 99.6 | 95.5 | 92.2 | 82.0 |
| pp3/whisper_wavg | 91.5 | 83.1 | 75.0 | 67.4 | 98.0 | 97.0 | 83.3 | 88.4 | 73.6 |

![độ bền](robustness.png)

## 4. So sánh cặp trên cùng đoạn test (P-B, sạch, gộp seed)

CI không chứa 0 => khác biệt có ý nghĩa.

| A | B | UA(B) − UA(A) | CI lo | CI hi | p bootstrap | p McNemar |
|---|---|---|---|---|---|---|
| pp1/mfcc | pp1/mfcc+pitch | -0.0 | -0.8 | 0.7 | 0.952 | 0.9379 |
| pp1/egemaps | pp1/egemaps+pitch | -0.0 | -1.3 | 1.2 | 0.990 | 0.7189 |
| pp1/mfcc | pp2/logmel | -4.3 | -7.3 | -1.2 | 0.008 | 0.0000 |
| pp1/mfcc | pp3/whisper_wavg | 18.1 | 15.7 | 20.8 | 0.000 | 0.0000 |
| pp2/logmel | pp3/whisper_wavg | 22.5 | 19.4 | 25.5 | 0.000 | 0.0000 |

## 5. Phân tích lỗi: pp3/whisper_wavg (P-B, sạch, gộp seed)

![ma trận nhầm lẫn](confusion.png)

Nhóm ít người nói thì UA dao động mạnh, đọc thận trọng.

| nhóm | số đoạn/seed | số người | UA |
|---|---|---|---|
| accent=mid | 326 | 22 | 56.8 |
| accent=north | 1332 | 57 | 61.7 |
| accent=south | 1399 | 73 | 62.2 |
| gender=female | 1458 | 72 | 62.5 |
| gender=male | 1599 | 76 | 61.0 |
