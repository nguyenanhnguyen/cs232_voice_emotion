# Báo cáo kết quả (tự sinh từ runs.csv, đừng sửa tay)

Đơn vị %. Mốc đoán bừa: UA 25. `UA ± std (số seed)`; CI 95% bootstrap theo người nói (trung bình qua seed). Giao thức: PA ngẫu nhiên (bản trùng chung fold), PB theo người nói (chính), PC = PB bỏ người nói 0, PN ngẫu nhiên không xử lý bản trùng.

## 1. Âm thanh sạch (E1, E2, E4)

| name | protocol | UA ± std (n) | CI 95% | WA | F1 |
|---|---|---|---|---|---|
| pp3/whisper_wavg | PA | 71.5 ± 0.2 (3) | [64.1, 75.4] | 71.6 | 71.4 |
| pp3/w2v2_wavg | PA | 68.1 ± 0.6 (3) | [63.0, 70.2] | 68.3 | 67.9 |
| pp1/egemaps | PA | 56.4 ± 0.2 (3) | [50.3, 58.3] | 57.0 | 56.2 |
| pp1/mfcc | PA | 56.3 ± 0.2 (3) | [49.8, 58.4] | 56.9 | 55.8 |
| pp2/logmel | PA | 53.7 ± 1.1 (3) | [47.5, 55.8] | 53.8 | 52.8 |
| pp3/whisper_wavg | PB | 62.4 ± 0.6 (3) | [59.7, 65.1] | 60.8 | 61.6 |
| pp3/w2v2_wavg | PB | 60.7 ± 1.2 (3) | [58.1, 63.3] | 59.4 | 60.2 |
| pp1/mfcc | PB | 44.2 ± 0.3 (3) | [41.4, 46.5] | 43.7 | 42.9 |
| pp1/mfcc+pitch | PB | 44.1 ± 0.1 (3) | [41.2, 46.7] | 43.7 | 42.9 |
| pp1/egemaps | PB | 43.7 ± 0.8 (3) | [40.6, 46.9] | 44.1 | 43.1 |
| pp1/egemaps+pitch | PB | 43.7 ± 0.5 (3) | [40.0, 47.4] | 44.0 | 43.0 |
| pp2/logmel_wide | PB | 40.7 ± 1.2 (3) | [36.3, 45.0] | 41.6 | 39.6 |
| pp2/logmel | PB | 39.6 ± 1.3 (3) | [35.4, 43.4] | 40.6 | 39.3 |
| pp2/logmel_specaug | PB | 39.1 ± 0.9 (3) | [34.6, 43.4] | 40.6 | 38.1 |
| pp1/pitch | PB | 33.4 ± 0.2 (3) | [30.2, 36.7] | 35.9 | 29.2 |
| pp3/whisper_wavg | PC | 63.4 ± 0.9 (3) | [60.3, 66.5] | 62.0 | 62.7 |
| pp3/w2v2_wavg | PC | 62.0 ± 0.2 (3) | [59.6, 64.3] | 60.6 | 61.0 |
| pp1/mfcc | PC | 45.2 ± 0.4 (3) | [41.7, 48.6] | 44.9 | 43.5 |
| pp1/egemaps | PC | 43.7 ± 0.1 (3) | [40.5, 46.6] | 43.6 | 42.6 |
| pp2/logmel | PC | 40.9 ± 1.4 (3) | [36.2, 45.3] | 40.8 | 39.6 |
| pp3/whisper_wavg | PN | 73.8 ± 1.0 (3) | [67.8, 76.5] | 73.8 | 73.8 |
| pp3/w2v2_wavg | PN | 70.5 ± 0.7 (3) | [67.7, 71.5] | 70.6 | 70.4 |
| pp1/mfcc | PN | 59.7 ± 0.5 (3) | [56.4, 61.4] | 60.2 | 59.7 |
| pp1/egemaps | PN | 59.6 ± 0.3 (3) | [55.4, 61.0] | 59.9 | 59.5 |
| pp2/logmel | PN | 54.7 ± 0.7 (3) | [47.9, 56.9] | 54.9 | 54.1 |

### UA theo lớp (E2, P-B, LogReg trên từng lớp, trung bình 3 seed)

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp3/w2v2 | 48.6 | 53.6 | 55.6 | 56.4 | 57.9 | 58.9 | 59.1 | 58.4 | 58.4 | 59.8 | 59.6 | 54.4 | 52.8 |
| pp3/whisper | 47.6 | 52.4 | 55.1 | 56.3 | 57.7 | 59.7 | 61.5 | 61.8 | 61.5 | 62.0 | 61.1 | 60.9 | 60.0 |

Độ lệch chuẩn giữa các seed:

| model | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 | L10 | L11 | L12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp3/w2v2 | 0.1 | 0.6 | 0.0 | 0.3 | 0.3 | 0.3 | 0.2 | 0.7 | 0.7 | 0.1 | 0.6 | 0.6 | 0.4 |
| pp3/whisper | 0.2 | 0.9 | 0.2 | 0.2 | 0.8 | 0.6 | 0.3 | 0.1 | 0.5 | 0.2 | 0.1 | 0.2 | 0.8 |

## 2. Ảnh hưởng của cách chia (E3)

PA − PB > 0: điểm bị thổi phồng khi người nói xuất hiện ở cả train và test. PN − PA > 0: thổi phồng thêm do bản trùng hệt nhau nằm ở cả train và test.

| name | PA | PB | PC | PN | PA − PB | PC − PB | PN − PA |
|---|---|---|---|---|---|---|---|
| pp1/egemaps | 56.4 | 43.7 | 43.7 | 59.6 | 12.7 | 0.0 | 3.2 |
| pp1/mfcc | 56.3 | 44.2 | 45.2 | 59.7 | 12.1 | 1.1 | 3.5 |
| pp2/logmel | 53.7 | 39.6 | 40.9 | 54.7 | 14.1 | 1.3 | 0.9 |
| pp3/w2v2_wavg | 68.1 | 60.7 | 62.0 | 70.5 | 7.4 | 1.3 | 2.4 |
| pp3/whisper_wavg | 71.5 | 62.4 | 63.4 | 73.8 | 9.1 | 1.0 | 2.3 |

## 3. Độ bền trên P-B (E5–E7)

UA tuyệt đối:

| name | clean | snr20 | snr10 | snr5 | snr0 | env20 | env10 | env5 | env0 | mp3_64 | mp3_32 | mp3_16 | sr8k | sr4k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp1/egemaps | 43.7 | 40.1 | 35.0 | 32.2 | 30.9 | 41.0 | 38.1 | 35.9 | 33.5 | 43.6 | 43.1 | 40.4 | 38.5 | 32.8 |
| pp1/mfcc | 44.2 | 38.6 | 34.4 | 30.8 | 28.2 | 41.3 | 37.8 | 36.1 | 35.1 | 41.7 | 40.4 | 30.7 | 37.3 | 33.6 |
| pp2/logmel | 39.6 | 34.5 | 32.0 | 31.7 | 32.4 | 38.8 | 36.8 | 34.8 | 33.3 | 38.9 | 37.8 | 35.6 | 36.8 | 30.5 |
| pp3/w2v2_wavg | 60.7 | 56.5 | 54.4 | 52.9 | 49.7 | 60.0 | 58.5 | 56.1 | 53.5 | 60.4 | 60.5 | 59.1 | 57.8 | 54.3 |
| pp3/whisper_wavg | 62.4 | 59.3 | 55.9 | 53.0 | 50.0 | 61.9 | 60.9 | 58.6 | 56.4 | 61.6 | 61.3 | 56.2 | 58.2 | 52.4 |

Phần trên mức ngẫu nhiên còn giữ được = (UA − 25) / (UA_sạch − 25), %:

| name | snr20 | snr10 | snr5 | snr0 | env20 | env10 | env5 | env0 | mp3_64 | mp3_32 | mp3_16 | sr8k | sr4k |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp1/egemaps | 80.9 | 53.5 | 38.7 | 31.8 | 85.7 | 70.3 | 58.5 | 45.4 | 99.5 | 96.9 | 82.5 | 72.1 | 41.8 |
| pp1/mfcc | 70.9 | 48.8 | 30.3 | 16.6 | 85.3 | 66.6 | 57.7 | 52.5 | 87.0 | 80.1 | 29.9 | 64.4 | 45.0 |
| pp2/logmel | 65.3 | 48.3 | 45.8 | 50.5 | 94.7 | 80.8 | 67.4 | 56.7 | 95.3 | 87.7 | 72.9 | 80.8 | 37.8 |
| pp3/w2v2_wavg | 88.2 | 82.2 | 78.1 | 69.2 | 98.1 | 93.8 | 87.1 | 79.9 | 99.2 | 99.4 | 95.5 | 91.9 | 82.0 |
| pp3/whisper_wavg | 91.6 | 82.7 | 74.8 | 66.8 | 98.5 | 95.9 | 89.7 | 84.0 | 97.8 | 96.8 | 83.2 | 88.7 | 73.3 |

![độ bền](robustness.png)

## 4. So sánh cặp trên cùng đoạn test (P-B, gộp seed)

Kết luận theo CI bootstrap theo người nói: CI không chứa 0 => khác biệt có ý nghĩa. McNemar coi từng đoạn là độc lập (bỏ qua việc cùng người nói) nên p thường nhỏ hơn, chỉ để tham khảo. Đại diện mỗi phương pháp = cấu hình UA cao nhất, không tính các biến thể ablation.

| A | B | điều kiện | UA(B) − UA(A) | CI lo | CI hi | p bootstrap | p McNemar |
|---|---|---|---|---|---|---|---|
| pp1/mfcc | pp1/mfcc+pitch | clean | -0.0 | -0.8 | 0.7 | 0.952 | 0.9379 |
| pp1/egemaps | pp1/egemaps+pitch | clean | -0.0 | -1.3 | 1.2 | 0.990 | 0.7189 |
| pp2/logmel | pp2/logmel_specaug | clean | -0.4 | -2.3 | 1.4 | 0.730 | 0.9785 |
| pp2/logmel | pp2/logmel_wide | clean | 1.1 | -1.0 | 3.3 | 0.262 | 0.0412 |
| pp3/w2v2_wavg | pp3/whisper_wavg | clean | 1.7 | -0.2 | 3.7 | 0.072 | 0.0086 |
| pp3/w2v2_wavg | pp3/whisper_wavg | snr20 | 2.8 | 0.6 | 5.1 | 0.008 | 0.0000 |
| pp3/w2v2_wavg | pp3/whisper_wavg | snr10 | 1.6 | -0.7 | 4.1 | 0.164 | 0.0005 |
| pp3/w2v2_wavg | pp3/whisper_wavg | snr5 | 0.1 | -3.2 | 3.4 | 0.904 | 0.0479 |
| pp3/w2v2_wavg | pp3/whisper_wavg | snr0 | 0.3 | -3.7 | 4.4 | 0.810 | 0.0077 |
| pp3/w2v2_wavg | pp3/whisper_wavg | env20 | 1.8 | -0.2 | 4.0 | 0.090 | 0.0220 |
| pp3/w2v2_wavg | pp3/whisper_wavg | env10 | 2.4 | 0.6 | 4.7 | 0.010 | 0.0005 |
| pp3/w2v2_wavg | pp3/whisper_wavg | env5 | 2.5 | 0.8 | 4.6 | 0.004 | 0.0002 |
| pp3/w2v2_wavg | pp3/whisper_wavg | env0 | 2.9 | 0.8 | 5.3 | 0.006 | 0.0000 |
| pp3/w2v2_wavg | pp3/whisper_wavg | mp3_64 | 1.2 | -0.6 | 3.1 | 0.166 | 0.0381 |
| pp3/w2v2_wavg | pp3/whisper_wavg | mp3_32 | 0.7 | -1.0 | 2.7 | 0.354 | 0.0287 |
| pp3/w2v2_wavg | pp3/whisper_wavg | mp3_16 | -2.9 | -5.1 | -0.8 | 0.002 | 0.1320 |
| pp3/w2v2_wavg | pp3/whisper_wavg | sr8k | 0.4 | -1.4 | 2.1 | 0.682 | 0.9700 |
| pp3/w2v2_wavg | pp3/whisper_wavg | sr4k | -1.9 | -4.4 | 1.0 | 0.220 | 0.2340 |
| pp1/mfcc | pp2/logmel | clean | -4.6 | -7.7 | -1.2 | 0.006 | 0.0000 |
| pp1/mfcc | pp3/whisper_wavg | clean | 18.3 | 15.9 | 20.9 | 0.000 | 0.0000 |
| pp2/logmel | pp3/whisper_wavg | clean | 22.8 | 19.6 | 25.9 | 0.000 | 0.0000 |

## 5. Phân tích lỗi: pp3/whisper_wavg (P-B, sạch, gộp seed)

![ma trận nhầm lẫn](confusion.png)

Nhóm ít người nói thì UA dao động mạnh, đọc thận trọng.

| nhóm | số đoạn/seed | số người | UA |
|---|---|---|---|
| accent=mid | 326 | 22 | 57.8 |
| accent=north | 1332 | 57 | 61.7 |
| accent=south | 1399 | 73 | 62.4 |
| gender=female | 1458 | 72 | 62.6 |
| gender=male | 1599 | 76 | 61.0 |
