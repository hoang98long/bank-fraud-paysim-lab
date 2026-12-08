# Bài tập sinh viên

Nộp báo cáo 1–2 trang, ghi nguồn dữ liệu (PaySim hay demo), số dòng, tỷ lệ fraud và cấu hình.

| Câu | Yêu cầu | Điểm |
|---|---|---:|
| 1 | Tính Accuracy của mô hình luôn dự đoán normal và giải thích hạn chế | 1 |
| 2 | Giải thích chia thời gian, bỏ số dư và tạo hour_sin/hour_cos | 2 |
| 3 | So sánh 4 model trên Validation tại 0.5; giải thích AP, Recall | 2 |
| 4 | Thử COST_FN=10 và 100 trong config, Run 08; so sánh threshold/cost/recall trên Validation, không dùng Test | 2 |
| 5 | Chọn một model cụ thể trong config, Run 08 và 10; đọc waterfall, giải thích hai feature tác động lớn | 2 |
| 6 | Đổi amount trong 10_predict.py, so sánh JSON; nêu một hạn chế khi triển khai | 1 |

Mở rộng: thử CLIP_QUANTILE=.99 hoặc USE_WEIGHT=False; chạy lại các bước thích hợp và so sánh Validation. PCA, SMOTE chỉ là nội dung mở rộng. Chỉ đánh giá Test sau khi chốt cấu hình, không đặt chỉ tiêu kết quả bắt buộc.
