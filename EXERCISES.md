# Phiếu bài tập sinh viên (sau thực hành)

Nộp báo cáo ngắn 1–2 trang và các hình/CSV từ lần chạy của mình. Ghi rõ dùng PaySim thật hay demo, số lượng giao dịch và tỷ lệ fraud của từng tập.

| Câu | Yêu cầu | Điểm |
|---|---|---:|
| 1 | Tính accuracy của mô hình luôn dự đoán normal và giải thích vì sao không đủ | 1 |
| 2 | Nêu 2 đặc trưng có nguy cơ không sẵn có trước giao dịch; giải thích chia theo thời gian | 2 |
| 3 | So sánh 4 model trên validation: AP, precision, recall, F1, FP, FN ở 0.5 | 2 |
| 4 | Dùng bảng validation để tính cost ở các ngưỡng cho FN=10 và FN=100, FP=1. Chọn ngưỡng tốt nhất trong các hàng bảng và giải thích. Không dùng test để chọn. | 2 |
| 5 | Chọn 1 waterfall SHAP; giải thích 2 đóng góp tăng/giảm điểm và phân biệt với quan hệ nhân quả | 2 |
| 6 | Thử 2 giao dịch khác nhau, báo điểm và hành động; nêu 1 hạn chế khi triển khai thực tế | 1 |

Mở rộng: thử bỏ `amount_to_balance` trong common.py, chạy lại 02–07, so sánh AP validation và giải thích thay đổi. Có thể thử DecisionTreeClassifier hoặc CatBoost như model thứ năm, nhưng không bắt buộc trong 55 phút. Không đặt chỉ tiêu kết quả bắt buộc vì phụ thuộc phiên bản dữ liệu và mô hình.
