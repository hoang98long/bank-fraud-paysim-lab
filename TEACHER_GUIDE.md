# Giáo án hướng dẫn thực hành (55 phút)

## Trước giờ học
- Gửi repo và link Kaggle trước buổi học; yêu cầu cài Python 3.11, môi trường và dữ liệu. Chuẩn bị CPU 4 luồng, RAM 8GB trở lên nếu có thể; kiểm tra trên đúng máy phòng lab, không cam kết thời gian chạy trên mọi máy.
- Tự chạy `python run_all.py` với PaySim thật, mở sẵn outputs/ và có mô hình dự phòng trên máy trình chiếu (không commit data/model lên repo). Nếu mạng không ổn định, chuẩn bị wheel phù hợp hệ điều hành/Python hoặc dữ liệu demo. Có thể chạy từng script với demo để đảm bảo phụ thuộc.
- Chỉ yêu cầu sinh viên sửa 1–2 tham số hoặc dòng code trong lớp. Chạy tuần tự, không gõ lại toàn bộ.

## Kịch bản

| Giờ | Mở file | Giảng và thao tác | Câu hỏi / đáp án gợi ý |
|---|---|---|---|
| 11:05–11:10 | README, CSV | Giới thiệu giao dịch, nhãn isFraud, phân loại nhị phân, cảnh báo không đồng nghĩa gian lận. | X là gì? y là gì? X là dữ liệu có trước giao dịch; y là nhãn lịch sử. |
| 11:10–11:17 | 01_explore.py | Chạy EDA; mở class_imbalance và fraud_by_type. Chỉ ra tỷ lệ 0.129% trong bản gốc. | Luôn dự đoán normal thì Accuracy ~99.87%, Recall fraud=0. |
| 11:17–11:25 | 02_preprocess.py, common.py (features) | Tạo log1p, tỷ lệ tiền/số dư, one-hot, chia theo step, lấy mẫu train. Đọc split_info. | Vì sao bỏ newbalanceOrig? Có sau khi giao dịch, không chắc biết lúc duyệt. Vì sao không cân bằng test? Cần tỷ lệ gần thực tế. |
| 11:25–11:30 | 03_logistic.py | Giải thích StandardScaler, class_weight, fit; liên hệ sigmoid/log-loss. | Vì sao chuẩn hóa? Thang đo khác nhau ảnh hưởng tối ưu hóa/regularization. |
| 11:30–11:35 | 04_random_forest.py | Giải thích n_estimators, max_depth, max_features. | Nhiều cây hơn không bảo đảm tốt hơn; đổi chi phí tính toán. |
| 11:35–11:42 | 05_xgboost.py, 06_lightgbm.py | Hai mô hình boosting; learning_rate, scale_pos_weight, max_depth và num_leaves. | Random Forest huấn luyện cây độc lập tương đối; boosting bổ sung cây theo lỗi/hàm mục tiêu. |
| 11:42–11:47 | 07_compare.py | Mở validation_metrics và PR curve. So sánh AP, precision, recall. | AP ưu tiên khả năng xếp hạng fraud hiếm; baseline PR là tỷ lệ fraud. |
| 11:47–11:52 | 08_threshold.py | Mở bảng ngưỡng, cost plot, confusion matrix. Giải thích FP=phiền khách hàng, FN=bỏ sót. | Ngưỡng tăng làm số cảnh báo không tăng; FP không tăng, FN không giảm. |
| 11:52–11:57 | 09_shap.py | Bar: tầm quan trọng tổng thể; beeswarm: dấu/phân phối; waterfall: từng giao dịch. | SHAP dương làm tăng raw score; không chứng minh nguyên nhân gian lận. |
| 11:57–12:00 | 10_predict.py | Nhập 2 giao dịch, xem score và REVIEW/NO ALERT. Giao bài về nhà. | Tại sao không tự động kết luận gian lận? Điểm chưa hiệu chuẩn, cần điều tra và bối cảnh. |

## Các công thức trọng tâm
- Logistic: sigmoid(z)=1/(1+exp(-z)), z=w·x+b; log loss là cross entropy nhị phân. Thư viện tối ưu hóa loss cùng regularization (không tự viết gradient descent trong lab).
- Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R). AP tính từ precision tại các mức tăng recall.
- Ví dụ 10.000 giao dịch, 20 fraud: TP=15, FN=5, FP=85, TN=9895. Precision=15%, recall=75%, accuracy=99.1%. Đây là ví dụ giả định, không phải kết quả chạy.
- Cost=FP+50*FN. Với ví dụ trên cost=335. Chi phí thực tế còn tùy số tiền, khách hàng, khối lượng điều tra, quy định và khả năng xử lý.
- TreeSHAP: raw score = base value + tổng SHAP từng feature. Với XGBoost logistic, sigmoid(raw score) là điểm đầu ra. Không diễn giải giá trị SHAP 0.5 thành tăng 50% xác suất.

## Chú ý vận hành lớp
Nếu một mô hình chạy lâu, mở kết quả đã chuẩn bị và cho sinh viên tiếp tục theo code. Nếu chưa có đủ dữ liệu, dùng demo được tạo sẵn và nói rõ đây không phải PaySim. Không công bố số liệu mAP/accuracy giả định như kết quả thực nghiệm. Nếu còn thời gian, yêu cầu nhóm chọn một ngưỡng bằng validation và giải thích đánh đổi giữa recall và số cảnh báo. Test chỉ được xem sau khi khóa mô hình/ngưỡng, không chỉnh theo test. SHAP cố định XGBoost kể cả khi model AP tốt nhất là model khác.
