# Giáo án thực hành 55 phút

Chuẩn bị trước: cài thư viện, kiểm tra CSV, chạy thử project trên máy phòng lab, mở sẵn kết quả dự phòng. Không yêu cầu sinh viên gõ lại toàn bộ code. Mở file và Run trong IDE.

| Phút | File | Nội dung | Câu hỏi trọng tâm |
|---|---|---|---|
| 0–5 | config.py, README | Giới thiệu bài toán, dữ liệu, cấu hình | X và y là gì? |
| 5–10 | 01_explore.py | EDA, tỷ lệ gian lận | Vì sao accuracy cao chưa đủ? |
| 10–18 | 02_preprocess.py, common.py | Chia theo step, undersampling, feature engineering | Tại sao không cân bằng Validation/Test? Vì sao bỏ số dư? |
| 18–23 | 03_logistic.py | StandardScaler, C, class_weight | Parameter khác hyperparameter thế nào? |
| 23–28 | 04_random_forest.py | Bagging, depth, leaf | Vì sao nhiều cây chưa chắc tốt hơn? |
| 28–35 | 05_xgboost.py, 06_lightgbm.py | Boosting, learning_rate, num_leaves | Vì sao không cần StandardScaler? |
| 35–40 | 07_compare.py | Accuracy, Precision, Recall, F1, AP, AUC | AP khác Accuracy ở đâu? |
| 40–46 | 08_threshold.py | Cost, Recall tối thiểu; thử chọn model thủ công | Tăng threshold ảnh hưởng FP/FN ra sao? |
| 46–50 | 09_shap.py | Bar, Beeswarm, Waterfall | SHAP giải thích mô hình hay nguyên nhân thật? |
| 50–54 | 10_predict.py | Một giao dịch mới: input, features, score, threshold, SHAP, JSON | Tại sao không truyền isFraud? Vì sao load model một lần? |
| 54–55 | 11_final_test.py | Khóa model/threshold, đánh giá Test | Vì sao không dùng Test để tối ưu? |

## Thao tác minh họa deploy

Chọn `MODEL_CHOICE='xgboost'` hoặc model bất kỳ đã huấn luyện trong config, Run 08 để đóng gói. Mở 10, chỉnh amount, Run; quan sát output JSON và waterfall. Có thể dùng ngưỡng thủ công khi đáp ứng Recall hoặc chọn `MIN_RECALL=0` để minh họa (chỉ trên Validation). Đặt lại cấu hình mong muốn trước khi chốt. Bật RUN_FINAL_TEST khi không còn điều chỉnh.

## Công thức chính

- Class weight balanced: N/(K*N_i); scale_pos_weight=N_normal/N_fraud sau undersampling.
- Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2PR/(P+R); Accuracy=(TP+TN)/N.
- AP tổng hợp Precision theo các mức tăng Recall; ROC-AUC đo khả năng xếp hạng hai lớp.
- Cost=FP+50*FN; tìm min cost với Recall>=0.8 trên Validation. Các giá trị chỉ là giả định.
- SHAP: output=base+sum(SHAP). Với logistic, XGBoost, LightGBM: sigmoid(output) là điểm model; Random Forest: output là điểm lớp 1.

Nếu hết thời gian, dùng kết quả đã chuẩn bị; giữ phần 10 để minh họa trọn vẹn quy trình. Không tuyên bố demo là PaySim hoặc score chưa hiệu chuẩn là xác suất thật. Không thay model/ngưỡng sau khi xem Test nếu muốn giữ đánh giá khách quan.
