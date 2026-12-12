# PaySim — bài thực hành Machine Learning 55 phút

## Chạy bằng IDE (PyCharm)
- Python 3.11, tạo môi trường riêng và cài `requirements.txt` (IDE hoặc `pip install -r requirements.txt`).
- Đặt PaySim CSV tại `data/raw/paysim.csv`, hoặc sửa `CSV_PATH` trong `config.py`. Bản đầy đủ có 6.362.620 dòng; nếu CSV có 1.048.575 dòng, cần kiểm tra việc xuất qua Excel.
- Nếu chưa có CSV, đặt `USE_DEMO=True`. Run `00_make_demo.py` một lần hoặc Run `run_all.py` để tự tạo demo khi chưa có. Demo không phải PaySim.
- Chỉnh tham số trực tiếp trong code, không dùng argparse. Run lần lượt 01–10; bật `RUN_FINAL_TEST=True` và Run 11 sau khi chốt cấu hình. Không cần chạy lại training để dự đoán input mới. `run_all.py` dùng để chuẩn bị toàn bộ pipeline, không dùng để dự đoán từng request.
- `SHOW_PROGRESS=True`, `LOG_PERIOD=10` (đổi 1 để xem mỗi vòng boosting). `SHOW_PLOTS=True` để mở hình khi IDE hỗ trợ GUI; mặc định False để lưu PNG và chạy không gián đoạn.
- Kết quả ở `runs/paysim/outputs` hoặc `runs/demo/outputs`. Mở HTML bằng trình duyệt để xem bảng lớn tô màu. Notebook đi kèm chạy độc lập, kết quả ở `notebook_outputs/`.

## File và nội dung
| File | Nội dung |
|---|---|
| 00_make_demo.py | Tạo dữ liệu demo 80.000 dòng |
| 01_explore.py | EDA, tỷ lệ fraud, phân bố theo loại |
| 02_preprocess.py | Chia thời gian 60/20/20 xấp xỉ; undersampling Train; 8 hoặc 9 features |
| 03–06 | Logistic, RF, XGB, LGBM; hyperparameter chỉnh tại từng file |
| 07_compare.py | Bảng CSV/HTML; sáu biểu đồ có giải thích tiếng Việt; PR curve; Confusion Matrix mẫu, công thức, ma trận 4 mô hình tại 0.5 |
| 08_threshold.py | Tối ưu riêng cả 4 mô hình; bảng và biểu đồ sau tối ưu; chọn model; đóng gói bundle |
| 09_shap.py | Bar/Beeswarm trên Validation; Waterfall một mẫu |
| 10_predict.py | Một giao dịch mới, JSON, Waterfall riêng |
| 11_final_test.py | In cấu hình đã khóa, hyperparameters, Validation policy, tỷ lệ fraud Test; so sánh hai ngưỡng |
| 12_extra_pca.py | MinMax/PCA tùy chọn, không thay đổi bundle |
| config.py | Tham số chung |
| common.py | Đọc dữ liệu, features, lưu model, metrics |
| plot_utils.py | Biểu đồ dùng chung |
| shap_utils.py | Explainer cho cả 4 mô hình |
| predictor.py | Inference độc lập từ bundle |

## Chọn model và threshold
`MODEL_CHOICE='auto'`, `SELECT_BY='cost'` mặc định. Có thể chọn `logistic`, `random_forest`, `xgboost`, `lightgbm`. `MANUAL_THRESHOLD=None` tìm ngưỡng theo Cost với Recall tối thiểu 80% trên Validation. Nếu chọn ngưỡng thủ công, chọn model cụ thể; ngưỡng phải đạt MIN_RECALL. Cả bốn model vẫn được đánh giá; chỉ model được chỉ định được đóng gói. Khi đổi chi phí/ngưỡng/model, chạy lại 08 rồi 09/10; khi đổi features/split, chạy lại 02–10. Không dùng Test để chỉnh cấu hình.

## Inference
Chỉnh STEP, TRANSACTION_TYPE, AMOUNT tại 10_predict.py và Run. File `selected_model.joblib` chứa model, thứ tự feature, cap, threshold, SHAP background, chính sách validation. Chỉ load file joblib đáng tin cậy. `FraudPredictor` khởi tạo một lần, gọi `predict()` nhiều lần; không cần dữ liệu train khi inference. JSON phân biệt feature gốc sau engineering với giá trị đầu vào SHAP (đã scaling đối với Logistic). Điểm chưa hiệu chuẩn; REVIEW không chứng minh gian lận.

## Nguyên tắc và giới hạn
- Không dùng 4 cột số dư hay đặc trưng dẫn xuất, tránh shortcut/leakage đặc thù PaySim. Không SMOTE/PCA trong pipeline chính. StandardScaler riêng Logistic. Class weight tính sau undersampling. Validation/Test giữ nguyên.
- AP/ROC-AUC không phụ thuộc một ngưỡng cố định; Recall 80% là ràng buộc Validation, không bảo đảm trên Test. Chi phí 1 và 50 là giả định. SHAP RF trên xác suất đầu ra, các model còn lại log-odds; không phải nhân quả.
- Không tìm kiếm hyperparameter tự động; cấu hình nhẹ phục vụ giảng dạy.
- Kiểm thử luồng Python trên demo 80.000 dòng với các thư viện trong requirements; SHAP single-input cả bốn model khớp điểm dự đoán (sai số tuyệt đối < 1e-5). Chưa chạy PaySim gốc hoặc GUI Windows. Notebook đã kiểm tra cú pháp, chưa chạy toàn bộ bản cập nhật. Mặc định Test khóa và dùng PaySim; dữ liệu/model/output demo không đóng gói.
