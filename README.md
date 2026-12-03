# Banking AI Lab — Phát hiện gian lận với PaySim

Bài thực hành 55 phút, Python 3.11 (khuyến nghị), chạy CPU, không cần GPU. Sinh viên chạy lần lượt từng script, quan sát bảng kết quả trong terminal và hình trong `outputs/`. Không cần tài khoản API. Dataset PaySim mô phỏng mobile money, không phải dữ liệu khách hàng ngân hàng thật.

## 1. Cài đặt trước buổi học

```bash
git clone <URL-repository-cua-giang-vien>
cd bank-fraud-paysim-lab
python -m venv .venv
```

Windows PowerShell: `.\.venv\Scripts\Activate.ps1`; CMD: `.venv\Scripts\activate.bat`; Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu không activate được PowerShell, gọi trực tiếp `.venv\Scripts\python.exe` thay `python`. Ubuntu nếu LightGBM báo thiếu `libgomp.so.1` có thể cài `sudo apt install libgomp1`.

## 2. Dữ liệu

Tải [PaySim gốc từ Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1), giải nén CSV và đổi tên thành `data/raw/paysim.csv`. Tên gốc thường là `PS_20174392719_1491204439457_log.csv`. Bản phổ biến có 6.362.620 dòng, 8.213 fraud (~0,129%). Dữ liệu không được đính kèm repo, cần tuân theo điều khoản của nguồn. Nếu chưa tải được, chạy `python 00_make_demo.py` để tạo 80.000 giao dịch giả lập riêng; đây KHÔNG phải PaySim và kết quả không được ghi là kết quả PaySim. Xóa hoặc đổi tên file demo trước khi đặt CSV thật vào đúng vị trí. Đừng trộn kết quả giữa hai bộ dữ liệu; chạy lại 01–10 sau khi đổi dữ liệu.

| Cột | Ý nghĩa | Dùng? |
|---|---|---|
| step | Bước thời gian, mỗi bước 1 giờ mô phỏng | Dùng để chia thời gian và tạo hour |
| type | CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER | One-hot |
| amount | Số tiền giao dịch (đơn vị dữ liệu, không mặc định VND) | Có |
| oldbalanceOrg | Số dư bên gửi trước giao dịch | Có |
| oldbalanceDest | Số dư bên nhận trước giao dịch | Có, giả định ngân hàng có quyền truy cập |
| newbalanceOrig, newbalanceDest | Số dư sau giao dịch | Không: tránh thông tin hậu giao dịch |
| nameOrig, nameDest | Mã tài khoản | Không: tránh học thuộc ID trong lab |
| isFlaggedFraud | Cờ từ quy tắc sẵn có | Không: tránh phụ thuộc quy tắc mô phỏng |
| isFraud | Nhãn đích 0/1 | Chỉ làm y |

Lưu ý: oldbalanceDest có thể không có ở giao dịch liên ngân hàng/merchant; PaySim có giá trị zero mang ý nghĩa đặc thù. Không đưa mô hình này vào vận hành thực tế mà chưa kiểm tra tính sẵn có và ý nghĩa của đặc trưng.

## 3. Các bước thực hành

```bash
python 01_explore.py
python 02_preprocess.py
python 03_logistic.py
python 04_random_forest.py
python 05_xgboost.py
python 06_lightgbm.py
python 07_compare.py
python 08_threshold.py
python 09_shap.py
python 10_predict.py
```

| File | Kiến thức | Kết quả |
|---|---|---|
| 01_explore.py | Mất cân bằng, thống kê fraud theo loại | 2 biểu đồ PNG |
| 02_preprocess.py | Tách thời gian, one-hot, log1p, tỷ lệ amount/balance | train.csv, val.csv, test.csv, split_info.json |
| 03_logistic.py | StandardScaler, class_weight, logistic | logistic.joblib |
| 04_random_forest.py | Bagging, depth, max_features | random_forest.joblib |
| 05_xgboost.py | Boosting, scale_pos_weight | xgboost.joblib |
| 06_lightgbm.py | Leaf-wise, num_leaves | lightgbm.joblib |
| 07_compare.py | Validation AP, precision, recall, F1, ROC-AUC | CSV và PR curve |
| 08_threshold.py | Chọn threshold theo cost trên val, khóa, đánh giá test | CSV, JSON, confusion matrix, cost plot |
| 09_shap.py | TreeSHAP bar, beeswarm, waterfall cho XGBoost | 3 PNG |
| 10_predict.py | Dùng model/ngưỡng đã khóa trên giao dịch mới | Điểm và cảnh báo REVIEW/NO ALERT |

Các script huấn luyện 03–06 độc lập với nhau sau khi có dữ liệu đã xử lý (02). 07 cần cả 4 mô hình, 08 mặc định chọn AP cao nhất ở 07, 09 chỉ cần XGBoost và validation, 10 cần 08. `python run_all.py` chạy toàn bộ 01–10 cho giảng viên chuẩn bị. Chạy lại 03–10 nếu thay đổi 02. Không tải model joblib không rõ nguồn gốc.

## 4. Thiết kế thí nghiệm

- Chia theo `step` với hai mốc phân vị 60% và 80%; tỷ lệ dòng thực tế có thể khác do không tách giao dịch trong cùng một step. Train sớm hơn validation và test. Không dùng ID hoặc số dư sau giao dịch.
- Train giữ mọi fraud trong cửa sổ train và tối đa 100.000 dòng normal. Validation/test mặc định tối đa 150.000 dòng mỗi tập, lấy mẫu phân tầng để giữ tỷ lệ fraud xấp xỉ cửa sổ gốc. Không SMOTE hoặc cân bằng validation/test. `python 02_preprocess.py --eval-max 0` giữ toàn bộ validation/test; `--train-neg 0` giữ toàn bộ train, tốn tài nguyên hơn.
- Tất cả mô hình sử dụng cùng đặc trưng và split; StandardScaler riêng Logistic Regression, fit trên train. Trọng số lớp tính theo train sau lấy mẫu. Các mô hình không được tinh chỉnh hyperparameter toàn diện; đây là benchmark minh họa chứ không phải xếp hạng tối ưu.
- AP (Average Precision) là độ đo chính, không đồng nhất tuyệt đối với diện tích PR tính theo hình thang. Accuracy cao có thể vô nghĩa nếu mô hình bỏ sót fraud. Ngưỡng 0.5 chỉ là mốc so sánh, không phải chuẩn nghiệp vụ.
- Vì đã lấy mẫu và dùng class weights, `predict_proba` chỉ là điểm rủi ro chưa hiệu chuẩn; không hiểu 0.8 là 80% xác suất thật.
- Chọn model bằng AP trên validation. Chọn threshold tối thiểu hóa cost=1*FP+50*FN trên cùng validation; 1 và 50 chỉ là chi phí giả định để minh họa, không phải giá tiền. Test chỉ để đánh giá cuối cùng. Không chọn lại dựa trên test; nếu thử tham số trong lớp, chỉ phân tích validation hoặc dùng test mới để xác nhận.
- SHAP cố định XGBoost để minh họa TreeSHAP, có thể không phải model được chọn tại bước 08. SHAP raw là log-odds, không phải mức tăng xác suất hay nguyên nhân nhân quả.

## 5. Bài tập nhanh

- Thay `n_estimators=60` bằng 20 hoặc 100 trong Random Forest, chạy lại 04 và 07 (đọc kết quả validation).
- Thay `max_depth=4` thành 2 trong XGBoost, chạy lại 05 và 07. Quan sát AP và thời gian.
- Mở bảng `08_validation_thresholds.csv`: ngưỡng tăng thì FP và TP thay đổi ra sao? Với chi phí bỏ sót cao, ngưỡng nào phù hợp hơn? Có thể làm lại phép tính từ FP/FN trong bảng mà không cần xem test lần nữa.
- Dự đoán với số tiền khác, quan sát điểm:

```bash
python 10_predict.py --type PAYMENT --amount 200 --oldbalanceOrg 50000 --oldbalanceDest 10000
```

Kết quả khác nhau theo dữ liệu, không có cam kết giao dịch ví dụ luôn được phân loại fraud/normal. Không xem một cảnh báo là bằng chứng gian lận.

## 6. Tài liệu tham khảo

- [PaySim — Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)
- [scikit-learn Precision-Recall](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)
- [scikit-learn Threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html)
- [XGBoost parameters](https://xgboost.readthedocs.io/en/latest/parameter.html)
- [SHAP TreeExplainer](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

Xem `TEACHER_GUIDE.md` để giảng theo từng phút và `EXERCISES.md` để giao bài.

Kết quả chạy kiểm thử demo đã được lưu riêng tại `examples/demo_outputs/` để minh họa và dự phòng trình chiếu; không phải kết quả PaySim.
