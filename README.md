# PaySim Fraud Detection – Python IDE Lab

Bài thực hành 55 phút, chạy trên CPU, Python 3.11 khuyến nghị. Mở thư mục này bằng PyCharm hoặc VS Code, chọn Python Interpreter và cài các thư viện trong `requirements.txt` (có thể cài qua IDE hoặc chạy `python -m pip install -r requirements.txt` một lần). Không cần tham số dòng lệnh khi chạy các script.

## 1. Chuẩn bị dữ liệu

Tải [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), giải nén CSV gốc và đặt tại `data/raw/paysim.csv`, hoặc sửa `CSV_PATH` trong `config.py`. Bản gốc phổ biến có 6.362.620 giao dịch, 8.213 fraud. Nếu chỉ có 1.048.575 dòng, kiểm tra giới hạn 1.048.576 hàng của Excel (bao gồm header). Không dùng Excel để mở rồi lưu lại CSV gốc.

Nếu chưa có dữ liệu, đặt `USE_DEMO = True` trong `config.py`, Run `00_make_demo.py` hoặc `run_all.py` (tự tạo demo nếu chưa có). Dữ liệu demo có 80.000 giao dịch tự sinh, không phải PaySim. Kết quả của hai chế độ được tách riêng trong `runs/demo` và `runs/paysim`. Khi đổi nguồn hoặc cấu hình tiền xử lý, chạy lại từ 02.

## 2. Cấu hình trong IDE

Mở `config.py` và sửa các giá trị:

```python
USE_DEMO = False
TRAIN_NEG = 100_000
CLIP_QUANTILE = None
USE_WEIGHT = True
MODEL_CHOICE = 'auto'
SELECT_BY = 'cost'
COST_FP = 1.0
COST_FN = 50.0
MIN_RECALL = 0.80
MANUAL_THRESHOLD = None
RUN_FINAL_TEST = False
```

- `MODEL_CHOICE`: `auto`, `logistic`, `random_forest`, `xgboost`, `lightgbm`.
- `auto`: chọn giữa 4 mô hình theo cost nhỏ nhất hoặc AP lớn nhất trên Validation. Mỗi mô hình được tìm ngưỡng cost thấp nhất với recall >= MIN_RECALL.
- Tên cụ thể: chọn mô hình đó, tự tìm ngưỡng tối ưu. Không bắt buộc phải chạy cả 4 mô hình nếu chỉ muốn thực hành riêng một model; bỏ qua 07 khi chỉ có một model.
- `MANUAL_THRESHOLD`: `None` để tự tìm; đặt giá trị 0–1 nếu muốn tự chọn ngưỡng cho một mô hình cụ thể. Ngưỡng thủ công không đạt MIN_RECALL sẽ bị từ chối. Để minh họa ngưỡng không ràng buộc, có thể đặt MIN_RECALL=0 trước khi chạy 08. Không thay đổi ngưỡng dựa vào Test.
- Hyperparameter từng mô hình sửa trực tiếp trong file 03–06. Khi đổi model, chạy lại file huấn luyện tương ứng rồi 07, 08 và các bước sau. Chưa thực hiện tìm kiếm hyperparameter tự động; ưu tiên bài thực hành đơn giản.
- `RUN_FINAL_TEST=True` chỉ sau khi đã chốt tất cả cấu hình. Sau đó Run 11 riêng, không cần chạy lại toàn bộ.

## 3. Thứ tự chạy

Trong PyCharm: mở file, nhấp chuột phải > Run. Trong VS Code: Run Python File. Không cần `--model`, `--amount` hoặc các đối số dòng lệnh.

| File | Công việc | Kết quả |
|---|---|---|
| 00_make_demo.py | Tạo dữ liệu demo tùy chọn | demo.csv |
| 01_explore.py | EDA, tỷ lệ lớp | PNG và thống kê |
| 02_preprocess.py | Chia thời gian, undersampling, features | train/val/test.csv, split_info.json |
| 03_logistic.py | StandardScaler + Logistic Regression | logistic.joblib |
| 04_random_forest.py | Random Forest | random_forest.joblib |
| 05_xgboost.py | XGBoost | xgboost.joblib |
| 06_lightgbm.py | LightGBM | lightgbm.joblib |
| 07_compare.py | So sánh 4 model trên Validation tại 0.5 | metrics CSV, PR curve |
| 08_threshold.py | Chọn model/ngưỡng và đóng gói | selected_model.joblib, CSV, JSON, cost plot |
| 09_shap.py | Global SHAP trên tối đa 300 mẫu Validation, local trên mẫu đầu tiên | bar, beeswarm, waterfall |
| 10_predict.py | Mô phỏng một request mới, SHAP chính giao dịch đó | JSON, waterfall |
| 11_final_test.py | Đánh giá cuối cùng trên Test khi đã khóa cấu hình | metrics CSV, confusion matrix |

`run_all.py` chạy 01–10 (và 11 nếu bật RUN_FINAL_TEST). Các file 03–06 độc lập sau bước 02. Kết quả và biểu đồ lưu vào `runs/<mode>/outputs/` (không tự mở cửa sổ GUI). Mở PNG trực tiếp trong IDE.

## 4. Thiết kế dữ liệu thống nhất với notebook

Chỉ đọc `step`, `type`, `amount`, `isFraud`; nhãn `isFraud` không đưa vào X. Bỏ tất cả trường số dư, ID và isFlaggedFraud nhằm hạn chế Data Leakage đặc thù PaySim. Điều này không có nghĩa là mọi số dư trước giao dịch trong hệ thống thực đều leakage.

Chia theo hai mốc phân vị step 60% và 80%; mọi giao dịch cùng step thuộc cùng tập. Tỷ lệ số dòng có thể lệch nhẹ. Chỉ undersample Train, giữ toàn bộ fraud và tối đa TRAIN_NEG normal. Validation/Test giữ toàn bộ dữ liệu gốc, không lấy mẫu. Class weight tính sau undersampling. RAM/thời gian phụ thuộc kích thước CSV; khuyến nghị RAM 8GB trở lên và chuẩn bị trước giờ học.

| Feature | Ý nghĩa |
|---|---|
| hour_sin, hour_cos | Chu kỳ 24 giờ, hour=(step-1)%24 |
| log_amount | log1p(amount) |
| type_CASH_IN, type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER | One-hot cố định |
| amount_above_cap | Tùy chọn khi bật clipping, 1 nếu số tiền vượt cap |

Mặc định 8 features, khi bật clipping có 9. Cap được tính từ Train sau undersampling và lưu để tái sử dụng. StandardScaler chỉ dùng trong Logistic Regression. PCA/SMOTE không thuộc pipeline chính.

## 5. Mô phỏng triển khai một model

Ví dụ chọn XGBoost:

1. Chạy 02 và 05 (hoặc dùng model đã được huấn luyện đúng split). Trong `config.py` đặt `MODEL_CHOICE='xgboost'`, `MANUAL_THRESHOLD=None`.
2. Run `08_threshold.py`: dùng Validation tìm threshold tối ưu; ghi bundle chứa model, threshold, feature names, loại giao dịch, amount_cap, background SHAP và chính sách chi phí. Có thể sửa `MODEL_CHOICE` sang model khác, rồi Run 08 trước khi dự đoán.
3. Mở `10_predict.py`, sửa `STEP`, `TRANSACTION_TYPE`, `AMOUNT` ngay trong code và Run. Không có isFraud vì input mới chưa có nhãn.
4. `FraudPredictor` trong `predictor.py` load bundle và tạo explainer một lần. Hàm `predict()` kiểm tra dữ liệu, tạo features, gọi `predict_proba`, áp dụng threshold và chạy SHAP đúng input.
5. Đọc `10_prediction.json` và `10_prediction_waterfall.png`. JSON chứa model, score, threshold, nhãn 0/1, REVIEW/NO_ALERT, base value và SHAP từng feature. Điểm SHAP được quy đổi về score để đối chiếu.

Dùng lớp trong ứng dụng khác (ví dụ backend Python):

```python
from predictor import FraudPredictor
from config import BUNDLE

service = FraudPredictor(BUNDLE)  # startup: load một lần
result, features, explanation = service.predict(420, 'TRANSFER', 500_000.0)
print(result)  # JSON-compatible response
```

Đây là mô phỏng tầng inference, không phải API HTTP hoàn chỉnh. Khi triển khai chỉ cần bundle đáng tin cậy, code inference và các thư viện, không cần CSV Train/Validation/Test. Logistic Regression dùng background đã lưu. Không tạo lại explainer mỗi request. Trong sản phẩm thật có thể chỉ chạy SHAP khi cần giải thích.

## 6. Diễn giải kết quả

- AP và ROC-AUC dùng score; các chỉ số còn lại dùng nhãn sau threshold. Accuracy có thể rất cao khi bỏ sót fraud.
- Cost = FP × COST_FP + FN × COST_FN; chi phí 1/50 là đơn vị giả định. MIN_RECALL chỉ được đảm bảo trên Validation dùng chọn ngưỡng, không bảo đảm trên Test hay sản phẩm thực tế.
- Class weight và undersampling làm score chưa được hiệu chuẩn; không coi 0.8 là 80% xác suất gian lận thực tế. REVIEW không khẳng định gian lận.
- SHAP bar: mean(abs(SHAP)); beeswarm: phân phối và chiều tác động; waterfall: một input. Random Forest giải thích output xác suất lớp 1, ba model còn lại giải thích log-odds với cấu hình hiện tại. Logistic SHAP waterfall hiển thị giá trị feature sau scaler; JSON feature_value là trước scaler. SHAP không chứng minh quan hệ nhân quả.
- Test giữ riêng đến khi chốt model và ngưỡng; không tối ưu lại dựa trên kết quả Test.
- Khi thay đổi tiền xử lý, cần huấn luyện lại; code kiểm tra split_id. Khi huấn luyện lại hoặc chạy 02, bundle cũ bị vô hiệu hóa. Khi thay config lựa chọn model/ngưỡng, cần chạy 08 để cập nhật bundle. Không load joblib không rõ nguồn gốc.

Xem `TEACHER_GUIDE.md` và `EXERCISES.md` để chuẩn bị giảng dạy.

## 7. Phạm vi kiểm thử bản chỉnh sửa

Đã chạy toàn bộ 00–11 với 80.000 giao dịch demo và các phiên bản thư viện trong requirements (môi trường kiểm thử Linux). Đã kiểm tra SHAP từng model, đối chiếu score từ SHAP với predict_proba; thử chọn XGBoost riêng và clipping 0.99. Chưa kiểm chứng với CSV PaySim gốc hoặc máy Windows phòng lab; cần chạy thử trước buổi dạy. Không đính kèm CSV/model đã train trong gói source.
