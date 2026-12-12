"""Chạy một giao dịch mới từ IDE, mô phỏng gọi mô hình khi deploy."""
import json
from common import BUNDLE, OUTPUT, write_json
from predictor import FraudPredictor
import matplotlib.pyplot as plt
import shap
from config import SHOW_PLOTS

# Chỉnh dữ liệu đầu vào ngay tại đây, không truyền tham số dòng lệnh.
STEP = 420
TRANSACTION_TYPE = 'TRANSFER'
AMOUNT = 500_000.0

# 1. Khởi động dịch vụ: đọc model, threshold, preprocessing và SHAP.
service = FraudPredictor(BUNDLE)
# 2. Nhận input -> tạo features -> predict -> threshold -> giải thích.
result, X_new, sv = service.predict(STEP, TRANSACTION_TYPE, AMOUNT)
result['input'] = dict(step=STEP, type=TRANSACTION_TYPE, amount=AMOUNT)
print('Input:', result['input'])
print('Features:\n', X_new.to_string(index=False))
print('Response:\n', json.dumps(result, indent=2, ensure_ascii=False))
# 3. Trả về kết quả JSON và biểu đồ giải thích.
write_json(OUTPUT / '10_prediction.json', result)
shap.plots.waterfall(sv, show=False)
plt.savefig(OUTPUT / '10_prediction_waterfall.png', dpi=150, bbox_inches='tight')
if SHOW_PLOTS: plt.show()
plt.close('all')
print('SHAP score:', result['score_from_shap'], '| Model score:', result['fraud_score'])
print('REVIEW chỉ là yêu cầu kiểm tra, không phải kết luận gian lận.')
