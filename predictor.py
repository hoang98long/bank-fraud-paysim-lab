"""Mô phỏng lớp inference của sản phẩm: load một lần, predict nhiều lần."""
import math
from pathlib import Path
import joblib
import pandas as pd
from scipy.special import expit
from common import features
from shap_utils import make_explainer, explain


class FraudPredictor:
    def __init__(self, bundle_path):
        # Chỉ load artifact do mình tạo, không load joblib không rõ nguồn gốc.
        self.bundle = joblib.load(Path(bundle_path))
        self.model = self.bundle['model']
        self.threshold = self.bundle['threshold']
        self.explainer = make_explainer(self.bundle)

    def predict(self, step, transaction_type, amount):
        # Kiểm tra dữ liệu do sản phẩm gửi đến.
        if (isinstance(step, bool) or not isinstance(step, int) or step < 1
                or transaction_type not in self.bundle['types']
                or isinstance(amount, bool) or not isinstance(amount, (int, float))
                or not math.isfinite(amount) or amount < 0):
            raise ValueError('Input không hợp lệ: step nguyên >= 1, type hợp lệ, amount hữu hạn >= 0.')
        tx = pd.DataFrame([{'step': step, 'type': transaction_type, 'amount': amount}])
        X = features(tx, self.bundle['amount_cap'], self.bundle['types'])
        if X.columns.tolist() != self.bundle['feature_names']:
            raise ValueError('Sai thứ tự hoặc số lượng features.')
        score = float(self.model.predict_proba(X)[0, 1])
        prediction = int(score >= self.threshold)

        # SHAP giải thích chính giao dịch vừa dự đoán, không dùng tập Test.
        sv = explain(self.bundle, self.explainer, X)[0]
        base = float(sv.base_values)
        output = base + float(sv.values.sum())
        is_rf = self.bundle['name'] == 'random_forest'
        shap_score = output if is_rf else float(expit(output))
        explanation = pd.DataFrame({'feature': X.columns,
            'feature_value': X.iloc[0].to_numpy(), 'shap_input_value': sv.data, 'shap_value': sv.values})
        explanation['abs_shap'] = explanation.shap_value.abs()
        explanation = explanation.sort_values('abs_shap', ascending=False)
        result = dict(model=self.bundle['name'], dataset=self.bundle['mode'],
            fraud_score=score, threshold=self.threshold, prediction=prediction,
            decision='REVIEW' if prediction else 'NO_ALERT',
            score_calibrated=False, shap_scale='probability' if is_rf else 'log_odds',
            base_value=base, shap_output=output, score_from_shap=shap_score,
            explanation=explanation.drop(columns='abs_shap').to_dict('records'))
        return result, X, sv
