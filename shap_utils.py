"""SHAP cho đúng mô hình đã chọn; dùng chung global và inference."""
import pandas as pd
import shap


def make_explainer(bundle):
    model = bundle['model']
    if bundle['name'] == 'logistic':
        background = model[0].transform(bundle['background'])
        return shap.LinearExplainer(model[-1], background)
    return shap.TreeExplainer(model)


def explain(bundle, explainer, X):
    if bundle['name'] == 'logistic':
        X = pd.DataFrame(bundle['model'][0].transform(X), columns=X.columns, index=X.index)
    sv = explainer(X)
    if sv.values.ndim == 3:
        sv = sv[:, :, 1]  # lớp Fraud
    return sv
