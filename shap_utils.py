"""Tạo SHAP explainer cho đúng model đã chọn."""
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
        scaler = bundle['model'][0]
        X = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    values = explainer(X)
    if values.values.ndim == 3:
        values = values[:, :, 1]  # lớp 1: fraud
    return values
