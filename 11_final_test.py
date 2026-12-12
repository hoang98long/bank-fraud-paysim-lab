"""Đánh giá cuối cùng bằng cấu hình đã khóa, không tối ưu trên Test."""
import joblib
import pandas as pd
from common import BUNDLE, OUTPUT, PROCESSED, read_json, load_split, metrics
from config import RUN_FINAL_TEST
from plot_utils import save_plot
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

if not RUN_FINAL_TEST:
    print('Test đang khóa. Bật RUN_FINAL_TEST=True trong config.py khi đã chốt.')
else:
    bundle = joblib.load(BUNDLE)
    info = read_json(PROCESSED / 'split_info.json')
    if bundle['split_id'] != info['split_id']:
        raise ValueError('Bundle không khớp split.')
    model = bundle['model']
    name = bundle['name']
    threshold = bundle['threshold']
    print('FINAL MODEL CONFIGURATION')
    for key in ['name','mode','selection','select_by','manual_threshold','threshold',
                'min_recall','cost_fp','cost_fn','amount_cap','feature_names']:
        print(f'{key}: {bundle[key]}')
    print('Number of features:', len(bundle['feature_names']))
    print('MODEL HYPERPARAMETERS')
    estimator = model[-1] if name == 'logistic' else model
    for key, value in estimator.get_params().items():
        if value is not None:
            print(f'{key}: {value}')
    print('SELECTED VALIDATION POLICY')
    print(pd.DataFrame([bundle['validation_policy']]).to_string(index=False))
    X_test, y_test = load_split('test')
    print('TEST DATA INFORMATION')
    print('Total:', len(y_test), '| Normal:', (y_test==0).sum(), '| Fraud:', (y_test==1).sum())
    print(f'Fraud rate: {y_test.mean():.4%}')
    scores = model.predict_proba(X_test)[:,1].astype('float64')
    final = pd.DataFrame([metrics(y_test, scores, t) for t in [.5, threshold]])
    final['cost'] = bundle['cost_fp']*final.fp + bundle['cost_fn']*final.fn
    print('FINAL TEST RESULTS')
    print(final.round(5).to_string(index=False))
    final.to_csv(OUTPUT/'11_test_metrics.csv', index=False)
    fig, axes = plt.subplots(1,2,figsize=(12,5))
    for ax,t in zip(axes,[.5,threshold]):
        ConfusionMatrixDisplay.from_predictions(y_test, scores>=t, labels=[0,1],
            display_labels=['Normal','Fraud'], cmap='Blues', values_format='d', colorbar=False, ax=ax)
        ax.set_title(f'{name} - Threshold = {t:.6g}')
    fig.suptitle('Final Test - Confusion Matrix')
    save_plot(fig,'11_test_confusion.png')
