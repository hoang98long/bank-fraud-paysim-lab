"""Đánh giá cuối cùng bằng bundle đã khóa. Không tối ưu lại trên Test."""
import joblib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from common import BUNDLE, OUTPUT, PROCESSED, read_json, load_split, metrics
import matplotlib.pyplot as plt
from config import RUN_FINAL_TEST

if not RUN_FINAL_TEST:
    print('Test đang khóa. Bật RUN_FINAL_TEST=True trong config.py khi đã chốt.')
else:
    bundle = joblib.load(BUNDLE)
    info = read_json(PROCESSED / 'split_info.json')
    if bundle['split_id'] != info['split_id']:
        raise ValueError('Bundle không khớp split.')
    X_test, y_test = load_split('test')
    scores = bundle['model'].predict_proba(X_test)[:, 1].astype('float64')
    rows = []
    for t in [0.5, bundle['threshold']]:
        m = metrics(y_test, scores, t)
        rows.append(dict(**m, cost=bundle['cost_fp']*m['fp'] + bundle['cost_fn']*m['fn']))
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(OUTPUT / '11_test_metrics.csv', index=False)
    ConfusionMatrixDisplay.from_predictions(y_test, scores >= bundle['threshold'], labels=[0, 1])
    plt.title('Final test confusion matrix')
    plt.savefig(OUTPUT / '11_test_confusion.png', dpi=150, bbox_inches='tight')
    plt.close('all')
