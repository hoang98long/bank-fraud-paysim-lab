"""Chọn model và threshold trên Validation; đóng gói để triển khai."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from common import (NAMES, OUTPUT, PROCESSED, BUNDLE, SEED, load_split,
                    load_model, metrics, read_json, write_json)
import matplotlib.pyplot as plt
from config import (MODEL_CHOICE, SELECT_BY, COST_FP, COST_FN, MIN_RECALL,
                    MANUAL_THRESHOLD, BACKGROUND_SAMPLES, MODE)


def threshold_table(y, scores):
    # ROC: tất cả ngưỡng phân biệt; TPR chính là Recall.
    scores = np.asarray(scores, dtype='float64')
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    thresholds = np.where(np.isinf(thresholds), np.nextafter(1.0, 2.0), thresholds)
    # Khôi phục số FP, FN từ tỷ lệ và số mẫu mỗi lớp.
    fp = np.rint(fpr * (y == 0).sum()).astype(int)
    fn = np.rint((1-tpr) * (y == 1).sum()).astype(int)
    return pd.DataFrame({'threshold': thresholds, 'recall': tpr,
        'fp': fp, 'fn': fn, 'cost': COST_FP*fp + COST_FN*fn})


if MODEL_CHOICE not in ['auto', *NAMES] or SELECT_BY not in ['cost', 'ap']:
    raise ValueError('Kiểm tra MODEL_CHOICE và SELECT_BY.')
if not (np.isfinite(COST_FP) and np.isfinite(COST_FN) and COST_FP > 0
        and COST_FN > 0 and 0 <= MIN_RECALL <= 1 and BACKGROUND_SAMPLES >= 1):
    raise ValueError('Kiểm tra COST_FP, COST_FN, MIN_RECALL, BACKGROUND_SAMPLES.')
if MANUAL_THRESHOLD is not None and not 0 <= MANUAL_THRESHOLD <= 1:
    raise ValueError('MANUAL_THRESHOLD phải trong [0, 1].')
if MANUAL_THRESHOLD is not None and MODEL_CHOICE == 'auto':
    raise ValueError('Chọn một model cụ thể khi đặt MANUAL_THRESHOLD.')

X_val, y_val = load_split('val')
rows = []
from plot_utils import plot_metrics, plot_confusions, save_table, save_plot
val_scores = {}
names = NAMES
for name in names:
    model = load_model(name)
    scores = model.predict_proba(X_val)[:, 1].astype('float64')
    val_scores[name] = scores
    # Giữ các ngưỡng đáp ứng Recall tối thiểu.
    table = threshold_table(y_val, scores)
    feasible = table[table.recall >= MIN_RECALL]
    best = feasible.loc[feasible.cost.idxmin()]
    t = float(best.threshold)
    if name == MODEL_CHOICE and MANUAL_THRESHOLD is not None:
        t = float(MANUAL_THRESHOLD)
    m = metrics(y_val, scores, t)
    if m['recall'] < MIN_RECALL:
        raise ValueError('Ngưỡng thủ công không đạt MIN_RECALL trên Validation.')
    rows.append(dict(model=name, **m, cost=COST_FP*m['fp'] + COST_FN*m['fn']))

policies = pd.DataFrame(rows).sort_values(SELECT_BY, ascending=(SELECT_BY == 'cost'))
policies.to_csv(OUTPUT / '08_threshold_comparison.csv', index=False)
print(policies[['model', 'ap', 'threshold', 'precision', 'recall', 'fp', 'fn', 'cost']].to_string(index=False))
save_table(policies, '08_threshold_comparison.html')
plot_metrics(policies, '08_model_comparison.png', 'Validation - Selected thresholds')
plot_confusions(y_val, val_scores, policies.set_index('model').threshold.to_dict(),
    '08_confusion_matrices.png', 'Validation - Selected thresholds')
policy = policies.iloc[0] if MODEL_CHOICE == 'auto' else policies.loc[policies.model == MODEL_CHOICE].iloc[0]
name = str(policy['model'])
threshold = float(policy['threshold'])
model = load_model(name)
scores = model.predict_proba(X_val)[:, 1].astype('float64')
table = threshold_table(y_val, scores)
rows = []
for t in [.1, .3, .5, .7, .9, threshold]:
    m = metrics(y_val, scores, t)
    rows.append(dict(**m, cost=COST_FP*m['fp'] + COST_FN*m['fn']))
pd.DataFrame(rows).to_csv(OUTPUT / '08_validation_thresholds.csv', index=False)
fig, ax = plt.subplots()
ax.plot(table.threshold, table.cost, label='Cost')
ax.axvline(threshold, ls='--', color='red', label='Selected threshold')
ax.set(xlabel='Threshold', ylabel='Validation cost', title=name)
ax.legend(); fig.tight_layout()
save_plot(fig, '08_threshold_cost.png')

# Bundle độc lập: model, preprocessing, threshold và SHAP background.
info = read_json(PROCESSED / 'split_info.json')
X_train, _ = load_split('train')
background = X_train.sample(n=min(BACKGROUND_SAMPLES, len(X_train)), random_state=SEED)
bundle = dict(model=model, name=name, threshold=threshold,
    amount_cap=info['amount_cap'], types=info['types'], feature_names=info['feature_names'],
    background=background, mode=MODE, split_id=info['split_id'],
    cost_fp=COST_FP, cost_fn=COST_FN, min_recall=MIN_RECALL,
    selection=MODEL_CHOICE, select_by=SELECT_BY,
    validation_policy=policy.to_dict(), manual_threshold=MANUAL_THRESHOLD)
joblib.dump(bundle, BUNDLE, compress=3)
write_json(OUTPUT / '08_selected.json', dict(model=name, threshold=threshold,
    cost_fp=COST_FP, cost_fn=COST_FN, min_recall=MIN_RECALL,
    validation_recall=float(policy.recall), validation_cost=float(policy.cost),
    selection=MODEL_CHOICE, select_by=SELECT_BY, mode=MODE))
print('Selected:', name, '| Threshold:', threshold, '| Bundle:', BUNDLE)
