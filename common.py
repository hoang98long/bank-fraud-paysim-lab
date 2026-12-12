"""Các hàm dùng chung cho huấn luyện và suy luận."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
from config import SHOW_PLOTS
if not SHOW_PLOTS:
    matplotlib.use('Agg')
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, roc_auc_score, confusion_matrix)
from config import (ROOT, RAW, PROCESSED, MODELS, OUTPUT, BUNDLE,
                    SEED, JOBS, USE_WEIGHT, MODE)

TYPES = ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']
COLUMNS = ['step', 'type', 'amount', 'isFraud']
NAMES = ['logistic', 'random_forest', 'xgboost', 'lightgbm']
for folder in (RAW.parent, PROCESSED, MODELS, OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)


def read_raw():
    if not RAW.is_file():
        raise FileNotFoundError(f'Không tìm thấy {RAW}. Xem README.md.')
    df = pd.read_csv(RAW, usecols=COLUMNS, dtype={
        'step': 'int32', 'type': 'category', 'amount': 'float64', 'isFraud': 'int8'})
    if (df.isna().any().any() or not df.isFraud.isin([0, 1]).all()
            or not df.type.isin(TYPES).all() or (df.step < 1).any()
            or not np.isfinite(df.amount).all() or (df.amount < 0).any()):
        raise ValueError('Dữ liệu thiếu hoặc có giá trị không hợp lệ.')
    print('Dataset:', MODE, '| Rows:', len(df), '| CSV:', RAW)
    if MODE == 'paysim' and len(df) != 6_362_620:
        print('CẢNH BÁO: số dòng khác PaySim gốc (6.362.620). Kiểm tra CSV, nhất là giới hạn Excel.')
    return df


def features(data, cap=None, types=TYPES):
    """Dùng chung lúc train và predict; không dùng các trường số dư."""
    hour = (data.step - 1) % 24
    amount = data.amount if cap is None else data.amount.clip(upper=cap)
    X = pd.DataFrame({'hour_sin': np.sin(2*np.pi*hour/24),
                      'hour_cos': np.cos(2*np.pi*hour/24),
                      'log_amount': np.log1p(amount)}, index=data.index)
    if cap is not None:
        X['amount_above_cap'] = data.amount > cap
    kind = pd.Categorical(data.type, categories=types)
    dummies = pd.get_dummies(kind, prefix='type', dtype='float32')
    dummies.index = data.index
    return pd.concat([X, dummies], axis=1).astype('float32')


def load_split(name):
    df = pd.read_csv(PROCESSED / f'{name}.csv')
    return df.drop(columns='isFraud').astype('float32'), df.isFraud.astype(int)


def train_data():
    X, y = load_split('train')
    ratio = float((y == 0).sum() / (y == 1).sum())
    return X, y, ratio if USE_WEIGHT else 1.0


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def save_model(model, name):
    # Kèm ID của lần tiền xử lý để tránh trộn model cũ với split mới.
    info = read_json(PROCESSED / 'split_info.json')
    joblib.dump({'model': model, 'split_id': info['split_id']},
                MODELS / f'{name}.joblib', compress=3)
    # Model thay đổi => chính sách đã chọn trước đó không còn hợp lệ.
    BUNDLE.unlink(missing_ok=True)
    (OUTPUT / '08_selected.json').unlink(missing_ok=True)
    print('Saved:', MODELS / f'{name}.joblib')


def load_model(name):
    saved = joblib.load(MODELS / f'{name}.joblib')
    info = read_json(PROCESSED / 'split_info.json')
    if saved['split_id'] != info['split_id']:
        raise ValueError(f'Model {name} thuộc split cũ. Chạy lại file huấn luyện.')
    return saved['model']


def metrics(y, scores, threshold=0.5):
    scores = np.asarray(scores, dtype='float64')
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0), ap=average_precision_score(y, scores),
        roc_auc=roc_auc_score(y, scores), tn=int(tn), fp=int(fp), fn=int(fn),
        tp=int(tp), alerts=int(fp+tp))
