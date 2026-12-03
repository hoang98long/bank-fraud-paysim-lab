"""Cấu hình và các hàm dùng chung, không chứa code huấn luyện mô hình."""
from pathlib import Path
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, roc_auc_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw/paysim.csv'
PROCESSED = ROOT / 'data/processed'
MODELS = ROOT / 'models'
OUTPUT = ROOT / 'outputs'
for folder in (RAW.parent, PROCESSED, MODELS, OUTPUT):
    folder.mkdir(parents=True, exist_ok=True)
SEED = 42
JOBS = min(4, os.cpu_count() or 1)
TYPES = ['CASH_IN', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'TRANSFER']
COLUMNS = ['step', 'type', 'amount', 'oldbalanceOrg', 'oldbalanceDest', 'isFraud']
NAMES = ['logistic', 'random_forest', 'xgboost', 'lightgbm']


def read_raw(path=RAW):
    if not path.exists():
        raise SystemExit(f'Không tìm thấy {path}. Xem README.md hoặc chạy 00_make_demo.py.')
    df = pd.read_csv(path, usecols=COLUMNS, dtype={'step':'int32', 'type':'category',
        'amount':'float32', 'oldbalanceOrg':'float32', 'oldbalanceDest':'float32', 'isFraud':'int8'})
    if df.isna().any().any() or not df['isFraud'].isin([0,1]).all() or not df['type'].isin(TYPES).all():
        raise ValueError('Dữ liệu có giá trị thiếu hoặc nhãn/loại giao dịch không hợp lệ.')
    return df


def features(df):
    """Chỉ dùng thông tin giả định sẵn có TRƯỚC khi duyệt giao dịch."""
    x = pd.DataFrame(index=df.index)
    x['hour'] = (df['step'] - 1) % 24  # Giả định step=1 là giờ đầu tiên của mô phỏng
    x['log_amount'] = np.log1p(df['amount'].clip(lower=0))
    x['log_balance_orig'] = np.log1p(df['oldbalanceOrg'].clip(lower=0))
    x['log_balance_dest'] = np.log1p(df['oldbalanceDest'].clip(lower=0))
    x['amount_to_balance'] = (df['amount'] / df['oldbalanceOrg'].clip(lower=1)).clip(0, 100)
    x['zero_balance_orig'] = (df['oldbalanceOrg'] == 0).astype(int)
    for t in TYPES:  # One-hot cố định, không học từ tập test
        x[f'type_{t}'] = (df['type'] == t).astype(int)
    return x.astype('float32')


def load_split(name):
    df = pd.read_csv(PROCESSED / f'{name}.csv')
    return df.drop(columns='isFraud').astype('float32'), df['isFraud'].astype(int)


def train_data():
    x, y = load_split('train')
    return x, y, float((y == 0).sum() / (y == 1).sum())


def save_model(model, name):
    joblib.dump(model, MODELS / f'{name}.joblib', compress=3)
    print('Saved:', MODELS / f'{name}.joblib')


def load_model(name):
    return joblib.load(MODELS / f'{name}.joblib')


def metrics(y, scores, threshold=0.5):
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(threshold=float(threshold), accuracy=accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0), ap=average_precision_score(y,scores),
        roc_auc=roc_auc_score(y,scores), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        alerts=int(fp+tp))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
