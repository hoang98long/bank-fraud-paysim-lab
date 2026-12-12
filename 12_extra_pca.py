"""Thực nghiệm PCA tùy chọn, không thay đổi bundle."""
from config import RUN_EXTRA
from common import load_split, load_model
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.base import clone
from sklearn.metrics import average_precision_score

if RUN_EXTRA:
    X_train,y_train = load_split('train')
    X_val,y_val = load_split('val')
    lr = load_model('logistic')
    scaler = MinMaxScaler().fit(X_train)
    print('MinMax sample:', scaler.transform(X_val.head()))
    model = make_pipeline(StandardScaler(), PCA(n_components=.95), clone(lr[-1]))
    model.fit(X_train,y_train)
    print('PCA dimensions:', model[1].n_components_)
    print('AP PCA:', average_precision_score(y_val, model.predict_proba(X_val)[:,1]))
    print('AP without PCA:', average_precision_score(y_val, lr.predict_proba(X_val)[:,1]))
else:
    print('Bật RUN_EXTRA trong config.py để thử PCA.')
