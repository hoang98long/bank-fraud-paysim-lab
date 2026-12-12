"""Boosting có regularization; scale_pos_weight tính từ train đã lấy mẫu."""
from xgboost import XGBClassifier
from config import SHOW_PROGRESS, LOG_PERIOD
from common import load_split, train_data, save_model, JOBS, SEED

X_train, y_train, ratio = train_data()
model = XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.1,subsample=.8,
    colsample_bytree=.8,reg_lambda=1,scale_pos_weight=ratio,objective='binary:logistic',
    eval_metric='logloss',tree_method='hist',random_state=SEED,n_jobs=JOBS)
X_val, y_val = load_split('val')
model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=LOG_PERIOD if SHOW_PROGRESS else False)
save_model(model,'xgboost')
