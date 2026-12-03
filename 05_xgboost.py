"""Boosting có regularization; scale_pos_weight tính từ train đã lấy mẫu."""
from xgboost import XGBClassifier
from common import train_data, save_model, JOBS

X_train, y_train, ratio = train_data()
model = XGBClassifier(n_estimators=100,max_depth=4,learning_rate=.1,subsample=.8,
    colsample_bytree=.8,reg_lambda=1,scale_pos_weight=ratio,objective='binary:logistic',
    eval_metric='logloss',tree_method='hist',random_state=42,n_jobs=JOBS)
model.fit(X_train,y_train)
save_model(model,'xgboost')
