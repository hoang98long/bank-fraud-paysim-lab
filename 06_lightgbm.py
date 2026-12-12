"""Histogram-based boosting, leaf-wise tree growth."""
from lightgbm import LGBMClassifier, log_evaluation
from config import SHOW_PROGRESS, LOG_PERIOD
from common import load_split, train_data, save_model, JOBS, SEED

X_train, y_train, ratio = train_data()
model = LGBMClassifier(n_estimators=100,num_leaves=15,max_depth=5,learning_rate=.05,
    scale_pos_weight=ratio,random_state=SEED,n_jobs=JOBS,verbosity=-1)
X_val, y_val = load_split('val')
model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)],
    eval_names=['train', 'val'], eval_metric='binary_logloss',
    callbacks=[log_evaluation(LOG_PERIOD if SHOW_PROGRESS else 0)])
save_model(model,'lightgbm')
