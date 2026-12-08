"""Histogram-based boosting, leaf-wise tree growth."""
from lightgbm import LGBMClassifier
from common import train_data, save_model, JOBS, SEED

X_train, y_train, ratio = train_data()
model = LGBMClassifier(n_estimators=100,num_leaves=15,max_depth=5,learning_rate=.05,
    scale_pos_weight=ratio,random_state=SEED,n_jobs=JOBS,verbosity=-1)
model.fit(X_train,y_train)
save_model(model,'lightgbm')
