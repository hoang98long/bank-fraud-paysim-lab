"""Bagging, chọn đặc trưng ngẫu nhiên, giới hạn độ sâu."""
from sklearn.ensemble import RandomForestClassifier
from config import SHOW_PROGRESS, LOG_PERIOD
from common import train_data, save_model, SEED, USE_WEIGHT, JOBS

X_train, y_train, _ = train_data()
class_weight = 'balanced' if USE_WEIGHT else None
model = RandomForestClassifier(n_estimators=60,max_depth=12,min_samples_leaf=5,
    max_features='sqrt',class_weight=class_weight,random_state=SEED,n_jobs=JOBS, verbose=2 if SHOW_PROGRESS else 0)
model.fit(X_train,y_train)
save_model(model,'random_forest')
