"""Cấu hình chung: chỉnh trực tiếp trong IDE."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
USE_DEMO = False  # True: chạy dữ liệu tự sinh; False: dùng CSV PaySim
CSV_PATH = ROOT / 'data/raw/paysim.csv'  # sửa đường dẫn nếu cần
SEED = 42
JOBS = 4
TRAIN_NEG = 100_000  # 0: giữ toàn bộ Train
CLIP_QUANTILE = None  # None: không clipping; thử 0.999 hoặc 0.99
USE_WEIGHT = True

# Chính sách lựa chọn model / threshold (chỉ dùng Validation)
MODEL_CHOICE = 'auto'  # auto, logistic, random_forest, xgboost, lightgbm
SELECT_BY = 'cost'  # cost hoặc ap (khi MODEL_CHOICE = auto)
COST_FP = 1.0
COST_FN = 50.0
MIN_RECALL = 0.80
MANUAL_THRESHOLD = None  # None: tối ưu theo cost; ví dụ 0.5: ngưỡng thủ công

SHAP_SAMPLES = 300
BACKGROUND_SAMPLES = 100
RUN_FINAL_TEST = False  # True chỉ sau khi đã chốt model và threshold

# Tách kết quả demo và PaySim để tránh nhầm lẫn
MODE = 'demo' if USE_DEMO else 'paysim'
RAW = ROOT / 'data/demo/demo.csv' if USE_DEMO else Path(CSV_PATH)
WORK = ROOT / 'runs' / MODE
PROCESSED = WORK / 'processed'
MODELS = WORK / 'models'
OUTPUT = WORK / 'outputs'
BUNDLE = MODELS / 'selected_model.joblib'

# Tiến trình huấn luyện và biểu đồ
SHOW_PROGRESS = True
LOG_PERIOD = 10  # 1: mỗi vòng boosting
SHOW_PLOTS = False  # True: mở cửa sổ Matplotlib khi chạy IDE
RUN_EXTRA = False  # PCA tùy chọn
