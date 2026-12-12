"""Biểu đồ giảng dạy, lưu PNG và tùy chọn mở cửa sổ IDE."""
from common import OUTPUT
from config import SHOW_PLOTS
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, precision_score, recall_score


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(OUTPUT / filename, dpi=180, bbox_inches='tight')
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)


def plot_confusions(y, scores, thresholds, filename, title):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, score) in zip(axes.ravel(), scores.items()):
        t = thresholds[name]
        pred = score >= t
        p = precision_score(y, pred, zero_division=0)
        r = recall_score(y, pred, zero_division=0)
        ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1],
            display_labels=['Normal', 'Fraud'], cmap='Blues', values_format='d',
            ax=ax, colorbar=False)
        ax.set_title(f'{name} - Threshold = {t:.6g}\nPrecision = {p:.2%} | Recall = {r:.2%}')
    for ax in axes.ravel()[len(scores):]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=18)
    save_plot(fig, filename)


def plot_metrics(results, filename, title):
    metric_cols = ['accuracy', 'precision', 'recall', 'f1', 'ap', 'roc_auc']
    descriptions = ['Tỷ lệ dự đoán đúng', 'Tỷ lệ cảnh báo gian lận chính xác',
        'Khả năng phát hiện giao dịch gian lận', 'Cân bằng Precision và Recall',
        'Precision - Recall trên nhiều ngưỡng', 'Khả năng phân biệt hai lớp']
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for ax, metric, desc in zip(axes.ravel(), metric_cols, descriptions):
        values = results[metric]
        colors = ['seagreen' if v == values.max() else 'steelblue' for v in values]
        bars = ax.bar(results.model, values, color=colors)
        ax.bar_label(bars, fmt='%.4f', fontsize=12)
        ax.set_title(metric.upper(), fontsize=16, fontweight='bold')
        ax.set_ylim(0, values.max()*1.2 + .001)
        ax.tick_params(axis='x', rotation=20, labelsize=11)
        ax.set_xlabel(desc, fontsize=13, fontweight='bold', color='darkblue', labelpad=15)
        ax.grid(axis='y', alpha=.3)
    fig.suptitle(title, fontsize=22, fontweight='bold')
    save_plot(fig, filename)


def save_table(results, filename):
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'ap', 'roc_auc']
    style = (results.style.format(precision=5)
        .highlight_max(subset=metrics, color='lightgreen')
        .highlight_min(subset=['fp', 'fn'], color='lightgreen')
        .set_properties(**{'font-size':'18px','text-align':'center','padding':'12px'})
        .set_table_styles([{'selector':'th','props':[('font-size','18px'),('padding','12px')]}])
        .hide(axis='index'))
    (OUTPUT / filename).write_text('<meta charset="utf-8">'+style.to_html(), encoding='utf-8')


def teaching_plots():
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(np.eye(2, dtype=int), display_labels=['Normal','Fraud'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    for i, row in enumerate([['TN','FP'],['FN','TP']]):
        for j, label in enumerate(row):
            disp.text_[i,j].set_text(label)
            disp.text_[i,j].set_fontsize(24)
            disp.text_[i,j].set_fontweight('bold')
    ax.set_title('Confusion Matrix')
    save_plot(fig, '07_confusion_template.png')
    formulas = [r'$Accuracy=\frac{TP+TN}{TP+TN+FP+FN}$',
        r'$Precision=\frac{TP}{TP+FP}$', r'$Recall=\frac{TP}{TP+FN}$',
        r'$F1=\frac{2TP}{2TP+FP+FN}$', r'$AP=\sum_n(R_n-R_{n-1})P_n$',
        r'$TPR=\frac{TP}{TP+FN}$', r'$FPR=\frac{FP}{FP+TN}$',
        r'$ROC\ AUC=\int_0^1 TPR(FPR)\,dFPR$']
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.axis('off')
    for i, formula in enumerate(formulas):
        ax.text(.05, .93-i*.12, formula, fontsize=22, va='center')
    ax.set_title('Classification Evaluation Metrics', fontsize=22)
    save_plot(fig, '07_metric_formulas.png')
