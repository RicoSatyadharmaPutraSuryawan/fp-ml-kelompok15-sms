import time
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score,
    precision_recall_fscore_support
)
from .config import LABELS

NAMES = [LABELS[i] for i in sorted(LABELS)]

def evaluate(name, model, X_te, y_te, fit_time):
    t0 = time.perf_counter(); pred = model.predict(X_te); pred_time = time.perf_counter() - t0
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_te, pred, labels=sorted(LABELS))
    spam_true, spam_pred = (np.asarray(y_te) != 0), (pred != 0)
    fp = int(((~spam_true) & spam_pred).sum()); fn = int((spam_true & ~spam_pred).sum())
    rep = classification_report(y_te, pred, target_names=NAMES, output_dict=True, zero_division=0)
    return pred, {
        "model": name, "accuracy": accuracy_score(y_te, pred), "precision_macro": p, "recall_macro": r,
        "f1_macro": f, "f1_weighted": f1_score(y_te, pred, average="weighted"),
        "recall_penipuan": rep["penipuan"]["recall"], "precision_penipuan": rep["penipuan"]["precision"],
        "f1_penipuan": rep["penipuan"]["f1-score"],
        "binary_fp_normal_flagged": fp, "binary_fn_spam_missed": fn,
        "fpr_normal": fp / int((~spam_true).sum()), "fnr_spam": fn / int(spam_true.sum()),
        "fit_time_s": fit_time, "predict_time_s": pred_time, "confusion_matrix": cm.tolist(), "report": rep,
    }

def mcnemar(y, a, b):
    a_ok, b_ok = (a == y), (b == y)
    n01, n10 = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_benar_b_salah": n01, "a_salah_b_benar": n10, "p_value": p}
