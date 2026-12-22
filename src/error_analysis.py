import pandas as pd
from .config import LABELS, RESULTS_DIR


def save_errors(idx_te, y_te, preds, info):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    err = pd.DataFrame({"id_sampel": idx_te, "label": y_te})
    for name, p in preds.items():
        err[name] = p
    wrong = err[(err[list(preds)] != err["label"].values[:, None]).any(axis=1)].copy()
    wrong["n_model_salah"] = (wrong[list(preds)] != wrong["label"].values[:, None]).sum(axis=1)
    for c in ["label", *preds]:
        wrong[c] = wrong[c].map(LABELS)
    wrong.sort_values("n_model_salah", ascending=False).to_csv(RESULTS_DIR / "error_analysis.csv", index=False)
    info["errors"] = {name: int((p != y_te).sum()) for name, p in preds.items()}
    info["errors_all_models"] = int((wrong["n_model_salah"] == len(preds)).sum())
