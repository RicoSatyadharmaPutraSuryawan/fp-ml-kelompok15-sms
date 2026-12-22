import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import learning_curve
from .config import FIG_DIR
from .evaluation import NAMES

COLORS = {"Naive Bayes (scratch)": "#2a78d6", "K-NN": "#eb6834", "K-NN + SVD": "#f2a65a", "MLP": "#2f9e6b"}


def save_figures(rows, searches, X_tr, y_tr, cv, info):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    # Gambar 3: confusion matrix tiap model.
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3))
    for ax, r in zip(axes, rows):
        cm = np.array(r["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(3), NAMES, rotation=20); ax.set_yticks(range(3), NAMES)
        ax.set_title(f"{r['model']}\nF1-makro {r['f1_macro']:.3f}", fontsize=9.5)
        ax.set_xlabel("Prediksi")
    axes[0].set_ylabel("Aktual")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_confusion.png"); plt.close(fig)

    # Gambar 2: perbandingan F1-makro CV (mean ± std) dan uji.
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(rows)); w = 0.36
    ax.bar(x - w / 2, table["cv_f1_mean"], w, yerr=table["cv_f1_std"], capsize=4, color="#b9cfe8", label="CV 5-fold (latih)")
    ax.bar(x + w / 2, table["f1_macro"], w, color=[COLORS[m] for m in table["model"]], label="Data uji")
    for i, (a, sd, b) in enumerate(zip(table["cv_f1_mean"], table["cv_f1_std"], table["f1_macro"])):
        ax.text(i - w / 2, a + sd + 0.01, f"{a:.3f}", ha="center", fontsize=8); ax.text(i + w / 2, b + 0.012, f"{b:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, table["model"]); ax.set_ylim(0.5, 1.05); ax.set_ylabel("F1-makro"); ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_f1_comparison.png"); plt.close(fig)

    # Gambar 4: pengaruh k pada K-NN (CV F1, bobot jarak vs seragam).
    res_knn = pd.DataFrame(searches["K-NN"].cv_results_)
    best_ng = searches["K-NN"].best_params_["vec__ngram_range"]
    res_knn = res_knn[res_knn["param_vec__ngram_range"].astype(str) == str(best_ng)]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for wt, c in [("uniform", "#eb6834"), ("distance", "#2a78d6")]:
        s = res_knn[res_knn["param_clf__weights"] == wt].sort_values("param_clf__n_neighbors")
        ax.errorbar(s["param_clf__n_neighbors"].astype(int), s["mean_test_score"], yerr=s["std_test_score"], marker="o",
                    capsize=3, color=c, label=f"weights={wt}")
    ax.set_xlabel("k (jumlah tetangga)"); ax.set_ylabel("F1-makro CV"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_knn_k.png"); plt.close(fig)

    # Gambar 5: learning curve (deteksi overfitting).
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
    lc_out = {}
    for ax, name in zip(axes, ["Naive Bayes (scratch)", "K-NN", "MLP"]):
        sizes, tr, va = learning_curve(searches[name].best_estimator_, X_tr, y_tr, cv=cv(), scoring="f1_macro",
                                       train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1)
        for sc, lab, c in [(tr, "Latih", "#8c8c8c"), (va, "Validasi", COLORS[name])]:
            ax.plot(sizes, sc.mean(1), marker="o", color=c, label=lab)
            ax.fill_between(sizes, sc.mean(1) - sc.std(1), sc.mean(1) + sc.std(1), color=c, alpha=0.15)
        ax.set_title(name, fontsize=10); ax.set_xlabel("Jumlah data latih")
        lc_out[name] = {"sizes": sizes.tolist(), "train": tr.mean(1).round(4).tolist(), "val": va.mean(1).round(4).tolist()}
    axes[0].set_ylabel("F1-makro"); axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_learning_curve.png"); plt.close(fig)
    info["learning_curves"] = lc_out

    # Gambar 6: kurva loss MLP dan skor validasi early stopping.
    mlp = searches["MLP"].best_estimator_.named_steps["clf"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2)); ax2 = ax.twinx()
    ax.plot(mlp.loss_curve_, color="#2f9e6b", label="Loss latih"); ax.set_xlabel("Epoch"); ax.set_ylabel("Loss latih")
    ax2.plot(mlp.validation_scores_, color="#8a4fd0", ls="--", label="Akurasi validasi"); ax2.set_ylabel("Akurasi validasi")
    ax2.spines["right"].set_visible(True)
    fig.legend(frameon=False, loc="center right", bbox_to_anchor=(0.85, 0.5))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_mlp_loss.png"); plt.close(fig)
    info["mlp_epochs"] = int(mlp.n_iter_)
