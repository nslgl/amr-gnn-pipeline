"""
Ortak değerlendirme fonksiyonları. 06 (baseline'lar) ve 08 (modeller) AYNI
fonksiyonları kullanır; protokol tek yerde tanımlı kalsın.

Kural: metrikler KATMAN BAŞINA hesaplanır ve ortalanır. Tahminleri katmanlar
arasında birleştirip tek AUROC hesaplamak, katmanların R oranı farklıyken
(gruplu bölmede kaçınılmaz) yanıltıcı sonuç verir: her katmana sabit tahmin
veren bir baseline 0,5 yerine 0,27 gibi değerler alabilir.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score


def fold_metrics(y_true, score, threshold=0.5):
    """Tek katman. Tek sınıflı katmanda AUROC/AUPRC tanımsız -> NaN."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    out = {"n": len(y_true), "n_R": int(y_true.sum()),
           "prevalence": float(y_true.mean()) if len(y_true) else np.nan}
    if len(np.unique(y_true)) < 2:
        out.update(auroc=np.nan, auprc=np.nan, mcc=np.nan)
        return out
    out["auroc"] = float(roc_auc_score(y_true, score))
    out["auprc"] = float(average_precision_score(y_true, score))
    out["mcc"] = float(matthews_corrcoef(y_true, (score >= threshold).astype(int)))
    return out


def evaluate_splits(y, splits, predict):
    """
    splits: [(train_idx, test_idx), ...]
    predict(train_idx, test_idx) -> test için skorlar
    Döndürür: katman başına metrik tablosu.
    """
    rows = []
    for i, (tr, te) in enumerate(splits):
        m = fold_metrics(y[te], predict(tr, te))
        m["fold"] = i
        rows.append(m)
    return pd.DataFrame(rows)


def summarize(per_fold):
    """Katman tablosundan ortalama ± std; tanımsız katman sayısını da raporla."""
    s = {}
    for k in ("auroc", "auprc", "mcc"):
        v = per_fold[k].dropna()
        s[f"{k}_mean"] = float(v.mean()) if len(v) else np.nan
        s[f"{k}_std"] = float(v.std(ddof=0)) if len(v) else np.nan
    s["n_folds"] = len(per_fold)
    s["n_folds_undefined"] = int(per_fold["auroc"].isna().sum())
    s["prevalence_mean"] = float(per_fold["prevalence"].mean())
    return s


def fmt(mean, std):
    return "   -   " if pd.isna(mean) else f"{mean:.3f}±{std:.2f}"
