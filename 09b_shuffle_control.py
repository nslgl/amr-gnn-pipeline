"""09b_shuffle_control.py - karisik etiket kontrolunu K permutasyonla tekrarlar.

Her (cift, katman) icin egitim etiketleri K kez farkli permutasyonla
karistirilir (test etiketleri gercek). Beklenen: AUROC ~0.5.
Cikti: <cift>/results/shuffle_control.csv ve ekranda ozet.
Kullanim (09_attribution.py ile ayni klasorden):
  python 09b_shuffle_control.py --pair data\\genomes\\<cift_klasoru> ... --k 20
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from amr_common import evaluate_splits  # noqa: E402
import importlib.util  # noqa: E402


def _load07():
    spec = importlib.util.spec_from_file_location("baselines07", HERE / "07_baselines.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", type=Path, nargs="+", required=True)
    ap.add_argument("--schemes", nargs="+", default=["random", "st"])
    ap.add_argument("--block", default="amr_class")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    b7 = _load07()
    allrows = []
    for pair_dir in args.pair:
        name = pair_dir.name
        folds = b7.load_folds(pair_dir)
        blocks = b7.load_blocks(pair_dir)
        blocks.pop("tbp_calls", None)
        if args.block not in blocks:
            print(f"[{name}] {args.block} blogu yok, atlaniyor")
            continue
        B = blocks[args.block]
        common = set(B.index) & set(folds["genome_id"])
        f, evals = b7.splits_from_folds(folds, common)
        y = f["y"].values.astype(int)
        X = B.reindex(f["genome_id"].tolist()).values.astype(np.float32)
        idx = list(range(X.shape[1]))
        rows = []
        for sc in [s for s in args.schemes if s in evals]:
            for k in range(args.k):
                def predict(tr, te, k=k):
                    ytr = np.random.RandomState(1000 + k).permutation(y[tr])
                    if len(np.unique(ytr)) < 2:
                        return np.full(len(te), float(ytr.mean()))
                    m = b7.make_model("logreg", len(idx), args.seed)
                    m.fit(X[tr][:, idx], ytr)
                    return m.predict_proba(X[te][:, idx])[:, 1]
                vals = []
                for _s, spl in evals[sc]:
                    df = evaluate_splits(y, spl, predict)
                    vals.extend(df["auroc"].dropna().tolist())
                rows.append(dict(pair=name, scheme=sc, perm=k,
                                 auroc=float(np.mean(vals)) if vals else np.nan))
        res = pd.DataFrame(rows)
        out = pair_dir / "results"
        out.mkdir(exist_ok=True)
        res.to_csv(out / "shuffle_control.csv", index=False)
        allrows.append(res)
        for sc, g in res.groupby("scheme"):
            a = g.auroc.dropna()
            print(f"[{name}] {sc}: mean {a.mean():.3f}  SD {a.std():.3f}  "
                  f"range {a.min():.3f}-{a.max():.3f}  (K={len(a)})")
    if allrows:
        allr = pd.concat(allrows)
        allr.to_csv("shuffle_control_all.csv", index=False)
        print("\nOZET (tum ciftler):")
        for sc, g in allr.groupby("scheme"):
            m = g.groupby("pair").auroc.mean()
            print(f"  {sc}: cift ortalamalari {m.min():.3f}-{m.max():.3f}; "
                  f"tum permutasyonlar {g.auroc.min():.3f}-{g.auroc.max():.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
