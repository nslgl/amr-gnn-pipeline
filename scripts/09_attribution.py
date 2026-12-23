#!/usr/bin/env python
"""
09_attribution.py -- Yüksek AUROC mekanizma mı, eşlik eden direnç mi?

07'de bir model (özellikle amr_class üzerinde logreg) kural tabanını büyük farkla
geçtiğinde, bunun ilacın gerçek mekanizmasından mı yoksa EŞLİK EDEN dirençten
(başka sınıfların genleri, plazmit paketleri, soy) mı geldiğini ayırmak için
küçük bir ablasyon seti:

  tam           : amr_class üzerinde logreg (07'deki ile aynı model)
  yalniz_ilac   : yalnızca ilaçla eşleşen sınıf sütunları (kural tabanının girdisi)
  ilac_haric    : ilaçla eşleşen sütunlar ÇIKARILMIŞ -> kalan sinyal eşlik eden
                  direnç/soydur
  yuk           : öğrenmesiz skor = bulunan direnç sınıfı sayısı ("direnç yükü")
  karisik_etiket: etiketler eğitimde karıştırılmış (≈0.5 olmalı; boru hattı sağlığı)
  birini_cikar  : her sınıf tek tek çıkarılır, AUROC düşüşü (tam - çıkarılmış)
  tek_sinif     : her sınıf tek başına, öğrenmesiz AUROC (yön: 1 = o sınıf R'yi öngörür)

Aynı katmanlar (folds.csv) kullanılır; katman başına ortalama tohum x kat üzerindendir.
Çıktı: <çift>/results/attribution.csv (+ ekrana özet)

Kullanım:
  python 09_attribution.py --genomes data\\genomes --pair data\\genomes\\klebsiella_pneumoniae__nitrofurantoin
"""
import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from amr_common import evaluate_splits, summarize  # noqa: E402


def _load07():
    spec = importlib.util.spec_from_file_location("baselines07", HERE / "07_baselines.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def mean_auc(y, spl_by_seed, predict):
    """Tohum x kat üzerinden ortalama AUROC (tanımsız katmanlar atlanır)."""
    vals = []
    for _seed, spl in spl_by_seed:
        df = evaluate_splits(y, spl, predict)
        vals.extend(df["auroc"].dropna().tolist())
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (np.nan, np.nan, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pair", type=Path, nargs="+", required=True)
    ap.add_argument("--schemes", nargs="+", default=["random", "st"])
    ap.add_argument("--block", default="amr_class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    b7 = _load07()

    for pair_dir in args.pair:
        name = pair_dir.name
        antibiotic = name.split("__")[1]
        folds = b7.load_folds(pair_dir)
        blocks = b7.load_blocks(pair_dir)
        blocks.pop("tbp_calls", None)
        if args.block not in blocks:
            print(f"[{name}] {args.block} bloğu yok, atlanıyor")
            continue
        B = blocks[args.block]
        common = set(B.index) & set(folds["genome_id"])
        f, evals = b7.splits_from_folds(folds, common)
        order = f["genome_id"].tolist()
        y = f["y"].values.astype(int)
        X = B.reindex(order).values.astype(np.float32)
        cols = list(B.columns)
        schemes = [s for s in args.schemes if s in evals]
        print(f"\n[{name}] {len(y)} genom (R={y.sum()}, S={len(y)-y.sum()}), "
              f"{len(cols)} sınıf sütunu, katmanlar: {schemes}")

        keys = sorted(set(b7.rule_keys(antibiotic, "narrow")) |
                      set(b7.rule_keys(antibiotic, "broad")))
        drug_idx = [i for i, c in enumerate(cols) if any(k in b7._norm(c) for k in keys)]
        print(f"  ilaçla eşleşen sütunlar ({len(drug_idx)}): {[cols[i] for i in drug_idx]}")

        def lr(idx, shuffle=False):
            idx = list(idx)
            def predict(tr, te):
                if not idx or len(np.unique(y[tr])) < 2:
                    return np.full(len(te), float(y[tr].mean()))
                ytr = y[tr]
                if shuffle:
                    ytr = np.random.RandomState(args.seed).permutation(ytr)
                m = b7.make_model("logreg", len(idx), args.seed)
                m.fit(X[tr][:, idx], ytr)
                return m.predict_proba(X[te][:, idx])[:, 1]
            return predict

        burden = (np.nan_to_num(X) > 0).sum(axis=1).astype(float)

        def burden_pred(tr, te):
            return burden[te]

        all_idx = list(range(len(cols)))
        nodrug = [i for i in all_idx if i not in drug_idx]
        rows = []
        for sc in schemes:
            sp = evals[sc]
            def add(kind, label, fn):
                m, s, n = mean_auc(y, sp, fn)
                rows.append(dict(pair=name, scheme=sc, deney=kind, ayrıntı=label,
                                 auroc=m, sd=s, n_kat=n))
            add("tam", "tüm sınıflar", lr(all_idx))
            if drug_idx:
                add("yalniz_ilac", ",".join(cols[i] for i in drug_idx), lr(drug_idx))
            add("ilac_haric", f"{len(nodrug)} sütun", lr(nodrug))
            add("yuk", "bulunan sınıf sayısı", burden_pred)
            add("karisik_etiket", "eğitimde etiketler karıştırıldı", lr(all_idx, True))
            varcols = [i for i in all_idx if np.nanstd(X[:, i]) > 0]
            for i in varcols:
                add("birini_cikar", cols[i], lr([j for j in all_idx if j != i]))
                xi = np.nan_to_num(X[:, i])
                def single(tr, te, xi=xi):
                    return xi[te]
                add("tek_sinif", cols[i], single)

        res = pd.DataFrame(rows)
        full = res[res.deney == "tam"].set_index("scheme").auroc
        d = res[res.deney == "birini_cikar"].copy()
        d["dusus"] = d.apply(lambda r: full[r.scheme] - r.auroc, axis=1)
        res = res.merge(d[["scheme", "deney", "ayrıntı", "dusus"]],
                        on=["scheme", "deney", "ayrıntı"], how="left")
        # tek sınıf için yaygınlık (R ve S içinde)
        prev = []
        for i, c in enumerate(cols):
            xi = np.nan_to_num(X[:, i]) > 0
            prev.append(dict(ayrıntı=c, yaygin_R=float(xi[y == 1].mean()),
                             yaygin_S=float(xi[y == 0].mean()) if (y == 0).any() else np.nan))
        res = res.merge(pd.DataFrame(prev), on="ayrıntı", how="left")
        out = pair_dir / "results"
        out.mkdir(exist_ok=True)
        res.to_csv(out / "attribution.csv", index=False)

        pd.set_option("display.width", 200, "display.max_colwidth", 60)
        for sc in schemes:
            r = res[res.scheme == sc]
            print(f"\n  === katman: {sc} (tohum x kat ortalaması) ===")
            for kind in ("tam", "yalniz_ilac", "ilac_haric", "yuk", "karisik_etiket"):
                g = r[r.deney == kind]
                if len(g):
                    x = g.iloc[0]
                    print(f"    {kind:15s} AUROC {x.auroc:.3f} ± {x.sd:.2f}   ({x.ayrıntı})")
            g = r[r.deney == "birini_cikar"].sort_values("dusus", ascending=False).head(8)
            print("    en çok düşüren sınıflar (tam - çıkarılmış):")
            for _, x in g.iterrows():
                print(f"      {x.ayrıntı:28s} düşüş {x.dusus:+.3f}   "
                      f"yaygınlık R {x.yaygin_R:.2f} / S {x.yaygin_S:.2f}")
            g = r[r.deney == "tek_sinif"].copy()
            g["fark"] = (g.auroc - 0.5).abs()
            g = g.sort_values("fark", ascending=False).head(6)
            print("    tek başına en ayırıcı sınıflar (AUROC; 0.5=ayırmaz):")
            for _, x in g.iterrows():
                print(f"      {x.ayrıntı:28s} AUROC {x.auroc:.3f}   "
                      f"yaygınlık R {x.yaygin_R:.2f} / S {x.yaygin_S:.2f}")
        print(f"\n  -> {out / 'attribution.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
