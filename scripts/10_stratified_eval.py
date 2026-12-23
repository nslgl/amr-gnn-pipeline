#!/usr/bin/env python
"""
10_stratified_eval.py -- Öğrenilmiş model de etiket-kaynağı katmanlarında aynı
farkı gösteriyor mu?

02c, kural tabanının AUROC'unun etiket kaynağına (gönderici yazımı 'clsi' ve
'CLSI', standart yılı, yöntem) göre sistematik değiştiğini gösterdi
(ör. Kp: 'clsi' katmanı 0.94-0.95, 'CLSI' katmanı 0.65-0.76). Bu betik şunu sorar:
model de aynı katmanlarda aynı örüntüyü veriyor mu?
  * model her katmanda yüksekse  -> katalogun göremediğini yakalıyor
  * model de aynı farkı gösteriyorsa -> performans etiket kalitesiyle sınırlı

Yöntem: her model/bölme için katlar-dışı (out-of-fold) tahminler üretilir; her
genom her tohumda bir kez test katmanına düşer. Tahminler tohumlar üzerinden
ortalanır (genom başına tek skor), sonra katman içi AUROC + bootstrap GA
hesaplanır. Eşikler 02c ile aynı (n>=20, azınlık>=5).

Kullanım:
  python 10_stratified_eval.py --genomes data\\genomes --pair data\\genomes\\klebsiella_pneumoniae__aztreonam
  (hepsi için: --all)
Çıktı: <çift>/results/stratified_eval.csv
"""
import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


B7 = _load("b07", "07_baselines.py")
S02 = _load("s02c", "02c_standards.py")

# (model, blok). Parti 1/2 sonuçlarında en iyi çıkanlar + kural tabanı.
DEFAULT_MODELS = ["logreg/amr_class", "hgb/amr_gene", "hgb/pgfam",
                  "logreg/pgfam", "rule_broad/amr_class"]


def strata_for(lab, order):
    """02c ile aynı kırılımlar: ham ve normalleştirilmiş standart, yıl, yöntem."""
    lab = lab.drop_duplicates("genome_id").set_index("genome_id").reindex(order)
    out = {}
    for col, lbl in (("testing_standard", "standart_ham"),
                     ("testing_standard_year", "standart_yılı"),
                     ("method_std", "yöntem")):
        out[lbl] = (S02.clean(lab[col]) if col in lab.columns
                    else pd.Series(["bilinmiyor"] * len(lab), index=lab.index)).values
    raw = pd.Series(out["standart_ham"])
    norm = raw.astype(str).str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    out["standart"] = norm.where(norm != "BILINMIYOR", "bilinmiyor").values
    return out


def oof_scores(pred, n, spl_by_seed):
    """Tohum başına katlar-dışı skor; tohumlar üzerinden ortalama (genom başına 1)."""
    mats = []
    for _seed, spl in spl_by_seed:
        s = np.full(n, np.nan)
        for tr, te in spl:
            s[te] = pred(tr, te)
        mats.append(s)
    M = np.vstack(mats)
    return np.nanmean(M, axis=0), M


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pair", type=Path, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--schemes", nargs="+", default=["st", "random"])
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    warnings.filterwarnings("ignore")

    pairs = list(args.pair)
    if args.all:
        pairs += sorted(p.parent for p in args.genomes.glob("*__*/labels.csv")
                        if not p.parent.name.endswith("__screen"))
    if not pairs:
        raise SystemExit("--pair ya da --all verin")

    for pair_dir in pairs:
        name = pair_dir.name
        antibiotic = name.split("__")[1]
        folds = B7.load_folds(pair_dir)
        blocks = B7.load_blocks(pair_dir)
        blocks.pop("tbp_calls", None)
        common = set.intersection(*(set(b.index) for b in blocks.values())) & \
            set(folds["genome_id"])
        f, evals = B7.splits_from_folds(folds, common)
        order = f["genome_id"].tolist()
        y = f["y"].values.astype(int)
        n = len(y)
        lab = pd.read_csv(pair_dir / "labels.csv", dtype=str)
        strata = strata_for(lab, order)
        print(f"\n{'=' * 72}\n[{name}] {n} genom (R={y.sum()}, S={n - y.sum()})", flush=True)

        rows = []
        for sc in [s for s in args.schemes if s in evals]:
            for mb in args.models:
                mname, bname = mb.split("/")
                if bname not in blocks:
                    continue
                if mname.startswith("rule"):
                    pred, cols = B7.rule_predict(blocks["amr_class"].reindex(order),
                                                 antibiotic, mname.split("_")[1])
                    if pred is None:
                        continue
                else:
                    X = blocks[bname].reindex(order).values.astype(np.float32)
                    pred = B7.sk_predict(mname, X, y, args.seed)
                score, M = oof_scores(pred, n, evals[sc])
                ok = np.isfinite(score)
                for dim, g in strata.items():
                    t = S02.stratum_auroc(y[ok], score[ok], np.asarray(g, dtype=object)[ok])
                    t.insert(0, "kırılım", dim)
                    t.insert(0, "model", mb)
                    t.insert(0, "bölme", sc)
                    rows.append(t)
                print(f"  {sc:7s} {mb:24s} tamam", flush=True)
        if not rows:
            print("  çalıştırılacak model yok")
            continue
        res = pd.concat(rows, ignore_index=True)
        res.insert(0, "pair", name)
        (pair_dir / "results").mkdir(exist_ok=True)
        res.to_csv(pair_dir / "results" / "stratified_eval.csv", index=False)

        pd.set_option("display.width", 220)
        for sc in [s for s in args.schemes if s in evals]:
            for dim in ("standart_ham", "standart_yılı", "yöntem"):
                r = res[(res["bölme"] == sc) & (res["kırılım"] == dim) & res["auroc"].notna()]
                if r.empty:
                    continue
                piv = r.pivot_table(index=["katman", "n", "azınlık"], columns="model",
                                    values="auroc").round(3)
                print(f"\n  --- bölme={sc}  kırılım={dim} (katman içi AUROC, tohum-ortalamalı) ---")
                print(piv.to_string())
        print(f"\n  -> {pair_dir / 'results' / 'stratified_eval.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
