"""nitro_tani.py - K. pneumoniae nitrofurantoin icin katalog tanilamasi.
Kullanim (amr-gnn klasorunde):  python nitro_tani.py
Yazdirir: (1) amr_variant/amr_gene/amr_class bloklarinda nfs/rib/oqx/nitrofur
iceren sutunlar ve prevalans, (2) screen_rule.csv'deki nitrofurantoin satiri.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("b7", HERE / "07_baselines.py")
b7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b7)

pair = Path("data/genomes/klebsiella_pneumoniae__nitrofurantoin")
folds = b7.load_folds(pair)
y = folds.set_index("genome_id")["y"]
blocks = b7.load_blocks(pair)
print(f"genom: {len(y)}  R={int(y.sum())}  S={int((y==0).sum())}\n")
pat = ("nfs", "rib", "oqx", "nitrofur", "nitro")
for name in ("amr_variant", "amr_gene", "amr_class"):
    B = blocks.get(name)
    if B is None:
        print(f"[{name}] yok"); continue
    X = (np.nan_to_num(B.reindex(y.index).values) > 0)
    hit = [i for i, c in enumerate(B.columns) if any(p in str(c).lower() for p in pat)]
    print(f"[{name}] {B.shape[1]} sutun; eslesen: {len(hit)}")
    for i in hit:
        print(f"   {B.columns[i]:40s} R {X[y.values==1, i].mean():.3f}  S {X[y.values==0, i].mean():.3f}")
    if name == "amr_class":
        print("   sinif prevalanslari (R / S), buyukten kucuge:")
        r = pd.DataFrame({"R": X[y.values==1].mean(0), "S": X[y.values==0].mean(0)}, index=B.columns)
        print(r.sort_values("R", ascending=False).round(3).head(15).to_string())
print()
for p in (Path("data/interim/screen_rule.csv"),):
    if p.exists():
        s = pd.read_csv(p)
        m = s[s.astype(str).apply(lambda c: c.str.contains("nitrofurantoin", case=False)).any(axis=1)]
        cols = [c for c in s.columns if c in ("pair","n","pos_rate_narrow","pos_rate_broad","matched_narrow","matched_broad","katalog","pos_rate")]
        pd.set_option("display.width", 250, "display.max_colwidth", 120)
        print(m[cols].to_string())
    else:
        print(p, "yok")
