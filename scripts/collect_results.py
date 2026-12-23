"""Tum cift klasorlerindeki sonuc CSV'lerini tek pakette toplar.
Kullanim (proje kokunde):  python -I collect_results.py
Cikti: sonuclar_paketi.zip  (icinde 6 birlesik CSV + dosya_zamanlari.csv)"""
import sys, time, zipfile
from pathlib import Path
import pandas as pd

root = Path("data/genomes")
targets = {
    "baselines_all.csv": "results/baselines.csv",
    "baselines_splits_all.csv": "splits/baselines.csv",
    "standards_all.csv": "results/standards.csv",
    "standards_spread_all.csv": "results/standards_spread.csv",
    "attribution_all.csv": "results/attribution.csv",
    "stratified_eval_all.csv": "results/stratified_eval.csv",
}
stamps, out = [], []
for outname, rel in targets.items():
    frames = []
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.endswith("__screen")):
        f = d / rel
        if not f.exists():
            continue
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print("OKUNAMADI", f, e); continue
        if "pair" in df.columns:
            df = df.rename(columns={"pair": "pair_orig"})
        df.insert(0, "pair", d.name)
        frames.append(df)
        stamps.append({"pair": d.name, "dosya": rel, "satir": len(df),
                       "degistirilme": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime))})
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(outname, index=False)
        out.append(outname)
        print(outname, sum(len(x) for x in frames), "satir")
pd.DataFrame(stamps).to_csv("dosya_zamanlari.csv", index=False)
out.append("dosya_zamanlari.csv")
with zipfile.ZipFile("sonuclar_paketi.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for n in out:
        z.write(n)
print("Hazir: sonuclar_paketi.zip")
