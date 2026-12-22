"""Yayin deposu klasorunu hazirlar (GitHub/Zenodo icin).
Calistir: amr-gnn klasorunde (e_env acik):  python repo_hazirla.py
Cikti: ..\\amr-eval-release  (ham genomlar, parquet ve buyuk dosyalar HARIC)."""
import shutil, sys
from pathlib import Path
SRC = Path.cwd()
DST = SRC.parent / "amr-eval-release"
MAXMB = 50
skipped = []
def cp(src, dst):
    src = Path(src)
    if not src.is_file():
        return
    mb = src.stat().st_size / 1e6
    if mb > MAXMB:
        skipped.append((str(src), round(mb, 1))); return
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
if DST.exists():
    sys.exit(f"{DST} zaten var; silip tekrar calistirin.")
# paket dosyalari (bu scriptin yanindaki README, LICENSE vb.)
for n in ["README.md", "LICENSE", ".gitignore", "CITATION.cff", "requirements.txt"]:
    cp(SRC / n, DST / n)
cp(SRC / "make_figs.py", DST / "figures" / "make_figs.py")
# betikler (GNN/graf adimi makaleye girmiyor)
skip_scripts = {"05_build_graphs.py", "prune_cache.py", "repo_hazirla.py", "surum_bilgisi.py"}
for f in SRC.glob("*.py"):
    if f.name not in skip_scripts and f.name != "make_figs.py":
        cp(f, DST / "scripts" / f.name)
for pat in ["pairs*.txt", "devam.bat"]:
    for f in SRC.glob(pat):
        cp(f, DST / "scripts" / f.name)
# veri: metaveri, manifest, tarama
g = SRC / "data" / "genomes"
cp(g / "metadata.csv", DST / "data" / "metadata.csv")
cp(g / "manifest.csv", DST / "data" / "manifest.csv")
cp(g / "features" / "tool_versions.json", DST / "data" / "tool_versions.json")
cp(SRC / "data" / "interim" / "screen_rule.csv", DST / "data" / "screen_rule.csv")
# cift bazli: donmus katlamalar, protokol, surumler, sonuclar
for pd_ in sorted(g.glob("*__*")):
    if not pd_.is_dir(): continue
    out = DST / "pairs" / pd_.name
    cp(pd_ / "splits" / "protocol.json", out / "protocol.json")
    cp(pd_ / "splits" / "folds.csv", out / "folds.csv")
    cp(pd_ / "features" / "versions.json", out / "versions.json")
    for f in (pd_ / "results").glob("*.csv") if (pd_ / "results").is_dir() else []:
        cp(f, out / "results" / f.name)
    for f in (pd_ / "splits").glob("baselines*.csv") if (pd_ / "splits").is_dir() else []:
        cp(f, out / "splits_results" / f.name)
# toplu sonuclar (collect_results ciktisi) ve figurler
for d_ in ["sonuclar_paketi", "sonuclar", "results"]:
    for f in (SRC / d_).glob("*.csv") if (SRC / d_).is_dir() else []:
        cp(f, DST / "results" / f.name)
for f in (SRC / "figures").glob("*") if (SRC / "figures").is_dir() else []:
    cp(f, DST / "figures" / f.name)
tot = sum(p.stat().st_size for p in DST.rglob("*") if p.is_file()) / 1e6
n = sum(1 for p in DST.rglob("*") if p.is_file())
print(f"Hazir: {DST}  ({n} dosya, {tot:.1f} MB)")
if skipped:
    print("Cok buyuk oldugu icin ATLANAN dosyalar:")
    for s in skipped: print("  ", s)
print("Simdi: cd", DST, "ve git komutlarini calistirin.")
