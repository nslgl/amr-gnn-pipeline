#!/usr/bin/env python3
"""
Windows / Anaconda Prompt sürücüsü.

Linux gerektiren tek adım direnç araçlarıdır (AMRFinderPlus, TB-Profiler);
onlar Kaggle'da koşup çıktıları önbelleğe yazar. Geri kalan her şey saf
Python: bu betik onları yerelde, 4090'lı makinede çalıştırır.

Kullanım (Anaconda Prompt, proje klasöründe):
    python run_local.py              # kontrol + 06 + 07
    python run_local.py --check      # yalnızca ortam ve veri kontrolü
    python run_local.py --stages 07  # tek aşama

Beklenen klasör düzeni (Kaggle'dan gelen arşiv buraya açılır):
    data/interim/phenotypes_clean.parquet
    data/genomes/metadata.csv
    data/genomes/<tür>__<ilaç>/labels.csv
    data/genomes/<tür>__<ilaç>/features/*.parquet, *.npz
FASTA dosyalarına İHTİYAÇ YOK -- yerelde hiçbir adım onları okumuyor.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

NEED = ["pandas", "numpy", "sklearn", "pyarrow"]
STAGES = {
    "06": ["06_split.py", "--all", "--force"],
    "07": ["07_baselines.py", "--all"],
    "02b": ["02b_screen_rule.py", "--seeds", "0,1,2,3,4"],
}


def check(genomes: Path, interim: Path) -> bool:
    ok = True
    print("== paketler")
    for m in NEED:
        try:
            __import__(m)
            print(f"   ok   {m}")
        except ImportError:
            print(f"   EKSİK {m}   ->  pip install {m}")
            ok = False

    print("\n== veri")
    ph = interim / "phenotypes_clean.parquet"
    print(f"   {'ok  ' if ph.exists() else 'EKSİK'} {ph}")
    ok &= ph.exists()
    meta = genomes / "metadata.csv"
    print(f"   {'ok  ' if meta.exists() else 'EKSİK'} {meta}")

    pairs = sorted(p.parent for p in genomes.glob("*__*/labels.csv")
                   if not p.parent.name.endswith("__screen"))
    if not pairs:
        print(f"   EKSİK çift bulunamadı: {genomes}/<tür>__<ilaç>/labels.csv")
        return False
    print(f"\n== çiftler ({len(pairs)})")
    for p in pairs:
        f = p / "features"
        have = sorted(x.name for x in f.glob("*")) if f.exists() else []
        n_lab = sum(1 for _ in (p / "labels.csv").open()) - 1
        blocks = [b for b in ("amr_matrix.parquet", "amr_class_matrix.parquet",
                              "pgfam_matrix.parquet", "tbprofiler_calls.parquet")
                  if b in have]
        kmer = [x for x in have if x.startswith("kmer")]
        print(f"   {p.name:46s} {n_lab:>5} etiket  "
              f"blok: {len(blocks)}{' +kmer' if kmer else ''}")
        if not blocks:
            print(f"      UYARI: öznitelik yok -- Kaggle'dan features/ kopyalandı mı?")
            ok = False
    return ok


def run(stage: str, genomes: Path) -> int:
    cmd = [PY, "-I", str(HERE / STAGES[stage][0]), "--genomes", str(genomes)] \
        + STAGES[stage][1:]
    print(f"\n{'=' * 70}\n== {stage}  {' '.join(cmd[2:])}\n{'=' * 70}", flush=True)
    t = time.time()
    rc = subprocess.run(cmd, cwd=HERE).returncode
    print(f"\n   aşama {stage}: {'ok' if rc == 0 else f'HATA ({rc})'} "
          f"-- {(time.time() - t) / 60:.1f} dk", flush=True)
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=HERE / "data" / "genomes")
    ap.add_argument("--interim", type=Path, default=HERE / "data" / "interim")
    ap.add_argument("--stages", nargs="+", default=["06", "07"],
                    choices=sorted(STAGES))
    ap.add_argument("--check", action="store_true", help="yalnızca kontrol")
    ap.add_argument("--force", action="store_true",
                    help="kontrol başarısız olsa da devam et")
    args = ap.parse_args(argv)

    ok = check(args.genomes, args.interim)
    print("\n" + ("KONTROL GEÇTİ" if ok else "KONTROL BAŞARISIZ"))
    if args.check:
        return 0 if ok else 1
    if not ok and not args.force:
        print("Eksikleri giderin ya da --force ile devam edin.")
        return 1

    for s in args.stages:
        if run(s, args.genomes) != 0:
            print(f"\n{s} başarısız; durduruluyor.")
            return 1
    print("\nTAMAM. Sonuçlar: <çift>/baselines.csv ve folds.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
