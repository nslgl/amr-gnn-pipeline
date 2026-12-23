#!/usr/bin/env python
"""
run_queue.py -- Yeniden başlatmaya dayanıklı kuyruk. Bir aşamayı (07 ya da 10)
çiftler üzerinde sırayla çalıştırır; çıktısı ZATEN güncel olan çiftleri atlar.
Bilgisayar kapanırsa aynı komutu tekrar çalıştırmak yeterli: kalınan yerden devam.

"Güncel": çıktı dosyası var VE <çift>/splits/folds.csv'den yeni.

Kullanım:
  python run_queue.py --stage 07 --all
  python run_queue.py --stage 10 --pairs klebsiella_pneumoniae__aztreonam klebsiella_pneumoniae__cefoxitin
  python run_queue.py --stage 10 --all --dry-run        (neyin çalışacağını gösterir)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STAGES = {
    "07": ("07_baselines.py", "results/baselines.csv", ["--threads", "16"]),
    "10": ("10_stratified_eval.py", "results/stratified_eval.csv", []),
}


def up_to_date(pair_dir, out_rel):
    out = pair_dir / out_rel
    folds = pair_dir / "splits" / "folds.csv"
    return out.exists() and folds.exists() and out.stat().st_mtime > folds.stat().st_mtime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=["mycobacterium_tuberculosis__ethambutol"])
    a = ap.parse_args()
    script, out_rel, extra = STAGES[a.stage]
    here = Path(__file__).resolve().parent
    names = list(a.pairs)
    if a.all:
        names += sorted(p.parent.parent.name for p in a.genomes.glob("*__*/splits/folds.csv")
                        if not p.parent.parent.name.endswith("__screen"))
    names = [n for n in dict.fromkeys(names) if n not in a.exclude]
    if not names:
        raise SystemExit("çift yok: --pairs ya da --all verin")
    todo = [n for n in names if not up_to_date(a.genomes / n, out_rel)]
    print(f"aşama {a.stage}: {len(names)} çift, {len(names) - len(todo)} güncel (atlanıyor), "
          f"{len(todo)} çalışacak", flush=True)
    for n in names:
        print(("  atla    " if n not in todo else "  ÇALIŞIR ") + n)
    if a.dry_run:
        return 0
    failed = []
    for i, n in enumerate(todo, 1):
        t0 = time.time()
        print(f"\n[{i}/{len(todo)}] {n}", flush=True)
        r = subprocess.run([sys.executable, str(here / script), "--genomes", str(a.genomes),
                            "--pair", str(a.genomes / n)] + extra)
        dt = (time.time() - t0) / 60
        print(f"  -> {'tamam' if r.returncode == 0 else 'HATA'} ({dt:.1f} dk)", flush=True)
        if r.returncode != 0:
            failed.append(n)
    print("\nBitti. Hatalı:", failed or "yok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
