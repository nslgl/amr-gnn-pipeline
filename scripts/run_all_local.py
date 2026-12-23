#!/usr/bin/env python3
"""
AMR-GNN: uçtan uca YEREL boru hattı (Windows / Anaconda Prompt).

Neyi koşar:
    03  hedef çiftlerin genomlarını indirir (FASTA + GFF + protein aileleri)
    04  pgfam  -- pangenom, BV-BRC protein ailelerinden (araç gerekmez)
    04  kmer   -- kanonik k-mer sayımları (saf numpy)
    06  bölme protokolü (rastgele / ST / soy / proje / ülke / zaman)
    07  baseline matrisi (kural tabanları + logreg + HGB + Mash)

Neyi KOŞMAZ ve neden:
    04 resistome -- AMRFinderPlus ve TB-Profiler yalnızca Linux'ta çalışır
    (bioconda Windows paketi üretmiyor, WSL kurulamıyor). Onların çıktısı
    Kaggle'da bir kez üretilip önbelleğe alındı; burada okunur.
    Bu yüzden çiftler VARSAYILAN OLARAK profili olan genomlarla sınırlanır
    (--no-restrict-profiled ile kapatılabilir, ama o zaman aynı çift içinde
    profilli/profilsiz karışımı olur -- tavsiye edilmez).

Kullanım:
    python run_all_local.py --check          # ortam + veri kontrolü
    python run_all_local.py                  # hepsi, sırayla
    python run_all_local.py --stages 06 07   # yalnızca bunlar
    python run_all_local.py --workers 16     # indirme paralelliği

Her aşama kaldığı yerden devam eder: 03 genom önbelleğine, 04 öznitelik
dosyalarına bakar. Kesilirse aynı komut yeterlidir.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
ORDER = ["03", "04r", "04f", "04k", "06", "07", "05", "02c"]
NEED_PKG = ["pandas", "numpy", "sklearn", "pyarrow", "requests"]


def read_pairs(path: Path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.rsplit("  ", 1)
        if len(parts) != 2:
            raise SystemExit(f"{path}: satır okunamadı -> {line!r}")
        out.append((parts[0].strip(), parts[1].strip()))
    if not out:
        raise SystemExit(f"{path} boş")
    return out


def slug(s):
    import re
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def pair_dir(genomes: Path, sp, ab):
    return genomes / f"{slug(sp)}__{slug(ab)}"


def run(args_list, label):
    print(f"\n{'=' * 72}\n== {label}\n{'=' * 72}", flush=True)
    t = time.time()
    rc = subprocess.run([PY, "-I", *args_list], cwd=HERE).returncode
    dt = (time.time() - t) / 60
    print(f"\n   -> {label}: {'ok' if rc == 0 else f'HATA (rc={rc})'}  {dt:.1f} dk",
          flush=True)
    return rc


def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f} {u}"
        n /= 1024


def check(genomes: Path, interim: Path, pairs):
    ok = True
    print("== paketler")
    for m in NEED_PKG:
        try:
            __import__(m)
            print(f"   ok    {m}")
        except ImportError:
            print(f"   EKSİK {m}   ->  pip install {m}")
            ok = False

    print("\n== veri")
    ph = interim / "phenotypes_clean.parquet"
    print(f"   {'ok   ' if ph.exists() else 'EKSİK'} {ph}")
    ok &= ph.exists()

    feat = genomes / "features"
    amr = len(list((feat / "amrfinder").glob("*.tsv"))) if (feat / "amrfinder").exists() else 0
    tbp = len(list((feat / "tbprofiler").glob("*.json"))) if (feat / "tbprofiler").exists() else 0
    print(f"   direnç profili: amrfinder {amr}, tbprofiler {tbp}")
    if amr + tbp == 0:
        print("   EKSİK  Kaggle'dan features/amrfinder ve features/tbprofiler kopyalanmalı")
        ok = False
    tv = feat / "tool_versions.json"
    print(f"   {'ok   ' if tv.exists() else 'UYARI'} {tv.name}"
          + ("" if tv.exists() else "  (sürüm denetimi referanssız kalır)"))

    print("\n== çiftler")
    for sp, ab in pairs:
        d = pair_dir(genomes, sp, ab)
        lab = d / "labels.csv"
        n = (sum(1 for _ in lab.open(encoding="utf-8")) - 1) if lab.exists() else 0
        blocks = []
        if (d / "features").exists():
            for fn, tag in (("amr_matrix.parquet", "amr"),
                            ("pgfam_matrix.parquet", "pgfam"),
                            ("tbprofiler_calls.parquet", "tbp_calls")):
                if (d / "features" / fn).exists():
                    blocks.append(tag)
            if list((d / "features").glob("kmer*.npz")):
                blocks.append("kmer")
        print(f"   {d.name:50s} {n:>5} etiket   {'+'.join(blocks) or '(öznitelik yok)'}")

    try:
        total, used, free = shutil.disk_usage(genomes if genomes.exists() else HERE)
        print(f"\n== disk: {human(free)} boş / {human(total)}")
        if free < 40 * 1024 ** 3:
            print("   UYARI: 40 GB'tan az boş alan; FASTA indirme sıkışabilir.")
    except OSError:
        pass
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=HERE / "data" / "genomes")
    ap.add_argument("--interim", type=Path, default=HERE / "data" / "interim")
    ap.add_argument("--pairs", type=Path, default=HERE / "pairs.txt")
    ap.add_argument("--stages", nargs="+", default=ORDER,
                    choices=ORDER, help=f"varsayılan: {' '.join(ORDER)}")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="kontrol başarısız olsa da devam et")
    ap.add_argument("--workers", type=int, default=12, help="03 indirme paralelliği")
    ap.add_argument("--jobs", type=int, default=0, help="04 eşzamanlı genom (0=otomatik)")
    ap.add_argument("--threads", type=int, default=0, help="04 iş parçacığı (0=otomatik)")
    ap.add_argument("-n", type=int, default=0, help="çift başına genom üst sınırı (0=hepsi)")
    ap.add_argument("--no-restrict-profiled", dest="restrict", action="store_false",
                    help="profilsiz genomları da indir (TAVSİYE EDİLMEZ)")
    ap.set_defaults(restrict=True)
    args = ap.parse_args(argv)

    ncpu = os.cpu_count() or 4
    jobs = args.jobs or max(1, ncpu // 4)
    threads = args.threads or max(1, ncpu // jobs)
    pairs = read_pairs(args.pairs)

    print(f"çekirdek={ncpu}  jobs={jobs}  threads={threads}  çift={len(pairs)}")
    ok = check(args.genomes, args.interim, pairs)
    print("\n" + ("KONTROL GEÇTİ" if ok else "KONTROL BAŞARISIZ"))
    if args.check:
        return 0 if ok else 1
    if not ok and not args.force:
        print("Eksikleri giderin ya da --force ile devam edin.")
        return 1

    t0 = time.time()
    G = str(args.genomes)

    if "03" in args.stages:
        for sp, ab in pairs:
            cmd = ["03_fetch_genomes.py", "--species", sp, "-a", ab,
                   "-n", str(args.n), "--out", G, "--workers", str(args.workers)]
            if args.restrict:
                cmd.append("--restrict-profiled")
            if run(cmd, f"03  {sp} x {ab}") != 0:
                return 1

    if "04r" in args.stages:
        # Direnç MATRİSLERİ önbellekteki araç çıktılarından kurulur.
        # --rebuild-only: AMRFinderPlus/TB-Profiler ÇALIŞTIRILMAZ, yalnızca
        # Kaggle'da üretilmiş TSV/JSON'lar okunur -- Windows'ta çalışır.
        # Bu adım atlanırsa amr_variant/amr_gene/amr_class blokları ve
        # dolayısıyla KURAL TABANI baseline'ları hiç kurulmaz.
        if run(["04_build_features.py", "--genomes", G, "--all",
                "--features", "resistome", "--rebuild-only"],
               "04r  direnç matrisleri (önbellekten)") != 0:
            return 1

    if "04f" in args.stages:
        if run(["04_build_features.py", "--genomes", G, "--all",
                "--features", "pgfam"], "04f  pangenom (BV-BRC protein aileleri)") != 0:
            return 1

    if "04k" in args.stages:
        if run(["04_build_features.py", "--genomes", G, "--all",
                "--features", "kmer", "--threads", str(threads),
                "--jobs", str(jobs)], "04k  k-mer") != 0:
            return 1

    if "06" in args.stages:
        if run(["06_split.py", "--genomes", G, "--all", "--force",
                "--seeds", "0", "1", "2", "3", "4"],
               "06  bölme protokolü") != 0:
            return 1

    if "07" in args.stages:
        if run(["07_baselines.py", "--genomes", G, "--all",
                "--threads", str(ncpu)], "07  baseline matrisi") != 0:
            return 1

    if "02c" in args.stages:
        # Etiket heterojenliği: 07'de ülke ekseninde AUROC 0,5'in altına
        # düştü; bu bir model sorunu değil, etiketin tanımının katmanlar
        # arasında değişmesi olabilir. Katman içi AUROC bunu gösterir.
        if run(["02c_standards.py", "--genomes", G, "--all"],
               "02c etiket heterojenliği (standart / yöntem / ülke)") != 0:
            return 1

    if "05" in args.stages:
        # Graf kurulumu baseline'lardan SONRA: önce kataloğun ve klasik
        # modellerin nerede durduğunu bilmek, graf tasarımını değerlendirmek
        # için gerekli. torch gerektirmez, CPU'da koşar.
        if run(["05_build_graphs.py", "--genomes", G, "--all"],
               "05  izolat grafları") != 0:
            return 1

    print(f"\nTOPLAM: {(time.time() - t0) / 60:.1f} dk")
    print("Sonuçlar: <çift>/results/baselines.csv, <çift>/splits/folds.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
