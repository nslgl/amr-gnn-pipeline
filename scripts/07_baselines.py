#!/usr/bin/env python3
"""
Baseline modeller: GNN'in aşması gereken çıta.

06'nın DONDURULMUŞ katmanlarını kullanır ve metrikleri amr_common ile katman
başına hesaplar. 08'de GNN aynı katmanlar ve aynı fonksiyonlarla ölçülecek;
karşılaştırma ancak böyle adil olur.

Öznitelik blokları (04'ün ürettikleri):
    amr_variant  genom x belirleyici (0/1), alel düzeyi
    amr_gene     gen ailesi (blaKPC-2 -> blaKPC)
    amr_class    ilaç sınıfı sayımı, YALNIZCA doğrulanmış belirleyiciler
                 (AMRFinder type=AMR / TB-Profiler type=DR)
    amr_class_other  doğrulanmamış bulgular (TB'de OTHER varyantları, AMRFinder'da
                 STRESS/VIRULENCE). Ayrı blok: soy belirteci taşıdığı için
                 ablasyonda açık/kapalı karşılaştırılmalı.
    pangenome    genom x değişken gen kümesi (0/1)
    kmer         kanonik k-mer sayımları
    qc           genom uzunluğu + contig + GC  (06'daki şişirme baseline'ı)

Modeller:
    logreg    L2 lojistik regresyon (ölçekleme + blok içi seçim)
    hgb       HistGradientBoosting (fold içinde f_classif ile k öznitelik)
    rule_narrow  kural tabanı, DAR: yalnızca ilacın kendi adını taşıyan sınıf
              sütunları (AMIKACIN, rifampicin). Öğrenme yok.
    rule_broad   kural tabanı, GENİŞ: ilacın sınıfı (AMINOGLYCOSIDE, BETA-LACTAM).
    rule_native  aracın KENDİ ilaç kararı. rule_narrow/rule_broad bizim
                 eşlememizdir; bu, TB-Profiler'ın yayımlanmış kararıdır
                 (pathogenprofiler.get_dr_summary). AMRFinderPlus böyle bir
                 karar vermediği için Ec/Kp'de bu mod yoktur.
              Dar kural kaçırabilir, geniş kural yanlış pozitif üretebilir;
              ikisi ayrı raporlanır ki "katalog başarısız" dediğimiz şeyin
              bizim kaba eşlememiz olmadığından emin olalım.
    mash_nn   Mash mesafesiyle en yakın komşular; soy temelli çıta

NOT: ÖZNİTELİK SEÇİMİ VE ÖLÇEKLEME HER ZAMAN PIPELINE İÇİNDE, yani yalnızca
eğitim katmanına bakarak yapılır. Tüm veri üzerinde seçim yapmak sızıntıdır.

Kullanım:
    python 07_baselines.py --all
    python 07_baselines.py --all --blocks amr_class kmer --models logreg rule
"""

import argparse
import json
import re
import warnings
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else ".")
try:
    from amr_common import evaluate_splits, fmt, summarize
except ModuleNotFoundError:
    raise SystemExit("amr_common.py bulunamadı; 07 ile aynı klasörde olmalı.")

BLOCKS = ["amr_variant", "amr_gene", "amr_class", "amr_class_other", "pgfam",
          "pangenome", "kmer", "qc"]
MODELS = ["logreg", "hgb", "rule_narrow", "rule_broad", "rule_native", "mash_nn"]
QC_COLS = ["genome_length", "contigs", "gc_content"]
# Bu sütun sayısının üstündeki bloklarda lojistik regresyon için de
# öznitelik seçimi devreye girer (k-mer bloğu ~525.000 sütun).
WIDE_BLOCK = 20000

# Kural tabanı için ilaç -> sınıf sütununda aranacak anahtar kelimeler.
# AMRFinderPlus 'Subclass' büyük harf (CARBAPENEM), TB-Profiler ilaç adı küçük.
DRUG_KEYS = {
    # beta-laktamlar
    "ampicillin": ["beta-lactam"],
    "amoxicillin/clavulanic acid": ["beta-lactam"],
    "ampicillin/sulbactam": ["beta-lactam"],
    "piperacillin/tazobactam": ["beta-lactam"],
    "aztreonam": ["monobactam", "beta-lactam"],
    "cefazolin": ["cephalosporin", "beta-lactam"],
    "cefuroxime": ["cephalosporin", "beta-lactam"],
    "cefoxitin": ["cephalosporin", "beta-lactam"],
    "cefotaxime": ["cephalosporin", "beta-lactam"],
    "ceftriaxone": ["cephalosporin", "beta-lactam"],
    "ceftazidime": ["cephalosporin", "beta-lactam"],
    "cefepime": ["cephalosporin", "beta-lactam"],
    "meropenem": ["carbapenem"],
    "imipenem": ["carbapenem"],
    "ertapenem": ["carbapenem"],
    "doripenem": ["carbapenem"],
    # kinolonlar
    "ciprofloxacin": ["quinolone"],
    "levofloxacin": ["quinolone"],
    "ofloxacin": ["quinolone", "ofloxacin"],
    "moxifloxacin": ["quinolone", "moxifloxacin"],
    # aminoglikozitler
    "gentamicin": ["gentamicin", "aminoglycoside"],
    "tobramycin": ["tobramycin", "aminoglycoside"],
    "amikacin": ["amikacin", "aminoglycoside"],
    "kanamycin": ["kanamycin", "aminoglycoside"],
    "streptomycin": ["streptomycin", "aminoglycoside"],
    # diğer
    "tetracycline": ["tetracycline"],
    "tigecycline": ["tigecycline", "tetracycline"],
    "colistin": ["colistin", "polymyxin"],
    "nitrofurantoin": ["nitrofuran"],
    "trimethoprim/sulfamethoxazole": ["trimethoprim", "sulfonamide"],
    # TB; BV-BRC 'rifampin' yazıyor, TB-Profiler 'rifampicin'
    "rifampin": ["rifampicin"],
    "rifampicin": ["rifampicin"],
    # Rifabutin direnci de ağırlıklı olarak rpoB kaynaklı ve TB-Profiler ayrı
    # listelemiyor. YAKLAŞIKLIK: bazı rpoB mutasyonları rifampisine direnç
    # verirken rifabutine vermez. Makalede belirtilecek.
    "rifabutin": ["rifampicin"],
    "isoniazid": ["isoniazid"],
    "ethambutol": ["ethambutol"],
    "pyrazinamide": ["pyrazinamide"],
    "ethionamide": ["ethionamide"],
    "linezolid": ["linezolid"],
    "delamanid": ["delamanid"],
    "bedaquiline": ["bedaquiline"],
    "clofazimine": ["clofazimine"],
    "capreomycin": ["capreomycin"],
    "cycloserine": ["cycloserine"],
    "para-aminosalicylic acid": ["para aminosalicylic"],
}


# ==========================================================================
# Veri
# ==========================================================================

def load_folds(pair_dir):
    f = pair_dir / "splits" / "folds.csv"
    if not f.exists():
        raise SystemExit(f"{f} yok; önce 06_split.py çalıştırın.")
    return pd.read_csv(f, dtype={"genome_id": str})


def _read_matrix(path):
    df = pd.read_parquet(path)
    df["genome_id"] = df["genome_id"].astype(str)
    return df.set_index("genome_id")


def load_blocks(pair_dir, annotation="bvbrc"):
    """Mevcut öznitelik bloklarını {ad: DataFrame} olarak döndür."""
    f = pair_dir / "features"
    out = {}
    for name, fn in [("amr_variant", "amr_matrix.parquet"),
                     ("amr_gene", "amr_gene_matrix.parquet"),
                     ("amr_class", "amr_class_matrix.parquet"),
                     ("amr_class_other", "amr_class_other_matrix.parquet"),
                     # pgfam: BV-BRC protein aileleri (Panaroo'suz pangenom)
                     ("pgfam", "pgfam_matrix.parquet"),
                     ("pangenome", f"pangenome_{annotation}.parquet"),
                     # Aracın kendi ilaç kararı (yalnızca TB-Profiler üretir).
                     # Öznitelik bloğu DEĞİL, kural tabanı için kaynak.
                     ("tbp_calls", "tbprofiler_calls.parquet")]:
        if (f / fn).exists():
            out[name] = _read_matrix(f / fn)
    kz = sorted(f.glob("kmer*.npz"))
    if kz:
        z = np.load(kz[0])
        out["kmer"] = pd.DataFrame(z["X"], index=[str(g) for g in z["genome_id"]])
        out["kmer"].index.name = "genome_id"
    meta = pair_dir / "metadata.csv"
    if meta.exists():
        m = pd.read_csv(meta, dtype={"genome_id": str}).drop_duplicates("genome_id")
        m = m.set_index("genome_id")
        cols = [c for c in QC_COLS if c in m.columns]
        if cols:
            out["qc"] = m[cols].apply(pd.to_numeric, errors="coerce")
    return out


# ==========================================================================
# Mash mesafeleri (soy temelli baseline için)
# ==========================================================================

def mash_matrix(gids, genomes_root, sketch_size=10000, kmer=21, threads=4):
    """
    Genom çifti mesafeleri; genom düzeyinde önbellekli (features/mash/).
    Mash sketch + dist: bütün genomlar tek seferde, sonra alt küme seçilir.
    """
    cache = genomes_root / "features" / "mash"
    cache.mkdir(parents=True, exist_ok=True)
    store = cache / f"dist_s{sketch_size}_k{kmer}.npz"
    have = {}
    if store.exists():
        z = np.load(store, allow_pickle=True)
        ids = [str(g) for g in z["genome_id"]]
        have = {"ids": ids, "D": z["D"]}
        if set(gids) <= set(ids):
            idx = [ids.index(g) for g in gids]
            return have["D"][np.ix_(idx, idx)]

    want = sorted(set(gids) | set(have.get("ids", [])))
    paths = [genomes_root / "fasta" / f"{g}.fna.gz" for g in want]
    missing = [g for g, p in zip(want, paths) if not p.exists()]
    if missing:
        raise SystemExit(f"Mash için FASTA eksik: {missing[:3]}")

    with tempfile.TemporaryDirectory(dir=cache) as td:
        td = Path(td)
        lst = td / "files.txt"
        lst.write_text("\n".join(str(p) for p in paths) + "\n")
        sk = td / "all"
        for cmd in (["mash", "sketch", "-p", str(threads), "-s", str(sketch_size),
                     "-k", str(kmer), "-o", str(sk), "-l", str(lst)],
                    None):
            if cmd is None:
                break
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"mash sketch başarısız: {r.stderr[-300:]}")
        out = td / "dist.tsv"
        with out.open("w") as fh:
            r = subprocess.run(["mash", "dist", "-p", str(threads),
                                f"{sk}.msh", f"{sk}.msh"], stdout=fh, stderr=subprocess.PIPE,
                               text=True)
        if r.returncode != 0:
            raise SystemExit(f"mash dist başarısız: {r.stderr[-300:]}")
        d = pd.read_csv(out, sep="\t", header=None,
                        names=["a", "b", "dist", "p", "shared"])

    def gid(path):
        return Path(path).name.replace(".fna.gz", "")

    d["a"] = d["a"].map(gid)
    d["b"] = d["b"].map(gid)
    pos = {g: i for i, g in enumerate(want)}
    D = np.ones((len(want), len(want)), dtype=np.float32)
    D[d["a"].map(pos).values, d["b"].map(pos).values] = d["dist"].values
    np.fill_diagonal(D, 0.0)
    np.savez_compressed(store, D=D, genome_id=np.array(want))
    idx = [pos[g] for g in gids]
    return D[np.ix_(idx, idx)]


def mash_nn_predict(D, y, k=5):
    """En yakın k komşunun mesafeyle ağırlıklı R oranı."""
    def predict(tr, te):
        sub = D[np.ix_(te, tr)]
        k_eff = min(k, len(tr))
        nn = np.argsort(sub, axis=1)[:, :k_eff]
        dist = np.take_along_axis(sub, nn, axis=1)
        w = 1.0 / (dist + 1e-6)
        return (w * y[tr][nn]).sum(1) / w.sum(1)
    return predict


# ==========================================================================
# Modeller
# ==========================================================================

def make_model(name, n_features, seed):
    """SelectKBest k'den az sütun kalırsa sklearn uyarı verir ama çalışır."""
    if name == "logreg":
        # Eksik değer doldurma da ölçekleme de PIPELINE İÇİNDE: medyan yalnızca
        # eğitim katmanından hesaplanır, aksi halde test bilgisi sızar.
        # n << p olduğu için L2 lojistik regresyon doğrudan çalışır. Ama
        # k-mer bloğu ~525.000 sütun: hem yavaş hem gürültüde boğuluyor.
        # Seçim PIPELINE İÇİNDE, yani yalnızca eğitim katmanına bakıyor.
        steps = [("im", SimpleImputer(strategy="median", keep_empty_features=True))]
        if n_features > WIDE_BLOCK:
            steps.append(("var", VarianceThreshold(0.0)))
            steps.append(("sel", SelectKBest(f_classif, k=min(5000, n_features))))
        steps += [("sc", StandardScaler()),
                  ("lr", LogisticRegression(max_iter=5000, C=1.0,
                                            random_state=seed))]
        return Pipeline(steps)
    if name == "hgb":
        steps = []
        if n_features > 2000:
            # Seçim pipeline İÇİNDE: yalnızca eğitim katmanına bakar.
            # VarianceThreshold: eğitim katmanında tamamen sabit sütunları atar.
            # Sınıf İÇİ varyansı sıfır olanlar (mükemmel ayıran öznitelikler)
            # yine de f_classif'te 0/0 üretir; bunlar zararsız ve seçilmeleri
            # doğru, uyarıları main()'de susturuluyor.
            steps.append(("var", VarianceThreshold(0.0)))
            steps.append(("sel", SelectKBest(f_classif, k=min(2000, n_features))))
        steps.append(("gb", HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, random_state=seed)))
        return Pipeline(steps)
    raise ValueError(name)


def sk_predict(model_name, X, y, seed):
    def predict(tr, te):
        if len(np.unique(y[tr])) < 2:
            return np.full(len(te), float(y[tr].mean()))
        m = make_model(model_name, X.shape[1], seed)
        m.fit(X[tr], y[tr])
        return m.predict_proba(X[te])[:, 1]
    return predict


def _norm(x):
    """Eşleştirme için normalleştir: TB-Profiler 'para-aminosalicylic_acid',
    AMRFinderPlus 'BETA-LACTAM' yazıyor; tire/alt çizgi/boşluk aynı sayılsın."""
    return re.sub(r"[\s_\-]+", " ", str(x).lower()).strip()


# BV-BRC fenotip tablosundaki ilaç adları ile araçların kullandığı adlar her
# zaman aynı değil. Yalnızca AYNI ilacın farklı adlandırmaları girer; yakın
# akraba ilaçlar (rifabutin/rifampicin gibi) buraya GİRMEZ.
DRUG_SYNONYMS = {
    "rifampin": "rifampicin",        # USAN vs INN
    "rifampicine": "rifampicin",
    "isoniazide": "isoniazid",
    "para aminosalicylic acid": "para-aminosalicylic acid",
    "capreomycine": "capreomycin",
}


def canonical_drug(antibiotic):
    n = _norm(antibiotic)
    return _norm(DRUG_SYNONYMS.get(n, n))


def native_predict(call_df, antibiotic):
    """
    Aracın KENDİ ilaç kararı (şu an yalnızca TB-Profiler veriyor).

    rule_predict'ten farkı: orada ilaç sınıfı sayımlarını biz topluyoruz,
    burada aracın yayımlanmış kararını olduğu gibi kullanıyoruz. İlaç panelde
    yoksa (None, None) döner -- bu "duyarlı" değil, "araç karar vermiyor"
    demektir ve ikisi ayrı raporlanmalıdır.
    """
    if call_df is None or call_df.empty:
        return None, None
    want = canonical_drug(antibiotic)
    col = next((c for c in call_df.columns if canonical_drug(c) == want), None)
    if col is None:
        return None, None
    score = call_df[col].values.astype(float)

    def predict(tr, te):
        return score[te]
    return predict, col


def rule_keys(antibiotic, mode):
    """
    mode='narrow': yalnızca ilacın kendi adı (TB-Profiler sütunları ilaç adı,
    AMRFinderPlus'ta AMIKACIN/TOBRAMYCIN gibi ilaca özgü alt sınıflar var).
    mode='broad' : ilacın sınıfı (AMINOGLYCOSIDE, BETA-LACTAM, ...).
    """
    ab = antibiotic.lower()
    if mode == "narrow":
        keys = [ab] + [x.strip() for x in ab.split("/") if x.strip()]
    else:
        # çift klasör adından gelen 'piperacillin_tazobactam' -> 'piperacillin/tazobactam'
        # Ad biçimi ne olursa olsun ('amoxicillin_clavulanic_acid',
        # 'amoxicillin/clavulanic acid', ...) eşleşsin: harf-rakam dışını at.
        flat = lambda t: "".join(ch for ch in t.lower() if ch.isalnum())
        lookup = {flat(k): v for k, v in DRUG_KEYS.items()}
        keys = list(lookup.get(flat(ab), []))
    return [_norm(k) for k in dict.fromkeys(keys) if k]


def rule_predict(cls_df, antibiotic, mode="broad"):
    """
    Kural tabanı: ilaçla eşleşen belirleyicilerin sayısı. Öğrenme yok, eğitim
    katmanını kullanmaz. DİKKAT: bu BİZİM kurduğumuz karardır, aracın kendi
    kararı değil -- AMRFinderPlus zaten "dirençli/duyarlı" demiyor, yalnızca
    belirleyici listeliyor. Aracın kendi kararı için native_predict'e bakın
    (TB-Profiler). Eşleşen sütun yoksa (None, []) döner.
    """
    keys = rule_keys(antibiotic, mode)
    cols = [c for c in cls_df.columns
            if any(k in _norm(c) for k in keys)] if keys else []
    if not cols:
        return None, []
    score = cls_df[cols].sum(axis=1).values.astype(float)

    def predict(tr, te):
        return score[te]
    return predict, cols


# ==========================================================================
# Çalıştırma
# ==========================================================================

def splits_from_folds(folds, df_index):
    """folds.csv sütunlarından (ad, [(train, test)]) listesi; sadece df_index."""
    keep = folds["genome_id"].isin(df_index).values
    f = folds[keep].reset_index(drop=True)
    idx = np.arange(len(f))
    out = {}
    for col in [c for c in f.columns if c.startswith("fold_")]:
        name, seed = col[len("fold_"):].rsplit("_s", 1)
        v = f[col].values
        spl = [(idx[(v != k) & (v >= 0)], idx[v == k]) for k in sorted(set(v[v >= 0]))]
        out.setdefault(name, []).append((int(seed), spl))
    if "split_temporal" in f.columns:
        v = f["split_temporal"].astype(str).values
        if (v == "test").any() and (v == "train").any():
            out["temporal"] = [(0, [(idx[v == "train"], idx[v == "test"])])]
    return f, out


def run_pair(pair_dir, args):
    name = pair_dir.name
    antibiotic = name.split("__")[1]
    folds = load_folds(pair_dir)
    loaded = load_blocks(pair_dir, args.annotation)
    # tbp_calls bir öznitelik bloğu değil, kural tabanının kaynağı: modele
    # girmez, yalnızca rule_native için ayrılır.
    tbp_calls = loaded.pop("tbp_calls", None)
    blocks = {k: v for k, v in loaded.items() if k in args.blocks}
    if not blocks:
        print(f"\n[{name}] öznitelik yok, atlanıyor", flush=True)
        return None

    # Bütün bloklarda bulunan genomlar (04 alt küme ile çalışmış olabilir)
    common = set.intersection(*(set(b.index) for b in blocks.values()))
    common &= set(folds["genome_id"])
    f, evals = splits_from_folds(folds, common)
    order = f["genome_id"].tolist()
    y = f["y"].values.astype(int)
    print(f"\n[{name}] {len(order)} genom (R={y.sum()}, S={len(y) - y.sum()}), "
          f"bloklar: {', '.join(f'{k}({blocks[k].shape[1]})' for k in blocks)}",
          flush=True)
    if len(order) < 30:
        print("  UYARI: 30'dan az genom; sonuçlar gürültülü", flush=True)
    if "amr_class" not in blocks:
        # Kural tabanı baseline'larının TAMAMI bu matrise dayanıyor. Eksikse
        # karşılaştırmanın en önemli yarısı sessizce kaybolur.
        print("  UYARI: amr_class bloğu YOK -> kural tabanı baseline'ları "
              "kurulamayacak. Önce şunu koşun:\n"
              "    python 04_build_features.py --all --features resistome "
              "--rebuild-only", flush=True)

    D = None
    if "mash_nn" in args.models:
        # Mash harici bir ikili dosya ve Windows'ta bioconda paketi yok.
        # Eksikse baseline ATLANIR, boru hattı düşmez: mash_nn yalnızca soy
        # çıtası için; onsuz da kural tabanları ve öğrenen modeller koşar.
        # (Önceki sürüm yalnızca SystemExit yakalıyordu; subprocess
        # FileNotFoundError fırlatınca 07 tamamen çöküyordu.)
        if shutil.which("mash") is None:
            print("  mash_nn atlandı: 'mash' PATH'te yok "
                  "(Windows'ta bioconda paketi yok; Linux'ta: "
                  "mamba install -c bioconda mash=2.3)", flush=True)
        else:
            try:
                D = mash_matrix(order, args.genomes, args.mash_sketch,
                                args.mash_k, args.threads)
            except Exception as e:
                print(f"  mash_nn atlandı: {type(e).__name__}: {e}", flush=True)

    rows = []
    jobs = []   # (model_adı, blok_adı, predict)
    for bname, bdf in blocks.items():
        X = bdf.reindex(order).values.astype(np.float32)
        if not np.isfinite(X).any():
            print(f"  {bname} atlandı: tüm değerler eksik", flush=True)
            continue
        # NaN'lar burada BIRAKILIYOR: logreg pipeline'ında doldurulur,
        # HistGradientBoosting zaten doğal olarak destekler.
        for mname in ("logreg", "hgb"):
            if mname in args.models:
                jobs.append((mname, bname, sk_predict(mname, X, y, args.seed)))
    for mode in ("narrow", "broad"):
        mname = f"rule_{mode}"
        if mname not in args.models or "amr_class" not in blocks:
            continue
        pred, cols = rule_predict(blocks["amr_class"].reindex(order), antibiotic, mode)
        if pred is None:
            print(f"  {mname} atlandı: '{antibiotic}' için sütun eşleşmedi", flush=True)
        else:
            print(f"  {mname} sütunları: {cols}", flush=True)
            jobs.append((mname, "amr_class", pred))
    if "rule_native" in args.models:
        if tbp_calls is None:
            print("  rule_native atlandı: aracın kendi kararı yok "
                  "(AMRFinderPlus böyle bir karar vermiyor)", flush=True)
        else:
            pred, col = native_predict(tbp_calls.reindex(order), antibiotic)
            if pred is None:
                print(f"  rule_native atlandı: '{antibiotic}' araç panelinde yok",
                      flush=True)
            else:
                print(f"  rule_native sütunu: {col}", flush=True)
                jobs.append(("rule_native", "tbp_calls", pred))
    if D is not None:
        jobs.append(("mash_nn", "genome", mash_nn_predict(D, y, args.mash_neighbors)))

    for mname, bname, pred in jobs:
        for scheme, lst in evals.items():
            for seed, spl in lst:
                pf = evaluate_splits(y, spl, pred)
                pf["model"], pf["block"], pf["scheme"], pf["seed"] = \
                    mname, bname, scheme, seed
                rows.append(pf)
    if not rows:
        print("  çalıştırılacak model yok", flush=True)
        return None

    res = pd.concat(rows, ignore_index=True)
    out = pair_dir / "results"
    out.mkdir(exist_ok=True)
    res.to_csv(out / "baselines.csv", index=False)

    # --- ekran tablosu ---
    schemes = list(evals)
    for metric in args.report:
        print(f"\n  {metric.upper()} (katman başına ortalama ± std):", flush=True)
        print("    " + f"{'model / blok':28s}" + "".join(f"{s:>13s}" for s in schemes),
              flush=True)
        for (mname, bname), g in res.groupby(["model", "block"], sort=False):
            cells = []
            for s in schemes:
                summ = summarize(g[g["scheme"] == s])
                cells.append(fmt(summ[f"{metric}_mean"], summ[f"{metric}_std"]))
            print("    " + f"{mname + ' / ' + bname:28s}" +
                  "".join(f"{c:>13s}" for c in cells), flush=True)
    (out / "baselines_meta.json").write_text(json.dumps(
        {"pair": name, "n_genomes": len(order), "blocks": {k: int(v.shape[1])
                                                           for k, v in blocks.items()},
         "models": sorted({m for m, _, _ in jobs}), "schemes": schemes,
         "seed": args.seed}, indent=2, ensure_ascii=False))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pair", type=Path, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--blocks", nargs="+", default=BLOCKS, choices=BLOCKS)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--annotation", choices=["bvbrc", "bakta"], default="bvbrc")
    ap.add_argument("--report", nargs="+", default=["auroc", "auprc"],
                    choices=["auroc", "auprc", "mcc"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mash-sketch", type=int, default=10000)
    ap.add_argument("--mash-k", type=int, default=21)
    ap.add_argument("--mash-neighbors", type=int, default=5)
    args, _ = ap.parse_known_args(argv)

    # f_classif, sınıf içi varyansı sıfır olan sütunlarda 0/0 bölmesi yapıyor.
    # Bu sütunlar mükemmel ayırıcılar; seçilmeleri doğru, uyarı gürültü.
    warnings.filterwarnings("ignore", message=".*are constant.*",
                            category=UserWarning)
    np.seterr(divide="ignore", invalid="ignore")

    pairs = list(args.pair)
    if args.all:
        # __screen klasörleri tarama havuzudur, modelleme çifti değil (03 --screen)
        pairs += sorted(p.parent for p in args.genomes.glob("*__*/labels.csv")
                        if not p.parent.name.endswith("__screen"))
    pairs = list(dict.fromkeys(pairs))
    if not pairs:
        raise SystemExit(f"çift bulunamadı ({args.genomes.resolve()})")
    for p in pairs:
        run_pair(p, args)
    return 0


def _pasted_into_notebook():
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        print('Fonksiyonlar tanımlandı. Sonraki hücrede çalıştırın, ör.:\n'
              'main(["--all"])\n'
              'veya: %run 07_baselines.py --help')
    else:
        raise SystemExit(main())
