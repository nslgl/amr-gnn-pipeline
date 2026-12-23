#!/usr/bin/env python3
"""
Hedef çift seçimi: katalog nerede yetersiz kalıyor?

Prototipte üç çiftin üçünde de kural tabanı (AMRFinderPlus / TB-Profiler'ın
kendi kararı) her bölmede en iyi ya da en iyiye eşit çıktı:
    Kp x ciprofloxacin  0,96-0,99
    Kp x meropenem      0,91-0,97
    TB x rifampin       0,93-0,99
Bu çiftlerde öğrenen bir modelin, hele bir GNN'in değer kattığını iddia etmek
savunulamaz. Model geliştirmeden ÖNCE katalogun boşluk bıraktığı çiftleri
bulmamız gerekiyor.

Bu ucuz, çünkü direnç araçları GENOM düzeyinde çalışıyor: bir genomda
AMRFinderPlus'ı bir kez koşunca o türün BÜTÜN antibiyotikleri için kural
tabanı değerlendirilebilir. Yeni indirme ya da yeni araç koşusu gerekmez;
04'ün önbelleği yeter.

Kural tabanı ÜÇ biçimde hesaplanır:
    dar    : yalnızca ilacın kendi adını taşıyan sınıf sütunları (AMIKACIN)
    geniş  : ilacın sınıfı (AMINOGLYCOSIDE, BETA-LACTAM)
    araç   : aracın KENDİ ilaç kararı -- yalnızca TB-Profiler veriyor
Dar kural kaçırabilir, geniş kural yanlış pozitif üretebilir; ikisi de BİZİM
eşlememizdir. "Araç" modu ise TB-Profiler'ın yayımlanmış kararıdır
(pathogenprofiler.get_dr_summary: dr_variants içinde o ilaca bağlı varyant
varsa R). AMRFinderPlus böyle bir karar vermiyor, yalnızca belirleyici
listeliyor; E. coli ve K. pneumoniae'de bu mod yok ve bunu makalede açıkça
yazmak gerekir.

Ölçütte ÜÇÜNÜN EN İYİSİ kullanılır: kataloğa en iyi şansını veriyoruz ki
"katalog başarısız" dediğimiz şey bizim kaba eşlememiz olmasın.

DAHİL ETME ÖLÇÜTÜ (sonuçlara bakılmadan, önceden sabitlenir):
    kural tabanının (üç modun en iyisi) soy-bölmesindeki AUROC'u
    --threshold'un ALTINDA olan çiftler hedef kabul edilir. Varsayılan 0,85.
Eşik protocol kaydına yazılır; sonradan değiştirilirse bu dosyadan görülür.

KARARLILIK: bütün ölçümler --seeds ile verilen her tohum için ayrı ayrı
yapılır, katmanlar havuzlanarak ortalanır. 'seed_hedef_oranı' sütunu çiftin
kaç tohumda eşiğin altında kaldığını söyler; 1,0 olmayan çiftler sınır
vakalarıdır ve hedef listesine alınırken ayrıca belirtilmelidir.

Soy bölmesi: Ec/Kp'de MLST, TB'de TB-Profiler soy hattı (MLST şeması TB'de
tek ST'ye %64 veriyor, kullanılamaz).

Kullanım:
    python 02b_screen_rule.py                      # önbellekteki tüm genomlar
    python 02b_screen_rule.py --threshold 0.80
    python 02b_screen_rule.py --seeds 0,1,2,3,4    # varsayılan
    python 02b_screen_rule.py --seed 0             # tek tohum (hızlı deneme)
"""

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
sys.path.insert(0, str(HERE))
try:
    from amr_common import evaluate_splits, fmt, summarize
except ModuleNotFoundError:
    raise SystemExit("amr_common.py bulunamadı; 02b ile aynı klasörde olmalı.")


def _load(name, path):
    """Rakamla başlayan dosya adları import edilemiyor; dosyadan yükle."""
    p = HERE / path
    if not p.exists():
        raise SystemExit(f"{path} bulunamadı; 02b ile aynı klasörde olmalı.")
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F04 = _load("f04", "04_build_features.py")
F07 = _load("f07", "07_baselines.py")

MISSING = {"", "-", "?", "na", "nan", "none", "nd", "novel", "unknown"}


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ==========================================================================
# Genom düzeyi önbellekten tür düzeyi direnç tablosu
# ==========================================================================

def collect_hits(feat_dir, gids, tool):
    """04'ün önbelleğinden bulguları topla; parse işini 04'e bırakıyoruz."""
    sub, ext = {"amrfinder": ("amrfinder", ".tsv"),
                "tbprofiler": ("tbprofiler", ".json")}[tool]
    parts, lineage, have = [], [], []
    for g in gids:
        p = feat_dir / sub / f"{g}{ext}"
        if not p.exists():
            continue
        have.append(g)
        try:
            if tool == "amrfinder":
                parts.append(F04.parse_amrfinder(p, g))
            else:
                df, lin = F04.parse_tbprofiler(p, g)
                parts.append(df)
                lineage.append(lin)
        except Exception as e:      # tek bozuk dosya taramayı düşürmesin
            print(f"  {g} okunamadı: {e}", flush=True)
    parts = [d for d in parts if d is not None and not d.empty]
    hits = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    lin = pd.DataFrame(lineage) if lineage else pd.DataFrame()
    return hits, have, lin


def class_matrix(hits, have):
    """Yalnızca doğrulanmış belirleyicilerden ilaç sınıfı sayımları."""
    if hits.empty:
        return pd.DataFrame(index=have)
    agg = F04.build_aggregates(hits, have)
    return agg.get("class", pd.DataFrame(index=have))


def native_matrix(feat_dir, have, tool):
    """Aracın kendi ilaç kararı. AMRFinderPlus böyle bir karar vermiyor."""
    if tool != "tbprofiler":
        return pd.DataFrame(), set()
    paths = {g: feat_dir / "tbprofiler" / f"{g}.json" for g in have}
    paths = {g: p for g, p in paths.items() if p.exists()}
    mat, _, panel = F04.tbprofiler_call_matrix(paths)
    if mat.empty:
        return mat, panel
    return mat.reindex(have).fillna(0).astype(np.int8), panel


# ==========================================================================
# Gruplama ve bölme
# ==========================================================================

def clean_key(s, prefix):
    """
    Eksik anahtar -> genom başına tekil grup (gruplamaya katılmaz).
    (değerler, bilinen_oranı) döner. Oranı çağıran KONTROL ETMELİ: anahtarların
    çoğu eksikse her genom kendi grubu olur, StratifiedGroupKFold sorunsuz
    çalışır ve gruplu bölme sessizce RASTGELE bölmeye dönüşür. metadata.csv
    kopyalanmayı unutulduğunda tam olarak bu oluyordu -- hata vermeden yanlış
    sonuç. 06 aynı kontrolü has_st.mean() >= 0.5 ile yapıyor.
    """
    vals = np.array(["" if x is None or (isinstance(x, float) and np.isnan(x))
                     else str(x).strip() for x in pd.Series(s)], dtype=object)
    miss = np.array([v == "" or v.lower() in MISSING for v in vals])
    vals[miss] = [f"{prefix}_tekil_{i}" for i in np.flatnonzero(miss)]
    return vals, float((~miss).mean())


def axis_usable(y, groups, k, max_group_frac):
    """06 ile aynı kurallar: az grup ya da baskın grup varsa eksen kullanılmaz.
    Tohumdan bağımsız olduğu için çift başına bir kez sorulur."""
    g = pd.Series(groups)
    if g.nunique() < k:
        return False, f"{g.nunique()} grup < {k}"
    frac = g.value_counts().iloc[0] / len(g)
    if frac >= max_group_frac:
        return False, f"en büyük grup %{100 * frac:.0f}"
    return True, ""


def grouped_splits(y, groups, k, seed, max_group_frac):
    ok, why = axis_usable(y, groups, k, max_group_frac)
    if not ok:
        return None, why
    idx = np.arange(len(y))
    spl = [(idx[tr], idx[te]) for tr, te in
           StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups)]
    return spl, ""


def random_splits(y, k, seed):
    idx = np.arange(len(y))
    return [(idx[tr], idx[te]) for tr, te in
            StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y)]


# ==========================================================================
# Tarama
# ==========================================================================

def screen_species(species, pheno, cache, args):
    slug = F04.__dict__.get("slug", None)
    sp_slug = __import__("re").sub(r"[^a-z0-9]+", "_", species.lower()).strip("_")
    cfg = F04.SPECIES.get(sp_slug, {})
    tool = cfg.get("resistome", "amrfinder")
    feat = cache / "features"

    # Önbellekte direnç çıktısı olan genomlar
    sub, ext = {"amrfinder": ("amrfinder", ".tsv"),
                "tbprofiler": ("tbprofiler", ".json")}[tool]
    cached = sorted(p.name[: -len(ext)] for p in (feat / sub).glob(f"*{ext}")) \
        if (feat / sub).exists() else []
    sp_ids = set(pheno.loc[pheno["_species"] == species, "genome_id"].astype(str))
    gids = [g for g in cached if g in sp_ids]
    print(f"\n=== {species} ({tool}): önbellekte {len(gids)} genom", flush=True)
    if len(gids) < args.min_genomes:
        print("  yetersiz, atlanıyor", flush=True)
        return []

    hits, have, lin = collect_hits(feat, gids, tool)
    cls = class_matrix(hits, have)
    nat, panel = native_matrix(feat, have, tool)
    print(f"  {len(have)} genom okundu, {cls.shape[1]} ilaç sınıfı sütunu"
          + (f", aracın kendi kararı: {len(panel)} ilaçlık panel"
             if len(panel) else ", aracın kendi kararı yok (AMRFinderPlus)"),
          flush=True)
    if cls.empty and nat.empty:
        return []

    # Gruplama anahtarları
    meta_path = cache / "metadata.csv"
    if not meta_path.exists():
        print(f"  UYARI: {meta_path} yok -- ST ve proje eksenleri kurulamayacak. "
              f"(Önbelleği geri yüklerken metadata.csv kopyalandı mı?)", flush=True)
    meta = pd.read_csv(meta_path, dtype={"genome_id": str}).drop_duplicates("genome_id") \
        .set_index("genome_id") if meta_path.exists() else pd.DataFrame()
    mlst = meta["mlst"].reindex(have) if "mlst" in meta.columns else pd.Series(index=have, dtype=object)
    proj = meta["bioproject_accession"].reindex(have) if "bioproject_accession" in meta.columns \
        else pd.Series(index=have, dtype=object)
    if not lin.empty:
        lin = lin.drop_duplicates("genome_id").set_index("genome_id")
        lineage = lin["sub_lineage"].fillna(lin["main_lineage"]).reindex(have)
        lineage_name = "soy hattı"
    else:
        lineage, lineage_name = mlst, "ST"

    rows = []
    sub_ph = pheno[(pheno["_species"] == species) & pheno["pheno"].isin(["R", "S"])]
    for ab, grp in sub_ph.groupby("antibiotic"):
        lab = grp.drop_duplicates("genome_id").set_index("genome_id")["pheno"].reindex(have)
        m = lab.notna().values
        n, y = int(m.sum()), (lab[m] == "R").astype(int).values
        if n < args.min_genomes or min(y.sum(), n - y.sum()) < args.min_minority:
            continue

        # --- katalogun üç hali ---------------------------------------------
        modes = {}
        if not cls.empty:
            for mode in ("narrow", "broad"):
                pred, cols = F07.rule_predict(cls[m], ab, mode)
                if pred is not None:
                    modes[mode] = (pred, cols, cls)
        if not nat.empty:
            pred, col = F07.native_predict(nat[m], ab)
            if pred is not None:
                modes["native"] = (pred, [col], nat)

        rec = {"species": species, "antibiotic": ab, "n": n, "n_R": int(y.sum()),
               "prevalence": round(float(y.mean()), 3),
               "araç_paneli": bool(len(panel)) and ("native" in modes),
               "note": ""}
        for mode, (_, cols, src) in modes.items():
            sc = src.loc[m, cols].sum(axis=1).values.astype(float)
            rec[f"pos_rate_{mode}"] = round(float((sc > 0).mean()), 3)
            rec[f"n_cols_{mode}"] = len(cols)
            rec[f"matched_{mode}"] = ";".join(map(str, cols))
        for mode in ("narrow", "broad", "native"):
            rec.setdefault(f"matched_{mode}", "")
        if not modes:
            rec["note"] = ("sınıf sütunu eşleşmedi" if cls.empty is False
                           else "katalog çıktısı yok")
            if len(panel) and not rec["araç_paneli"]:
                rec["note"] += "; ilaç araç panelinde değil"
            rows.append(rec)
            continue

        # --- eksenler: yapı tohumdan bağımsız, bir kez kurulur --------------
        lin_k, lin_have = clean_key(lineage[m].values, "lineage")
        prj_k, prj_have = clean_key(proj[m].values, "project")
        axes = {"random": None, "lineage": lin_k, "project": prj_k}
        # DİKKAT: 'have' adı genom listesi için kullanılıyor, gölgelemeyin.
        cover = {"random": 1.0, "lineage": lin_have, "project": prj_have}
        usable = {}
        for axis, groups in axes.items():
            if groups is None:
                usable[axis] = True
                continue
            if cover[axis] < args.min_group_coverage:
                usable[axis] = False
                rec[f"note_{axis}"] = (f"anahtar yalnızca %{100 * cover[axis]:.0f} "
                                       f"genomda (metadata eksik olabilir)")
                continue
            ok, why = axis_usable(y, groups, args.k, args.max_group_frac)
            usable[axis] = ok
            if not ok:
                rec[f"note_{axis}"] = why
        rec["lineage_kapsamı"] = round(lin_have, 3)
        rec["proje_kapsamı"] = round(prj_have, 3)

        # --- tohum döngüsü --------------------------------------------------
        # Katmanlar bütün tohumlarda havuzlanır (ortalama ve std oradan);
        # ayrıca her tohumun kendi ortalaması kararlılık için saklanır.
        pooled = {}          # (mode, axis) -> [katman ölçümleri]
        per_seed = {}        # (mode, axis) -> {seed: ortalama auroc}
        for seed in args.seeds:
            splits = {}
            for axis, groups in axes.items():
                if not usable[axis]:
                    continue
                splits[axis] = (random_splits(y, args.k, seed) if groups is None
                                else grouped_splits(y, groups, args.k, seed,
                                                    args.max_group_frac)[0])
            for mode, (pred, _, _) in modes.items():
                for axis, spl in splits.items():
                    if spl is None:
                        continue
                    folds = evaluate_splits(y, spl, pred)   # katman tablosu
                    pooled.setdefault((mode, axis), []).append(folds)
                    per_seed.setdefault((mode, axis), {})[seed] = \
                        summarize(folds)["auroc_mean"]

        for (mode, axis), parts in pooled.items():
            s = summarize(pd.concat(parts, ignore_index=True))
            for met in ("auroc", "auprc"):
                v = s[f"{met}_mean"]
                rec[f"{met}_{axis}_{mode}"] = round(v, 3) if not np.isnan(v) else np.nan
            sd = s["auroc_std"]
            rec[f"std_{axis}_{mode}"] = round(sd, 3) if not np.isnan(sd) else np.nan

        # Ölçütte kataloğun en iyi hali
        for axis in ("random", "lineage", "project"):
            vals = {m2: rec.get(f"auroc_{axis}_{m2}") for m2 in modes}
            vals = {k2: v for k2, v in vals.items() if v is not None and not pd.isna(v)}
            rec[f"auroc_{axis}"] = max(vals.values()) if vals else np.nan
            if axis == "lineage" and vals:
                # Beraberlikte aracın KENDİ kararını tercih et: savunması kolay
                # olan odur, bizim eşlememiz değil.
                pref = {"native": 2, "broad": 1, "narrow": 0}
                rec["en_iyi_mod"] = max(vals, key=lambda k2: (vals[k2], pref.get(k2, 0)))

        # Kararlılık: her tohumda EN İYİ MOD eşiğin altında mı?
        seed_best = []
        for seed in args.seeds:
            vals = [per_seed[(m2, "lineage")][seed] for m2 in modes
                    if (m2, "lineage") in per_seed and seed in per_seed[(m2, "lineage")]]
            vals = [v for v in vals if not np.isnan(v)]
            if vals:
                seed_best.append(max(vals))
        rec["n_seed"] = len(seed_best)
        rec["seed_hedef_oranı"] = (round(float(np.mean(
            [v < args.threshold for v in seed_best])), 2) if seed_best else np.nan)
        rec["seed_aralık"] = (f"{min(seed_best):.3f}-{max(seed_best):.3f}"
                              if seed_best else "")
        rows.append(rec)
    print(f"  değerlendirilen antibiyotik: {len(rows)} "
          f"(soy ekseni: {lineage_name}, tohum: {len(args.seeds)})", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pheno", type=Path,
                    default=Path("data/interim/phenotypes_clean.parquet"))
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/screen_rule.csv"))
    ap.add_argument("--threshold", type=float, default=0.85,
                    help="soy bölmesinde bu AUROC'un ALTINDA kalan çiftler hedef")
    ap.add_argument("--min-genomes", type=int, default=50)
    ap.add_argument("--min-minority", type=int, default=10)
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2,3,4",
                    help="virgülle ayrılmış tohumlar; ölçümler hepsinde "
                         "tekrarlanır ve katmanlar havuzlanır")
    ap.add_argument("--seed", type=int, default=None,
                    help="tek tohum (geriye dönük uyumluluk; --seeds'i ezer)")
    ap.add_argument("--max-group-frac", type=float, default=0.4)
    ap.add_argument("--min-group-coverage", type=float, default=0.5,
                    help="gruplama anahtarı en az bu oranda genomda bilinmeli; "
                         "altındaysa eksen kullanılmaz (06 ile aynı kural)")
    ap.add_argument("--silent-max", type=float, default=0.05,
                    help="belirleyici taşıyan genom oranı bunun altındaysa 'sessiz'")
    ap.add_argument("--saturated-min", type=float, default=0.90,
                    help="bunun üstündeyse 'doygun' (belirleyici ~her genomda)")
    args, _ = ap.parse_known_args(argv)
    args.seeds = ([args.seed] if args.seed is not None
                  else [int(x) for x in str(args.seeds).split(",") if x.strip() != ""])
    if not args.seeds:
        raise SystemExit("--seeds boş olamaz")

    if not args.pheno.exists():
        raise SystemExit(f"{args.pheno} yok; önce 02_inventory.py çalıştırın.")
    pheno = pd.read_parquet(args.pheno)
    pheno["genome_id"] = pheno["genome_id"].astype(str)

    rows = []
    for species in sorted(pheno["_species"].unique()):
        rows += screen_species(species, pheno, args.genomes, args)
    if not rows:
        raise SystemExit("değerlendirilebilir çift yok; 04 --features resistome "
                         "çalıştırıldı mı?")

    res = pd.DataFrame(rows)
    res["hedef"] = res.get("auroc_lineage", pd.Series(np.nan, index=res.index)) < args.threshold
    res = res.sort_values(["auroc_lineage"], na_position="last").reset_index(drop=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (args.out.with_suffix(".json")).write_text(json.dumps(
        {"created_at": now(), "threshold": args.threshold, "k": args.k,
         "silent_max": args.silent_max, "saturated_min": args.saturated_min,
         "seeds": args.seeds, "min_genomes": args.min_genomes,
         "min_minority": args.min_minority,
         "max_group_frac": args.max_group_frac,
         "min_group_coverage": args.min_group_coverage,
         "modlar": ["narrow", "broad", "native"],
         "native_kaynak": "pathogenprofiler.get_dr_summary (TB-Profiler); "
                          "AMRFinderPlus kendi kararını vermiyor",
         "kriter": "kural tabanının (modların en iyisi) soy-bölmesi AUROC'u "
                   "< threshold -> hedef"},
        indent=2, ensure_ascii=False))

    # Neden değerlendirilemedi? (eşleşen sınıf sütunu yok / eksen kurulamadı)
    def why(r):
        if r.get("note"):
            return str(r["note"])
        if pd.isna(r.get("auroc_lineage", np.nan)):
            return str(r.get("note_lineage", "") or "soy ekseni kurulamadı")
        return ""
    res["neden"] = res.apply(why, axis=1)
    for c in ("auroc_lineage_narrow", "auroc_lineage_broad", "auroc_lineage_native",
              "pos_rate_narrow", "pos_rate_broad", "pos_rate_native",
              "matched_narrow", "matched_broad", "matched_native", "en_iyi_mod"):
        if c not in res.columns:
            res[c] = np.nan
    res["sütun"] = (res["matched_narrow"].fillna("").astype(str) + "|" +
                    res["matched_broad"].fillna("").astype(str) + "|" +
                    res["matched_native"].fillna("").astype(str)).str.slice(0, 40)
    # Belirleyici taşıyan genom oranı (kataloğun "sesi"): SINIFLANDIRMAYA ESAS
    # OLAN modun değeri. Önceki sürüm her zaman geniş modu alıyordu; araç kendi
    # kararını verdiğinde (TB) yanlış moda bakmış oluyorduk.
    def _pos_rate(r):
        mode = r.get("en_iyi_mod")
        if isinstance(mode, str) and not pd.isna(r.get(f"pos_rate_{mode}", np.nan)):
            return r[f"pos_rate_{mode}"]
        for m2 in ("native", "broad", "narrow"):
            v = r.get(f"pos_rate_{m2}", np.nan)
            if not pd.isna(v):
                return v
        return np.nan
    res["pos_rate"] = res.apply(_pos_rate, axis=1)
    # Katalogun ÜÇ başarısızlık biçimi; model yanıtı her birinde farklı:
    #   sessiz  : belirleyici yok     -> sinyal başka yerden (işlev kaybı, yeni
    #             mutasyon). Ör. TB delamanid pos_rate 0,000.
    #   doygun  : belirleyici ~her genomda -> varlık bilgi taşımıyor, KİMLİK ve
    #             BAĞLAM gerekiyor. Kp'de blaSHV ve oqxAB doğal olarak var;
    #             "beta-laktamaz var mı" sorusu bütün suşlarda evet.
    #   gürültülü: orta düzeyde belirleyici, yine de tahmin etmiyor.
    pr = res["pos_rate"].fillna(np.nan)
    res["katalog"] = np.select(
        [pr < args.silent_max, pr > args.saturated_min, res["hedef"]],
        ["sessiz", "doygun", "gürültülü"], default="yeterli")
    res.loc[pr.isna(), "katalog"] = "değerlendirilemedi"
    # Kararsızlar: tohumların bir kısmında eşiğin altında, bir kısmında üstünde.
    unstable = res["seed_hedef_oranı"].between(0.01, 0.99, inclusive="both") \
        if "seed_hedef_oranı" in res.columns else pd.Series(False, index=res.index)
    res.loc[unstable, "katalog"] = res.loc[unstable, "katalog"] + " (sınır)"
    res.to_csv(args.out, index=False)   # teşhis sütunları da dosyaya girsin
    show = ["species", "antibiotic", "n", "prevalence", "pos_rate",
            "auroc_lineage", "en_iyi_mod", "seed_hedef_oranı", "seed_aralık",
            "katalog", "hedef", "neden"]
    show = [c for c in show if c in res.columns]
    print(f"\n{'=' * 70}\nKural tabanı taraması ({len(res)} çift), eşik = {args.threshold}")
    print(res[show].to_string(index=False))
    n_t = int(res["hedef"].sum())
    print(f"\nHedef çift: {n_t}/{len(res)}  (tohum: {args.seeds})")
    print("Katalog dağılımı: " + ", ".join(
        f"{k2}={v2}" for k2, v2 in res["katalog"].value_counts().items()))
    if "en_iyi_mod" in res.columns and res["en_iyi_mod"].notna().any():
        print("Soy ekseninde en iyi mod: " + ", ".join(
            f"{k2}={v2}" for k2, v2 in res["en_iyi_mod"].value_counts().items()))
    n_u = int(unstable.sum())
    if n_u:
        print(f"Tohumlar arasında kararsız (sınır) çift: {n_u} -- hedef "
              f"listesine alınırsa ayrıca belirtilmeli.")
    if n_t == 0:
        print("Katalog taranan çiftlerin hepsinde yeterli. Daha fazla antibiyotik "
              "için 03 ile yeni çiftlerin genomlarını indirmek gerekir.")
    print(f"Tablo: {args.out}")
    return 0


def _pasted_into_notebook():
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        print('Fonksiyonlar tanımlandı. Sonraki hücrede çalıştırın, ör.:\n'
              'main([])\n'
              'veya: %run 02b_screen_rule.py --help')
    else:
        raise SystemExit(main())
