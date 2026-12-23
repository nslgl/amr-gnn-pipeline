#!/usr/bin/env python3
"""
Değerlendirme protokolü: çapraz doğrulama katmanları + şişirme baseline'ları.

Her çift için <çift>/splits/ altına yazar:
    folds.csv       genome_id, etiket, grup anahtarları, katman sütunları
    protocol.json   parametreler + girdi hash'i (DONDURMA kaydı)
    baselines.csv   şişirme baseline'larının katman başına metrikleri
    report.json     katman dengesi, sızıntı denetimleri, çapraz sızıntı

Bölmeler (her biri ayrı bir genelleme sorusu):
    random   aynı dağılımdan yeni izolat             (iyimser üst sınır)
    st       görülmemiş klon (MLST)                   Ec/Kp
    lineage  görülmemiş soy hattı (TB-Profiler)       TB; 04 sonrası
    project  görülmemiş çalışma (BioProject)          kaynak karışıklığı
    country  görülmemiş ülke                          coğrafi karışıklık
    temporal gelecekteki izolatlar (collection_year)  tek eğitim/test bölmesi

Tek grubun veriyi domine ettiği eksen otomatik atlanır (--max-group-frac):
TB'de BV-BRC'nin MLST şeması tek ST'ye %65 veriyor, gruplu CV anlamsız oluyor.

ST ve proje birlikte gruplanamıyor (K. pneumoniae × meropenem'de tek bileşen),
bu yüzden ayrı eksenler olarak raporlanıyor.

DONDURMA: folds.csv bir kez üretilince girdilerin hash'i protocol.json'a yazılır.
Etiketler/metaveri değişirse 06 yeniden bölmeyi REDDEDER (--force gerekir).
Amaç: model sonuçlarına bakıldıktan sonra bölmenin sessizce değişmemesi.
--force'u yalnızca model sonucu üretilmeden önce kullanın.

Kullanım:
    python 06_split.py --all                       # prototip: 5 katman, seed 0
    python 06_split.py --all --seeds 0 1 2 3 4     # tam ölçek
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent) if "__file__" in globals() else ".")
try:
    from amr_common import evaluate_splits, fmt, summarize  # noqa: E402
except ModuleNotFoundError:
    raise SystemExit("amr_common.py bulunamadı. 06 ile aynı klasörde olmalı "
                     "(Kaggle: kurulum hücresini çalıştırın).")

PROTOCOL_VERSION = 1
MISSING = {"", "-", "?", "na", "nan", "none", "nd", "novel", "unknown"}
SIZE_COLS = ["genome_length", "contigs", "gc_content"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ==========================================================================
# Girdi
# ==========================================================================

def _clean_key(s, prefix):
    """Eksik anahtar -> genom başına tekil grup (gruplamaya katılmaz)."""
    s = s.astype("string").str.strip()
    miss = s.isna() | s.str.lower().isin(MISSING)
    out = s.copy()
    out[miss] = prefix + "_tekil_" + out.index.astype(str)
    return out, (~miss).astype(bool)


def load_pair(pair_dir):
    lab = pd.read_csv(pair_dir / "labels.csv", dtype={"genome_id": str})
    lab = lab[lab["pheno"].isin(["R", "S"])].drop_duplicates("genome_id")
    meta = pd.read_csv(pair_dir / "metadata.csv", dtype={"genome_id": str}) \
        .drop_duplicates("genome_id")
    df = lab[["genome_id", "pheno"]].merge(meta, on="genome_id", how="left")
    df["y"] = (df["pheno"] == "R").astype(int)
    df.index = df["genome_id"].values

    # MLST: 'MLST.klebsiella.307' -- birden çok şema varsa ilki
    mlst = df.get("mlst", pd.Series(pd.NA, index=df.index)).astype("string") \
        .str.split(",").str[0]
    df["grp_st"], df["has_st"] = _clean_key(mlst, "st")
    df["grp_project"], df["has_project"] = _clean_key(
        df.get("bioproject_accession", pd.Series(pd.NA, index=df.index)), "pr")
    df["country"], df["has_country"] = _clean_key(
        df.get("isolation_country", pd.Series(pd.NA, index=df.index)), "cn")
    # YÖNTEM EKSENİ: 02c, kural tabanının AUROC'unun ölçüm yöntemine göre
    # anlamlı biçimde değiştiğini gösterdi (Kp amikasin: broth_dilution
    # 0,806, disk_diffusion 0,557; R oranı 0,228'e karşı 0,515). Yöntem
    # genomun İÇİNDE olan bir şey değil, etiketin nasıl üretildiğiyle
    # ilgili. Bir yöntemde eğitip diğerinde sınamak, modelin etiketleme
    # protokolüne değil biyolojiye dayandığını gösteren kontrol.
    df["grp_method"], df["has_method"] = _clean_key(
        lab.get("method_std", pd.Series(pd.NA, index=lab.index))
        .reindex(lab.index).set_axis(df.index), "mt") \
        if "method_std" in lab.columns else (
            pd.Series("mt_yok", index=df.index), pd.Series(False, index=df.index))
    df["year"] = pd.to_numeric(df.get("collection_year"), errors="coerce")
    # BV-BRC'ye yüklenme sırası: genome_id'nin sayısal kısmı. Genomun İÇERİĞİNDE
    # olmayan bir bilgi, model kullanamaz; parti etkisini ÖLÇMEK için baseline.
    # (Kp: 92k-106k sıra numaralı genomlar %67 R; TB: eski '1733.' prefiksli
    # parti %12 R, diğerleri %33.)
    df["deposit_order"] = pd.to_numeric(
        df["genome_id"].str.split(".").str[-1], errors="coerce")

    lin_path = pair_dir / "features" / "lineage.csv"
    if lin_path.exists():
        lin = pd.read_csv(lin_path, dtype={"genome_id": str}).set_index("genome_id")
        key = lin["sub_lineage"].fillna(lin["main_lineage"]).reindex(df.index)
        df["grp_lineage"], df["has_lineage"] = _clean_key(key, "lin")
    for c in SIZE_COLS:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    return df.reset_index(drop=True)


def input_hash(df):
    """Bölmeyi belirleyen sütunların kanonik hash'i (satır sırasından bağımsız)."""
    cols = ["genome_id", "pheno", "grp_st", "grp_project", "year"] + \
        (["grp_lineage"] if "grp_lineage" in df else [])
    canon = df[cols].astype(str).sort_values("genome_id").to_csv(index=False)
    return hashlib.sha1(canon.encode()).hexdigest()


# ==========================================================================
# Bölmeler
# ==========================================================================

def kfold_assign(y, groups, k, seed):
    """Katman numarası dizisi. groups=None -> tabakalı rastgele."""
    fold = np.full(len(y), -1)
    if groups is None:
        it = StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y)
    else:
        it = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups)
    for i, (_, te) in enumerate(it):
        fold[te] = i
    return fold


def temporal_assign(year, y, test_frac, cutoff=None, min_test=50, min_cov=0.5):
    """
    Eşik yılından SONRAKİ izolatlar test. Eşik verilmezse test payı test_frac'a
    en yakın olan ve testte iki sınıfı da içeren yıl seçilir.

    İki koruma: yıl bilgisi olan genom oranı min_cov'un altındaysa bölme yapılmaz
    (TB × rifampin'de 451 genomun yalnızca 95'inde yıl vardı -> temsil etmeyen bir
    alt küme), ve test seti min_test'ten küçükse de yapılmaz.
    """
    out = np.array(["na"] * len(y), dtype=object)
    ok = ~np.isnan(year)
    cov = ok.mean()
    if cov < min_cov:
        return out, None, (f"yıl bilgisi genomların yalnızca %{100 * cov:.0f}'inde "
                           f"(sınır %{100 * min_cov:.0f})")
    if ok.sum() < 2 * min_test:
        return out, None, f"yıl bilgisi olan {int(ok.sum())} genom yetersiz"
    if cutoff is None:
        best = None
        for c in np.unique(year[ok])[:-1]:
            te = ok & (year > c)
            if te.sum() < min_test or len(np.unique(y[te])) < 2:
                continue
            gap = abs(te.sum() / ok.sum() - test_frac)
            if best is None or gap < best[0]:
                best = (gap, c)
        if best is None:
            return out, None, "uygun eşik yok"
        cutoff = best[1]
    out[ok & (year <= cutoff)] = "train"
    out[ok & (year > cutoff)] = "test"
    return out, float(cutoff), ""


def splits_from(fold):
    idx = np.arange(len(fold))
    return [(idx[(fold != f) & (fold >= 0)], idx[fold == f])
            for f in sorted(set(fold[fold >= 0]))]


def temporal_splits(lbl):
    idx = np.arange(len(lbl))
    return [(idx[lbl == "train"], idx[lbl == "test"])]


# ==========================================================================
# Denetimler
# ==========================================================================

def assert_no_group_leak(df, fold_col, grp_col):
    """Aynı grup iki katmana düşmemeli. Düşerse protokol bozuk: dur."""
    spread = df[df[fold_col] >= 0].groupby(grp_col)[fold_col].nunique()
    bad = spread[spread > 1]
    if len(bad):
        raise RuntimeError(f"{fold_col}: {len(bad)} grup birden çok katmanda, ör. "
                           f"{list(bad.index[:3])}")


def fold_balance(df, fold_col):
    g = df[df[fold_col] >= 0].groupby(fold_col)["y"]
    return {"n": g.size().tolist(), "R_orani": g.mean().round(3).tolist()}


def cross_leak(df, splits, grp_col, has_col):
    """
    Test genomlarının yüzde kaçının (bu eksendeki) grubu eğitimde de var?
    Ör. ST bölmesinde proje çapraz sızıntısı yüksekse, ST bölmesi proje
    karışıklığını kontrol etmiyor demektir.
    """
    vals = []
    for tr, te in splits:
        known = df.loc[te, has_col].values
        if known.sum() == 0:
            continue
        seen = df.loc[te, grp_col].isin(set(df.loc[tr, grp_col])).values
        vals.append(float(seen[known].mean()))
    return round(float(np.mean(vals)), 3) if vals else None


# ==========================================================================
# Şişirme baseline'ları: genomun içeriğine BAKMADAN tahmin
# ==========================================================================

def rate_baseline(key, y):
    """Eğitimdeki grubun R oranı; görülmemiş grup -> eğitim genel oranı."""
    key = np.asarray(key)

    def predict(tr, te):
        rate = pd.Series(y[tr]).groupby(key[tr]).mean()
        return pd.Series(key[te]).map(rate).fillna(y[tr].mean()).values
    return predict


def numeric_baseline(X, y):
    """
    Sayısal sütun(lar) üzerinde lojistik regresyon; eksikler eğitim medyanıyla
    doldurulur. İki yerde kullanılıyor:
      - genom büyüklüğü (uzunluk + contig + GC): prototipte AUROC ~0,73,
        ağırlıklı olarak plazmid yükü. Mekanizmaya özgü değil; modeller bunun
        ÜSTÜNDE olmalı.
      - yüklenme sırası: parti etkisi ölçer, model kullanamaz.
    """
    def predict(tr, te):
        Xtr, Xte = X[tr].copy(), X[te].copy()
        med = np.nanmedian(Xtr, axis=0)
        for j in range(X.shape[1]):
            Xtr[np.isnan(Xtr[:, j]), j] = med[j]
            Xte[np.isnan(Xte[:, j]), j] = med[j]
        if len(np.unique(y[tr])) < 2:
            return np.full(len(te), y[tr].mean())
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        return m.fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
    return predict


def build_baselines(df):
    y = df["y"].values
    b = {"proje": rate_baseline(df["grp_project"], y),
         "ülke": rate_baseline(df["country"], y)}
    if df["has_st"].mean() >= 0.5:
        b["ST"] = rate_baseline(df["grp_st"], y)
    if "grp_lineage" in df:
        b["soy hattı"] = rate_baseline(df["grp_lineage"], y)
    X = df[SIZE_COLS].values.astype(float)
    if np.isfinite(X).any(axis=1).mean() >= 0.5:
        b["genom büyüklüğü"] = numeric_baseline(X, y)
    dep = df[["deposit_order"]].values.astype(float)
    if np.isfinite(dep).mean() >= 0.5:
        b["yüklenme sırası"] = numeric_baseline(dep, y)
    return b


# ==========================================================================
# Ana akış
# ==========================================================================

def run_pair(pair_dir, args):
    out = pair_dir / "splits"
    out.mkdir(exist_ok=True)
    df = load_pair(pair_dir)
    y = df["y"].values
    print(f"\n[{pair_dir.name}] {len(df)} genom (R={y.sum()}, S={len(y) - y.sum()})",
          flush=True)

    params = {"k": args.k, "seeds": sorted(args.seeds), "test_frac": args.test_frac,
              "temporal_cutoff": args.temporal_cutoff,
              "max_group_frac": args.max_group_frac,
              "temporal_min_test": args.temporal_min_test,
              "temporal_min_coverage": args.temporal_min_coverage,
              "version": PROTOCOL_VERSION}
    h = input_hash(df)
    proto_path = out / "protocol.json"
    folds_path = out / "folds.csv"

    # --- dondurma denetimi ---
    if folds_path.exists() and proto_path.exists() and not args.force:
        old = json.loads(proto_path.read_text())
        if old["input_hash"] == h and old["params"] == params:
            print("  dondurulmuş protokol geçerli; katmanlar korunuyor, rapor yenileniyor",
                  flush=True)
            folds = pd.read_csv(folds_path, dtype={"genome_id": str})
            df = df.merge(folds.filter(regex=r"^(genome_id|fold_|split_)"), on="genome_id")
            return report(df, out, old["schemes"], old.get("temporal_cutoff"),
                          args.max_undefined_frac)
        why = "girdi değişti" if old["input_hash"] != h else "parametreler değişti"
        raise SystemExit(
            f"  DURDU: {pair_dir.name} için dondurulmuş bölme var ama {why}.\n"
            f"  Model sonucu üretilmediyse --force ile yeniden bölün; üretildiyse\n"
            f"  eski bölmeyi koruyun ve değişikliği ayrı bir çift/sürüm olarak ele alın.")

    # --- hangi eksenler uygulanabilir? ---
    schemes = {"random": None}
    if df["has_st"].mean() >= 0.5:
        schemes["st"] = "grp_st"
    else:
        print(f"  ST atlandı: MLST yalnızca %{100 * df['has_st'].mean():.0f} genomda "
              f"(TB'de beklenen; soy hattı kullanılacak)", flush=True)
    if "grp_lineage" in df:
        schemes["lineage"] = "grp_lineage"
    elif df["has_st"].mean() < 0.5:
        print("  UYARI: soy hattı yok (features/lineage.csv). TB için önce 04 "
              "--features resistome çalıştırın, sonra 06 --force.", flush=True)
    schemes["project"] = "grp_project"
    if df["has_country"].mean() >= 0.5:
        schemes["country"] = "country"
    # Yöntem genellikle 2-4 katman verir; k katmandan az grup varsa aşağıdaki
    # genel kural zaten atlar. Eksen kurulabildiğinde "bir yöntemde eğit,
    # diğerinde sına" anlamına gelir.
    if df["has_method"].mean() >= 0.5:
        schemes["method"] = "grp_method"

    # Yöntem ekseni özel: ölçüm yöntemi sayısı doğal olarak 2-4'tür, 5
    # katman istemek bu ekseni her zaman atlatır. Burada katman sayısı =
    # yöntem sayısı, yani "bir yöntemde eğit, diğerinde sına". Baskın grup
    # kuralı da uygulanmaz: iki yöntemden biri %60 olsa bile karşılaştırma
    # anlamlıdır; asıl mesele yöntemin eğitim ve testte AYRI olması.
    FEW_GROUP_AXES = {"method"}
    k_of = {}
    for name, grp in list(schemes.items()):
        k_eff = args.k
        if grp is None:
            pass
        elif name in FEW_GROUP_AXES:
            nu = df[grp].nunique()
            if nu < 2:
                print(f"  {name} atlandı: tek grup", flush=True)
                del schemes[name]
                continue
            k_eff = min(args.k, nu)
            sizes = df[grp].value_counts()
            if (sizes < 20).all():
                print(f"  {name} atlandı: her katman 20'den küçük", flush=True)
                del schemes[name]
                continue
            print(f"  {name}: {nu} grup -> {k_eff} katman "
                  f"({dict(sizes.head(4))})", flush=True)
        elif df[grp].nunique() < args.k:
            print(f"  {name} atlandı: {df[grp].nunique()} grup < {args.k} katman", flush=True)
            continue
        else:
            # Tek grup veriyi domine ediyorsa gruplu CV anlamsız: o grubun düştüğü
            # katman neredeyse tüm veriyi kaplar, diğerleri tek sınıfa düşebilir.
            frac = df[grp].value_counts().iloc[0] / len(df)
            if frac >= args.max_group_frac:
                print(f"  {name} atlandı: en büyük grup verinin %{100 * frac:.0f}'ini "
                      f"kaplıyor (sınır %{100 * args.max_group_frac:.0f})", flush=True)
                continue
        k_of[name] = k_eff
        for s in args.seeds:
            col = f"fold_{name}_s{s}"
            df[col] = kfold_assign(y, None if grp is None else df[grp].values,
                                   k_eff, s)
            if grp is not None:
                assert_no_group_leak(df, col, grp)
    schemes = {n: g for n, g in schemes.items() if f"fold_{n}_s{args.seeds[0]}" in df}

    lbl, cutoff, why = temporal_assign(df["year"].values.astype(float), y,
                                       args.test_frac, args.temporal_cutoff,
                                       args.temporal_min_test,
                                       args.temporal_min_coverage)
    df["split_temporal"] = lbl
    if cutoff is None:
        print(f"  zaman bölmesi yok: {why}", flush=True)

    keep = ["genome_id", "pheno", "y", "grp_st", "grp_project", "country", "year",
            "deposit_order"] + \
        (["grp_lineage"] if "grp_lineage" in df else []) + \
        [c for c in df.columns if c.startswith(("fold_", "split_"))]
    df[keep].to_csv(folds_path, index=False)
    proto = {"created_at": now(), "input_hash": h, "params": params,
             "schemes": schemes, "temporal_cutoff": cutoff,
             "n_genomes": len(df), "sklearn": sklearn.__version__,
             "folds_sha1": hashlib.sha1(folds_path.read_bytes()).hexdigest()}
    proto_path.write_text(json.dumps(proto, indent=2, ensure_ascii=False))
    print(f"  katmanlar donduruldu: {folds_path}", flush=True)
    return report(df, out, schemes, cutoff, args.max_undefined_frac)


def report(df, out, schemes, cutoff, max_undefined_frac=0.33):
    y = df["y"].values
    seeds = sorted({int(c.rsplit("_s", 1)[1]) for c in df.columns if c.startswith("fold_")})
    rep = {"n": len(df), "R_orani": round(float(y.mean()), 3), "eksenler": {}}

    # Değerlendirme kümeleri: (ad, [(seed, splits)])
    evals = {n: [(s, splits_from(df[f"fold_{n}_s{s}"].values)) for s in seeds]
             for n in schemes}
    if cutoff is not None:
        evals["temporal"] = [(0, temporal_splits(df["split_temporal"].values))]

    axes = [("ST", "grp_st", "has_st"), ("proje", "grp_project", "has_project"),
            ("ülke", "country", "has_country"),
            ("yöntem", "grp_method", "has_method")]
    if "grp_lineage" in df:
        axes.append(("soy hattı", "grp_lineage", "has_lineage"))
    for n, lst in evals.items():
        s0 = lst[0][1]
        info = {}
        if n == "temporal":
            te = df["split_temporal"] == "test"
            info.update(eşik_yılı=cutoff, n_train=int((df["split_temporal"] == "train").sum()),
                        n_test=int(te.sum()), test_R_orani=round(float(df.loc[te, "y"].mean()), 3))
        else:
            info.update(fold_balance(df, f"fold_{n}_s{seeds[0]}"))
            g = schemes[n]
            if g:
                sizes = df[g].value_counts()
                info.update(n_grup=int(len(sizes)),
                            en_büyük_grup_payı=round(float(sizes.iloc[0] / len(df)), 3))
        info["çapraz_sızıntı"] = {a: cross_leak(df, s0, gc, hc) for a, gc, hc in axes
                                  if hc in df}
        rep["eksenler"][n] = info

    # --- baseline'lar ---
    rows = []
    for bname, pred in build_baselines(df).items():
        for n, lst in evals.items():
            for s, spl in lst:
                pf = evaluate_splits(y, spl, pred)
                pf["baseline"], pf["scheme"], pf["seed"] = bname, n, s
                rows.append(pf)
    bl = pd.concat(rows, ignore_index=True)
    bl.to_csv(out / "baselines.csv", index=False)
    (out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))

    # --- ekran özeti ---
    print("  Katman dengesi (R oranı min–maks) ve çapraz sızıntı "
          "(test genomlarının grubu eğitimde görülmüş payı):", flush=True)
    for n, info in rep["eksenler"].items():
        if n == "temporal":
            bal = (f"eşik {int(info['eşik_yılı'])} | train {info['n_train']}, "
                   f"test {info['n_test']} (R {info['test_R_orani']})")
        else:
            r = info["R_orani"]
            bal = f"R {min(r):.2f}–{max(r):.2f}"
            if "n_grup" in info:
                bal += f" | {info['n_grup']} grup, en büyüğü %{100 * info['en_büyük_grup_payı']:.0f}"
        leak = ", ".join(f"{a} {v:.2f}" for a, v in info["çapraz_sızıntı"].items()
                         if v is not None)
        print(f"    {n:9s} {bal:42s} sızıntı: {leak}", flush=True)

    print("\n  Şişirme baseline'ları, AUROC (katman başına ortalama ± std):", flush=True)
    cols = list(evals)
    print("    " + f"{'':17s}" + "".join(f"{c:>13s}" for c in cols), flush=True)
    for bname, g in bl.groupby("baseline", sort=False):
        cells = []
        for c in cols:
            s = summarize(g[g["scheme"] == c])
            cells.append(fmt(s["auroc_mean"], s["auroc_std"]))
        print("    " + f"{bname:17s}" + "".join(f"{x:>13s}" for x in cells), flush=True)
    # Tanımsız katman oranı: bir eksende katmanların çoğu tek sınıflıysa o
    # eksenin ortalaması güvenilmezdir ve öyle raporlanmalıdır. Ec cefoxitin
    # ülke ekseninde katmanların R oranı 0,00-0,95 arasında geziyor; bazı
    # katmanlarda hiç R kalmıyor ve AUROC tanımsız oluyor.
    tot = bl.groupby("scheme")["auroc"].size()
    und = bl.groupby("scheme")["auroc"].apply(lambda v: int(v.isna().sum()))
    frac = (und / tot).fillna(0.0)
    if und.sum():
        print(f"    (tek sınıflı, tanımsız katman: {und[und > 0].to_dict()})",
              flush=True)
    bad = sorted(frac[frac > max_undefined_frac].index)
    if bad:
        print(f"    UYARI: {', '.join(bad)} ekseninde katmanların "
              f"%{100 * frac[bad].max():.0f}'ı tek sınıflı -- bu eksendeki "
              f"ortalamalar güvenilmez, raporlanırken belirtilmeli.", flush=True)
    # Rapora da gir: makale tablosunda bu eksenleri işaretlemek gerekecek.
    for name, info in rep["eksenler"].items():
        f = float(frac.get(name, 0.0))
        info["tanımsız_katman_oranı"] = round(f, 3)
        info["güvenilmez"] = bool(f > max_undefined_frac)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pair", type=Path, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--test-frac", type=float, default=0.2,
                    help="zaman bölmesinde hedef test payı")
    ap.add_argument("--temporal-cutoff", type=int,
                    help="sabit eşik yılı (verilmezse test payına göre seçilir)")
    ap.add_argument("--temporal-min-test", type=int, default=50,
                    help="zaman bölmesi için asgari test seti boyutu")
    ap.add_argument("--temporal-min-coverage", type=float, default=0.5,
                    help="zaman bölmesi için yıl bilgisi olan genomların asgari payı")
    ap.add_argument("--max-undefined-frac", type=float, default=0.33,
                    help="bir eksende tek sınıflı katman oranı bunu aşarsa "
                         "eksen 'güvenilmez' işaretlenir")
    ap.add_argument("--max-group-frac", type=float, default=0.4,
                    help="bir eksende tek grubun kaplayabileceği azami pay")
    ap.add_argument("--force", action="store_true",
                    help="dondurulmuş bölmeyi yeniden üret (SADECE model sonucu yokken)")
    args, _ = ap.parse_known_args(argv)

    pairs = list(args.pair)
    if args.all:
        # __screen klasörleri tarama havuzudur, modelleme çifti değil (03 --screen)
        pairs += sorted(p.parent for p in args.genomes.glob("*__*/labels.csv")
                        if not p.parent.name.endswith("__screen"))
    pairs = list(dict.fromkeys(pairs))
    if not pairs:
        raise SystemExit(f"çift bulunamadı ({args.genomes.resolve()}); --pair veya --all")
    for p in pairs:
        run_pair(p, args)
    return 0


def _pasted_into_notebook():
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        print('Fonksiyonlar tanımlandı. Sonraki hücrede çalıştırın, ör.:\n'
              'main(["--all"])\n'
              'veya: %run 06_split.py --help')
    else:
        raise SystemExit(main())
