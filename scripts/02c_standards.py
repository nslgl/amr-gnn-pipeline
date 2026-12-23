#!/usr/bin/env python3
"""
Etiket heterojenliği: fenotip etiketi nereden geliyor ve tutarlı mı?

NEDEN YAZILDI
-------------
07'de beklenmedik bir şey çıktı: Ec x cefoxitin'de ÜLKE bölmesinde modeller
0,5'in ALTINA düştü (amr_class 0,424 hgb / 0,436 logreg, genom büyüklüğü
0,382). Rastgelelik bu kadar sistematik olmaz; belirleyici -> fenotip
ilişkisinin ülkeler arasında YÖN DEĞİŞTİRDİĞİ anlamına gelir.

En olası açıklama, direncin biyolojisi değil ETİKETİN TANIMI: aynı genotip,
farklı test standardı (CLSI/EUCAST), farklı standart yılı ve farklı ölçüm
yöntemi altında farklı R/S alır. Breakpoint'ler hem kurumlar arasında hem
zaman içinde değişiyor. Veri tabanından toplanan fenotiplerle model eğiten
çalışmaların çoğu bunu hesaba katmıyor.

NE ÖLÇÜYOR
----------
Her çift için:
  1. Kapsam: testing_standard / yıl / yöntem alanları ne kadar dolu
  2. Katman başına R oranı: standart, yıl, yöntem ve ülke kırılımında
  3. KATMAN İÇİ AUROC: kural tabanı ve genom büyüklüğü her katmanda ayrı
     ayrı. 0,5'in altına düşen katman "ters dönme" demektir ve asıl kanıt
     budur -- havuzlanmış AUROC bunu gizler.
  4. Ülke x standart çapraz tablosu: ülke ekseni aslında standardı mı
     ölçüyor?
  5. MIC tutarlılığı: aynı ilaç için R ve S etiketlerinin MIC dağılımları
     standartlar arasında örtüşüyor mu

Kullanım:
    python 02c_standards.py --all
    python 02c_standards.py --pair data/genomes/escherichia_coli__cefoxitin
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, HERE / fn)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


F07 = _load("f07s", "07_baselines.py")

MISSING = {"", "-", "nan", "none", "unknown", "nd"}
MIN_STRATUM = 20          # altında AUROC gürültüden ibaret
# Azınlık sınıfı eşiği. İLK SÜRÜMDE YOKTU ve pahalıya mal oluyordu: Ec x
# pip/tazo'da tek dirençli izolatı olan katmanlar AUROC 0,479 veriyor ve
# bu "ters dönme" diye raporlanıyordu. Tek pozitifle AUROC, o pozitifin
# sıralamadaki yerinden ibarettir; bulgu değil gürültüdür.
MIN_MINORITY = 5
N_PERM = 500              # yayılım için permütasyon sayısı


def clean(s, label="bilinmiyor"):
    v = s.astype(str).str.strip()
    return v.where(~v.str.lower().isin(MISSING), label)


def _boot_ci(yy, ss, n_boot=300, seed=0):
    """Katman içi AUROC için önyükleme güven aralığı."""
    rng = np.random.default_rng(seed)
    vals = []
    idx = np.arange(len(yy))
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(yy[b])) < 2:
            continue
        vals.append(roc_auc_score(yy[b], ss[b]))
    if len(vals) < 20:
        return np.nan, np.nan
    return (round(float(np.percentile(vals, 2.5)), 3),
            round(float(np.percentile(vals, 97.5)), 3))


def stratum_auroc(y, score, groups, min_n=None, min_minority=None):
    """
    Her katmanda AYRI AUROC + önyükleme GA. Havuzlanmış değer ters dönmeyi
    gizler; küçük katman ise sahte ters dönme üretir. İkisine de karşı
    korumalıyız: n ve AZINLIK SINIFI eşikleri birlikte uygulanır.
    """
    min_n = MIN_STRATUM if min_n is None else min_n
    min_minority = MIN_MINORITY if min_minority is None else min_minority
    rows = []
    for g in pd.unique(groups):
        m = groups == g
        yy, ss = y[m], score[m]
        n = int(m.sum())
        nR = int(yy.sum())
        minority = min(nR, n - nR)
        base = {"katman": g, "n": n, "n_R": nR,
                "azınlık": minority,
                "R_oranı": round(float(yy.mean()), 3) if n else np.nan}
        if len(np.unique(yy)) < 2:
            rows.append({**base, "auroc": np.nan, "ci_alt": np.nan,
                         "ci_üst": np.nan, "not": "tek sınıflı"})
        elif n < min_n:
            rows.append({**base, "auroc": np.nan, "ci_alt": np.nan,
                         "ci_üst": np.nan, "not": f"n<{min_n}"})
        elif minority < min_minority:
            rows.append({**base, "auroc": np.nan, "ci_alt": np.nan,
                         "ci_üst": np.nan, "not": f"azınlık<{min_minority}"})
        else:
            lo, hi = _boot_ci(yy, ss)
            rows.append({**base, "auroc": round(float(roc_auc_score(yy, ss)), 3),
                         "ci_alt": lo, "ci_üst": hi, "not": ""})
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def spread_test(y, score, groups, n_perm=None, seed=0):
    """
    Katmanlar arası AUROC YAYILIMI rastgeleden fazla mı?

    Gözlenen yayılım = değerlendirilebilir katmanların AUROC'larının n ile
    ağırlıklı standart sapması. Boş hipotez: katman etiketleri anlamsız.
    Etiketleri karıştırıp (katman BOYUTLARI korunarak) yayılımı yeniden
    hesaplıyoruz. p = rastgele yayılımın gözlenene eşit ya da ondan büyük
    çıkma oranı.

    Bu kontrol olmadan "standartlar arasında AUROC 0,45-0,96 arasında
    geziyor" demek anlamsız: küçük katmanlarda bu yayılım zaten şansla
    oluşur.
    """
    n_perm = N_PERM if n_perm is None else n_perm

    def spread(g):
        vals, wts = [], []
        for k in pd.unique(g):
            m = g == k
            yy, ss = y[m], score[m]
            if len(yy) < MIN_STRATUM or min(int(yy.sum()),
                                            len(yy) - int(yy.sum())) < MIN_MINORITY:
                continue
            vals.append(roc_auc_score(yy, ss))
            wts.append(len(yy))
        if len(vals) < 2:
            return np.nan, len(vals)
        v, w = np.array(vals), np.array(wts, float)
        mu = np.average(v, weights=w)
        return float(np.sqrt(np.average((v - mu) ** 2, weights=w))), len(vals)

    obs, k = spread(np.asarray(groups, dtype=object))
    if not np.isfinite(obs):
        return {"yayılım": np.nan, "n_katman": k, "p": np.nan, "boş_ort": np.nan}
    rng = np.random.default_rng(seed)
    g = np.asarray(groups, dtype=object)
    null = []
    for _ in range(n_perm):
        s_, _ = spread(rng.permutation(g))
        if np.isfinite(s_):
            null.append(s_)
    if not null:
        return {"yayılım": round(obs, 3), "n_katman": k, "p": np.nan,
                "boş_ort": np.nan}
    null = np.array(null)
    return {"yayılım": round(obs, 3), "n_katman": k,
            "boş_ort": round(float(null.mean()), 3),
            "p": round(float((null >= obs).mean()), 4)}


def analyse(pair_dir, genomes, args):
    name = pair_dir.name
    antibiotic = name.split("__", 1)[1].replace("_", " ")
    lab = pd.read_csv(pair_dir / "labels.csv", dtype=str)
    lab = lab[lab["pheno"].isin(["R", "S"])].drop_duplicates("genome_id")
    if lab.empty:
        return None
    y = (lab["pheno"] == "R").astype(int).values

    mp = pair_dir / "metadata.csv"
    meta = (pd.read_csv(mp, dtype={"genome_id": str}).drop_duplicates("genome_id")
            .set_index("genome_id") if mp.exists() else pd.DataFrame())
    gid = lab["genome_id"].astype(str)

    print(f"\n{'=' * 72}\n[{name}] {len(lab)} genom (R={int(y.sum())}, "
          f"S={int(len(y) - y.sum())})", flush=True)

    # --- 1) kapsam -------------------------------------------------------
    strata = {}
    for col, lbl in (("testing_standard", "standart_ham"),
                     ("testing_standard_year", "standart_yılı"),
                     ("method_std", "yöntem")):
        v = clean(lab[col]) if col in lab.columns else pd.Series(["bilinmiyor"] * len(lab))
        cov = float((v != "bilinmiyor").mean())
        strata[lbl] = v.values
        print(f"  {lbl:14s} dolu: %{100 * cov:4.0f}   "
              f"değerler: {dict(list(pd.Series(v).value_counts().head(5).items()))}",
              flush=True)

    # STANDART vs GÖNDERİCİ ayrımı.
    # 'CLSI' ve 'clsi' aynı standart ama BV-BRC'de ayrı dizeler ve ayrı
    # AUROC veriyorlar (Kp cefoxitin: 0,646'ya karşı 0,951; aynı ülkede).
    # Yazım farkı standardı değil, veriyi GÖNDEREN hattı işaret ediyor.
    # İkisini ayrı kırılım olarak tutuyoruz:
    #   standart_ham        -> yazım dahil (gönderici vekili)
    #   standart            -> büyük/küçük harf ve boşluk normalleştirilmiş
    # 'standart' anlamsız çıkıp 'standart_ham' anlamlı çıkarsa, etki
    # standardın kendisinden değil gönderen kaynaktan geliyor demektir.
    raw = pd.Series(strata["standart_ham"])
    norm = raw.astype(str).str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    norm = norm.where(norm != "BILINMIYOR", "bilinmiyor")
    strata["standart"] = norm.values
    n_raw, n_norm = raw.nunique(), norm.nunique()
    print(f"  standart       normalleştirme: {n_raw} ham dize -> {n_norm} standart"
          + ("   (YAZIM FARKI VAR: gönderici etkisi ayrıştırılabilir)"
             if n_raw > n_norm else ""), flush=True)
    if "isolation_country" in meta.columns:
        strata["ülke"] = clean(meta["isolation_country"].reindex(gid)).values
    if "collection_year" in meta.columns:
        strata["toplama_yılı"] = clean(meta["collection_year"].reindex(gid)).values

    # --- 2) skorlar: kural tabanı ve genom büyüklüğü ---------------------
    cls_path = pair_dir / "features" / "amr_class_matrix.parquet"
    score_rule = None
    if cls_path.exists():
        cls = pd.read_parquet(cls_path).set_index("genome_id").reindex(gid)
        for mode in ("broad", "narrow"):
            pred, cols = F07.rule_predict(cls, antibiotic, mode)
            if pred is not None:
                score_rule = cls[cols].sum(axis=1).values.astype(float)
                print(f"  kural tabanı ({mode}): {cols}", flush=True)
                break
    size = pd.to_numeric(meta["genome_length"].reindex(gid), errors="coerce").values \
        if "genome_length" in meta.columns else None

    # --- 3) katman içi AUROC --------------------------------------------
    out, spreads = {}, []
    for lbl, g in strata.items():
        if pd.Series(g).nunique() < 2:
            continue
        for sname, sc in (("kural", score_rule), ("genom_büyüklüğü", size)):
            if sc is None or np.all(~np.isfinite(np.asarray(sc, dtype=float))):
                continue
            sc = np.nan_to_num(np.asarray(sc, float))
            ga = np.asarray(g, dtype=object)
            t = stratum_auroc(y, sc, ga)
            t.insert(0, "skor", sname)
            t.insert(0, "kırılım", lbl)
            out[(lbl, sname)] = t
            sp = spread_test(y, sc, ga)
            spreads.append({"pair": name, "kırılım": lbl, "skor": sname, **sp})

    if not out:
        print("  değerlendirilebilir kırılım yok", flush=True)
        return None
    res = pd.concat(out.values(), ignore_index=True)
    res.insert(0, "pair", name)

    # --- 4) ters dönme raporu -------------------------------------------
    ok = res[res["auroc"].notna()]
    flip = ok[(ok["skor"] == "kural") & (ok["auroc"] < 0.5)]
    print("\n  Katman içi AUROC (kural tabanı). Yalnızca n>=%d VE azınlık>=%d "
          "olan katmanlar:" % (MIN_STRATUM, MIN_MINORITY), flush=True)
    kural = ok[ok["skor"] == "kural"]
    sp_df = pd.DataFrame(spreads)
    for lbl, g in kural.groupby("kırılım", sort=False):
        row = sp_df[(sp_df["kırılım"] == lbl) & (sp_df["skor"] == "kural")]
        extra = ""
        if len(row) and np.isfinite(row["p"].iloc[0]):
            extra = (f"   yayılım={row['yayılım'].iloc[0]:.3f} "
                     f"(rastgele {row['boş_ort'].iloc[0]:.3f}, "
                     f"p={row['p'].iloc[0]:.3f})")
        flip = g[(g["auroc"] < 0.5)]
        print(f"    {lbl:14s} {len(g)} katman, AUROC "
              f"{g['auroc'].min():.3f}-{g['auroc'].max():.3f}{extra}"
              + ("   <-- 0,5 ALTI VAR" if len(flip) else ""), flush=True)
        print(g[["katman", "n", "azınlık", "R_oranı", "auroc", "ci_alt",
                 "ci_üst"]].head(8).to_string(index=False, justify="left"),
              flush=True)

    # --- 5) ülke x standart: ülke ekseni standardı mı ölçüyor? ----------
    if "ülke" in strata and "standart" in strata:
        ct = pd.crosstab(pd.Series(strata["ülke"], name="ülke"),
                         pd.Series(strata["standart"], name="standart"))
        keep = ct.sum(axis=1).sort_values(ascending=False).head(8).index
        print("\n  ülke x standart (en büyük 8 ülke):", flush=True)
        print(ct.loc[keep].to_string(), flush=True)
        # Her ülke tek bir standarda mı bağlı? (1,0 ise ülke = standart vekili)
        pur = (ct.max(axis=1) / ct.sum(axis=1)).reindex(keep)
        print(f"  ülke başına baskın standart payı: ortalama "
              f"{pur.mean():.2f} (1,00 = ülke standardın vekili)", flush=True)

    # --- 6) MIC dağılımı standartlar arasında kayıyor mu ----------------
    if {"measurement_value", "measurement_unit"} <= set(lab.columns):
        mic = pd.to_numeric(lab["measurement_value"], errors="coerce")
        if mic.notna().sum() >= 2 * MIN_STRATUM:
            d = pd.DataFrame({"mic": mic.values, "pheno": lab["pheno"].values,
                              "standart": strata["standart"]})
            d = d[d["mic"].notna()]
            piv = d.groupby(["standart", "pheno"])["mic"].median().unstack()
            print("\n  MIC medyanı (standart x fenotip) -- eşik kaymasını "
                  "doğrudan gösterir:", flush=True)
            print(piv.to_string(), flush=True)

    outp = pair_dir / "results"
    outp.mkdir(exist_ok=True)
    res.to_csv(outp / "standards.csv", index=False)
    if spreads:
        pd.DataFrame(spreads).to_csv(outp / "standards_spread.csv", index=False)
    print(f"\n  -> {outp / 'standards.csv'}", flush=True)
    sig = pd.DataFrame(spreads)
    sig = sig[(sig["skor"] == "kural") & (sig["p"] <= 0.05)] if len(sig) else sig
    return {"pair": name, "n": len(lab),
            "0,5_altı_katman": int(len(flip)),
            "anlamlı_yayılım": ", ".join(sig["kırılım"]) if len(sig) else "-"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"))
    ap.add_argument("--pair", type=Path, nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--min-stratum", type=int, default=MIN_STRATUM)
    ap.add_argument("--min-minority", type=int, default=MIN_MINORITY,
                    help="katmanda azınlık sınıfı bundan azsa AUROC hesaplanmaz")
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    args, _ = ap.parse_known_args(argv)
    globals()["MIN_STRATUM"] = args.min_stratum
    globals()["MIN_MINORITY"] = args.min_minority
    globals()["N_PERM"] = args.n_perm

    pairs = list(args.pair)
    if args.all:
        pairs += sorted(p.parent for p in args.genomes.glob("*__*/labels.csv")
                        if not p.parent.name.endswith("__screen"))
    pairs = list(dict.fromkeys(pairs))
    if not pairs:
        raise SystemExit(f"çift bulunamadı ({args.genomes.resolve()})")

    infos = [i for i in (analyse(Path(p), args.genomes, args) for p in pairs) if i]
    if infos:
        print("\n" + "=" * 72)
        print(pd.DataFrame(infos).to_string(index=False))
        print("\n'anlamlı_yayılım': kural tabanının AUROC'u o kırılımın "
              "katmanları arasında RASTGELEDEN fazla değişiyor (permütasyon "
              "p<=0,05). Bu, etiketin tanımının katmanlar arasında değiştiğine "
              "işaret eder ve bir model sorunu değil, VERİ sorunudur.\n"
              "'0,5 altı katman' tek başına kanıt DEĞİLDİR: küçük katmanlarda "
              "şansla oluşur. Azınlık sınıfı eşiği bu yüzden var.")
    return 0


def _pasted_into_notebook():
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        print('Fonksiyonlar tanımlandı. Sonraki hücrede: main(["--all"])')
    else:
        raise SystemExit(main())
