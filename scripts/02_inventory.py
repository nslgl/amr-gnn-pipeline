#!/usr/bin/env python3
"""
Fenotip tablosundan envanter çıkar: hangi tür-antibiyotik çiftlerinde
modelleme yapmaya yetecek, yeterince dengeli veri var?

Çıktı: hedef çiftlerin sıralı listesi + tam sayım tablosu.

Kullanım:
    python 02_inventory.py --in data/raw/bvbrc_amr_lab.tsv --out data/interim
"""

import argparse
from pathlib import Path

import pandas as pd

# Modelleme için minimum eşikler. Bunların altındaki çiftleri makalede
# "veri yetersiz" diye dışarıda bırakacağız -- hakem her ikisini de sorar,
# bu yüzden eşikleri önceden sabitleyip raporluyoruz.
MIN_ISOLATES = 300        # çift başına toplam izolat
MIN_MINORITY = 50         # azınlık sınıfından (genelde R) minimum örnek
MIN_MINORITY_FRAC = 0.05  # azınlık sınıfı oranı


# BV-BRC'nin 'antibiotic' alanında ilaç olmayan kayıtlar da var (fenotip
# tanımları, direnç sınıfı adları). Bunlar çift olarak sayılmamalı.
NOT_A_DRUG = {
    "extended spectrum beta lactamase",
    "extended-spectrum beta-lactamase",
    "esbl",
    "carbapenemase",
    "beta lactamase",
    "beta-lactamase",
    "methicillin resistance",
    "multidrug resistance",
    "vancomycin resistance",
}

# Sefalosporin + klavulanat kombinasyonları TEDAVİ AJANI DEĞİL, CLSI'nin ESBL
# DOĞRULAMA TESTLERİDİR: sefalosporinin MIC'i klavulanat eklenince >=3 iki kat
# düşerse izolat ESBL pozitif sayılır. Buradaki "R/S", ilaca direnç değil testin
# sonucudur ve kural tabanıyla tahmin edilmesi zaten beklenmez. Taramada
# "katalog başarısız" diye hedef listesine giriyorlardı (Ec'de ikisi de n=55,
# pos_rate 0,000) -- bu bir bulgu değil, etiket hatası.
# DİKKAT: amoxicillin/clavulanic acid ve ampicillin/sulbactam gerçek tedavi
# kombinasyonlarıdır, burada YER ALMAZ.
ESBL_CONFIRMATION = {
    "ceftazidime/clavulanic acid", "ceftazidime/clavulanate",
    "cefotaxime/clavulanic acid", "cefotaxime/clavulanate",
    "cefepime/clavulanic acid", "cefepime/clavulanate",
    "ceftriaxone/clavulanic acid", "ceftriaxone/clavulanate",
    "cefpodoxime/clavulanic acid", "cefpodoxime/clavulanate",
}


def drop_non_drugs(df: pd.DataFrame) -> pd.DataFrame:
    bad = df["antibiotic"].isin(NOT_A_DRUG)
    if bad.any():
        print(f"\nİlaç olmayan 'antibiotic' kayıtları atıldı: "
              f"{df.loc[bad, 'antibiotic'].value_counts().to_dict()}")
    esbl = df["antibiotic"].isin(ESBL_CONFIRMATION)
    if esbl.any():
        print(f"ESBL doğrulama testi kayıtları atıldı (tedavi ajanı değil): "
              f"{df.loc[esbl, 'antibiotic'].value_counts().to_dict()}")
    return df[~(bad | esbl)]


def normalize_phenotype(s: pd.Series) -> pd.Series:
    """
    BV-BRC fenotip etiketleri tutarsız yazılmış olabilir.
    Intermediate (I) sınıfını ayrı tutuyoruz; ikili modelde onu
    dışarıda bırakmak mı R'ye katmak mı sorusu ayrı bir ablasyon.
    """
    m = {
        "resistant": "R", "r": "R",
        "susceptible": "S", "s": "S",
        "susceptible-dose dependent": "S",
        "intermediate": "I", "i": "I",
        "non-susceptible": "R",
        "nonsusceptible": "R",
        "reduced susceptibility": "R",
    }
    return s.astype(str).str.strip().str.lower().map(m)


# Yöntem alanı serbest metin: cihaz adları, besiyeri adları, yıllar, farklı
# yazımlar karışık. Sırayla uygulanan kurallarla 6 kategoriye indiriyoruz.
# Sıra önemli: "agar dilution" -> agar, "broth" kuralından önce gelmeli.
METHOD_RULES = [
    # M. tuberculosis: MGIT sıvı ortamda kritik konsantrasyon testi, MIC değil
    ("critical_concentration", r"mgit"),
    ("disk_diffusion",     r"dis[ck]|kirby|bauer|unit_mm"),
    ("gradient_diffusion", r"gradient|e-?test|strip"),
    ("agar_dilution",      r"agar|middlebrook|7h1[01]"),
    ("broth_dilution",     r"broth|microdilution|vitek|phoenix|sensitit|mycotb|"
                           r"biofosun|microscan|beckman|mueller|panel|card"),
    ("mic_unspecified",    r"^\s*mic\s*$"),   # ölçüm türü, yöntem değil
]


def normalize_method(s: pd.Series) -> pd.Series:
    raw = s.fillna("").astype(str).str.strip().str.lower()
    out = pd.Series("unknown", index=s.index)
    assigned = pd.Series(False, index=s.index)
    for label, pat in METHOD_RULES:
        hit = raw.str.contains(pat, regex=True) & ~assigned
        out[hit] = label
        assigned |= hit
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path,
                    default=Path("data/raw/bvbrc_amr_lab.tsv"))
    ap.add_argument("--out", type=Path, default=Path("data/interim"))
    args, _ = ap.parse_known_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.inp, sep="\t", dtype=str)
    print(f"Girdi: {len(df)} satır, {df['genome_id'].nunique()} benzersiz genom")

    df["pheno"] = normalize_phenotype(df["resistant_phenotype"])
    df["antibiotic"] = df["antibiotic"].astype(str).str.strip().str.lower()
    df["method_std"] = normalize_method(df["laboratory_typing_method"])
    df = drop_non_drugs(df)

    # --- Yöntem eşlemesi raporu ---
    print("\nStandart yöntem dağılımı:")
    print(df["method_std"].value_counts().to_string())
    unk = df.loc[df["method_std"] == "unknown", "laboratory_typing_method"]
    unk_vals = unk.fillna("<boş>").value_counts()
    print(f"\n'unknown'a düşen ham değerler (ilk 15 / {len(unk_vals)}):")
    print(unk_vals.head(15).to_string())
    pd.DataFrame({"raw": df["laboratory_typing_method"], "std": df["method_std"]}) \
      .value_counts(dropna=False).rename("n").to_csv(args.out / "method_mapping.csv")

    # --- Etiketsiz ama MIC değeri olan kayıtlar: breakpoint ile geri kazanılabilir ---
    has_mic = df["measurement_value"].notna() & (df["measurement_value"].astype(str).str.strip() != "")
    no_label = df["pheno"].isna()
    rec = df[no_label & has_mic]
    print(f"\nEtiketsiz satır: {int(no_label.sum())} | "
          f"bunlardan MIC değeri olan (breakpoint ile etiketlenebilir): {len(rec)}")
    if len(rec):
        print(rec.groupby("_species").size().sort_values(ascending=False).to_string())

    unmapped = df.loc[no_label & df["resistant_phenotype"].notna(), "resistant_phenotype"]
    if len(unmapped):
        print(f"UYARI: eşlenemeyen fenotip değerleri: {unmapped.unique()[:10]}")

    # Aynı genom-antibiyotik çifti birden fazla kez raporlanmış olabilir.
    # Çelişenleri işaretle, çelişmeyenleri tekilleştir.
    key = ["genome_id", "antibiotic"]
    nunique = df.dropna(subset=["pheno"]).groupby(key)["pheno"].nunique()
    conflicting = nunique[nunique > 1].index
    print(f"Çelişkili genom-antibiyotik çifti: {len(conflicting)} (dışarıda bırakılıyor)")

    clean = (df.dropna(subset=["pheno"])
               .set_index(key)
               .drop(index=conflicting, errors="ignore")
               .reset_index()
               .drop_duplicates(subset=key))

    # Tür x antibiyotik sayımları
    tab = (clean.groupby(["_species", "antibiotic", "pheno"])
                .size().unstack(fill_value=0))
    for c in ("R", "S", "I"):
        if c not in tab.columns:
            tab[c] = 0
    tab["n_RS"] = tab["R"] + tab["S"]
    tab["minority"] = tab[["R", "S"]].min(axis=1)
    tab["minority_frac"] = (tab["minority"] / tab["n_RS"]).fillna(0)
    tab = tab.sort_values("n_RS", ascending=False)

    tab.to_csv(args.out / "inventory_full.csv")

    eligible = tab[(tab["n_RS"] >= MIN_ISOLATES)
                   & (tab["minority"] >= MIN_MINORITY)
                   & (tab["minority_frac"] >= MIN_MINORITY_FRAC)]
    eligible.to_csv(args.out / "inventory_eligible.csv")

    print(f"\nKriterleri karşılayan tür-antibiyotik çifti: {len(eligible)}")
    print(f"Kapsanan tür sayısı: {eligible.index.get_level_values(0).nunique()}")
    print(f"Toplam etiket: {int(eligible['n_RS'].sum())}")
    print("\nEn büyük 25 çift:")
    print(eligible.head(25)[["R", "S", "n_RS", "minority_frac"]].to_string())

    clean.to_parquet(args.out / "phenotypes_clean.parquet", index=False)
    print(f"\nTemiz fenotipler: {args.out / 'phenotypes_clean.parquet'}")
    return 0


if __name__ == "__main__":
    try:
        get_ipython  # type: ignore[name-defined]  # notebook içindeyiz
        main()
    except NameError:
        raise SystemExit(main())
