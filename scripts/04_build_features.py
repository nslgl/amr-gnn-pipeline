#!/usr/bin/env python3
"""
Genom önbelleğinden öznitelik matrisleri üret: direnç belirleyicileri
(AMRFinderPlus / TB-Profiler), pangenom (Panaroo) ve k-mer sayımları.

İki katman var:
  1) GENOM düzeyi, önbellekli: her araç her genom için BİR kez çalışır, çıktısı
     data/genomes/features/ altında saklanır. Aynı genom 30 antibiyotikte
     etiketli olsa da AMRFinderPlus bir kez koşar.
  2) ÇİFT düzeyi: <çift>/features/ altında, sadece o çiftin genomlarını içeren
     matrisler. Bu adım ucuzdur, her çalıştırmada yeniden yazılır.

Sızıntı notu: buradaki tüm filtreler ETİKETSİZ (yalnızca çift içinde sabit
sütunları atmak). Panaroo tüm türün genomlarıyla, test genomları dahil,
denetimsiz kurulur -- etiket görmediği için kabul edilebilir, ama Yöntemler'de
"transdüktif pangenom" olarak belirtilmeli.

Kullanım:
    # Kaggle prototipi (BV-BRC GFF ile)
    python 04_build_features.py --pair data/genomes/klebsiella_pneumoniae__meropenem
    # 4090 (Bakta anotasyonu)
    python 04_build_features.py --all --annotation bakta --bakta-db db/bakta \
        --threads 32 --jobs 8
    # Sadece bir aile
    python 04_build_features.py --pair ... --features kmer

Gerekli araçlar (yalnızca istenen aileler için): amrfinder (+ `amrfinder -u`
ile veritabanı), tb-profiler, panaroo, bakta. Kurulum notları README'de.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Tür slug'ı -> hangi direnç aracı, AMRFinderPlus --organism değeri.
# --organism nokta mutasyonlarını (gyrA, ompK36, ...) açar; olmayan türde
# sadece kazanılmış genler raporlanır.
SPECIES = {
    "escherichia_coli":           {"resistome": "amrfinder", "organism": "Escherichia"},
    "klebsiella_pneumoniae":      {"resistome": "amrfinder", "organism": "Klebsiella_pneumoniae"},
    "mycobacterium_tuberculosis": {"resistome": "tbprofiler"},  # AMRFinderPlus TB'yi desteklemiyor
    "salmonella_enterica":        {"resistome": "amrfinder", "organism": "Salmonella"},
    "staphylococcus_aureus":      {"resistome": "amrfinder", "organism": "Staphylococcus_aureus"},
    "pseudomonas_aeruginosa":     {"resistome": "amrfinder", "organism": "Pseudomonas_aeruginosa"},
    "acinetobacter_baumannii":    {"resistome": "amrfinder", "organism": "Acinetobacter_baumannii"},
    "enterococcus_faecium":       {"resistome": "amrfinder", "organism": "Enterococcus_faecium"},
    "streptococcus_pneumoniae":   {"resistome": "amrfinder", "organism": "Streptococcus_pneumoniae"},
    "campylobacter_jejuni":       {"resistome": "amrfinder", "organism": "Campylobacter"},
}

FAMILIES = ("resistome", "pgfam", "pangenome", "kmer")


# ==========================================================================
# Ortak yardımcılar
# ==========================================================================

def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def norm_id(header):
    """
    Contig kimliğini araçlar arası ORTAK biçime getir. BV-BRC FASTA ve GFF
    'accn|NZ_XXX' kullanıyor; '|' Panaroo/Bakta'da sorun çıkarıyor. Aynı
    fonksiyon her yerde kullanıldığı için AMRFinder koordinatları ile pangenom
    gen konumları aynı contig adlarına bağlanır (05'te graf kenarları için şart).
    """
    tok = header.split()[0] if header.strip() else ""
    if tok.startswith("accn|"):
        tok = tok[5:]
    return tok.replace("|", "_")


def read_fasta_gz(path):
    """[(contig_id, sekans_bytes)] -- başlıklar normalize edilmiş."""
    recs, cur, buf = [], None, []
    with gzip.open(path, "rb") as fh:
        for line in fh:
            line = line.rstrip(b"\r\n")
            if line.startswith(b">"):
                if cur is not None:
                    recs.append((cur, b"".join(buf)))
                cur, buf = norm_id(line[1:].decode()), []
            elif line:
                buf.append(line.strip())
    if cur is not None:
        recs.append((cur, b"".join(buf)))
    ids = [r[0] for r in recs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"normalize sonrası tekrar eden contig kimliği: {path.name}")
    return recs


def fasta_text(recs, width=80):
    out = []
    for cid, seq in recs:
        out.append(f">{cid}\n")
        s = seq.decode()
        out.extend(s[i:i + width] + "\n" for i in range(0, len(s), width))
    return "".join(out)


def write_plain_fasta(gz_path, dest):
    recs = read_fasta_gz(gz_path)
    dest.write_text(fasta_text(recs))
    return recs


def atomic_write_bytes(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def run_cmd(cmd, log_path, cwd=None):
    """Komutu çalıştır, tüm çıktıyı log'a yaz; (returncode, log_kuyruğu)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as log:
        log.write(" ".join(map(str, cmd)) + "\n\n")
        log.flush()
        try:
            rc = subprocess.run(list(map(str, cmd)), stdout=log,
                                stderr=subprocess.STDOUT, cwd=cwd).returncode
        except FileNotFoundError as e:
            log.write(str(e))
            rc = 127
    tail = log_path.read_text(errors="replace").strip().splitlines()[-3:]
    return rc, " | ".join(tail)[-300:]


def tool_version(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        txt = (r.stdout + r.stderr).strip()
        return " ".join(txt.split())[:200] if txt else None
    except Exception:
        return None


# Araç çıktısının tamamı parmak izi olarak kullanılamaz: AMRFinderPlus çıktıya
# "Running: amrfinder --database ..." satırını da basıyor, yani ÇAĞRI BİÇİMİ
# dizeye giriyor. --amrfinder-db ile koşmak, aynı veritabanıyla bile sahte
# uyuşmazlık üretiyordu. Karşılaştırmayı sürüm numarasına indirgiyoruz; ham
# dize bilgi olarak saklanmaya devam ediyor.
VERSION_KEY_PATTERNS = {
    "amrfinder_db": [r"database version:\s*(\S+)"],
    "amrfinder":    [r"software version:\s*(\S+)", r"^(\d\S*)$"],
    "tbprofiler":   [r"version\s+(\d\S*)"],
    "panaroo":      [r"(\d+\.\d\S*)"],
    "bakta":        [r"(\d+\.\d\S*)"],
}


def version_key(tool, raw):
    """Karşılaştırılabilir sürüm çekirdeği; tanınmazsa ham dize."""
    if not raw:
        return None
    s = " ".join(str(raw).split())
    for pat in VERSION_KEY_PATTERNS.get(tool, []):
        m = re.search(pat, s, re.I)
        if m:
            return m.group(1)
    return s


def require(tool, hint):
    if shutil.which(tool) is None:
        raise SystemExit(f"'{tool}' bulunamadı. {hint}")


class Ctx:
    """Yollar ve parametreler; alt süreçlere pickle ile geçebilsin diye düz nesne."""
    def __init__(self, args):
        self.cache = args.genomes
        self.feat = args.genomes / "features"
        self.tmp = self.feat / "tmp"
        self.annotation = args.annotation
        self.k = args.kmer_k
        self.job_threads = max(1, args.threads // args.jobs)
        self.amrfinder_db = args.amrfinder_db
        self.bakta_db = args.bakta_db

    def fasta(self, gid):
        return self.cache / "fasta" / f"{gid}.fna.gz"

    def logp(self, tool, gid):
        return self.feat / "logs" / tool / f"{gid}.log"


def _tmpdir(ctx):
    ctx.tmp.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=ctx.tmp)


# ==========================================================================
# 1) Direnç belirleyicileri
# ==========================================================================

# AMRFinderPlus v3 ve v4 sütun adları farklı; ikisini de okuyoruz.
AMRF_COLS = {
    "contig":    ["Contig id"],
    "start":     ["Start"],
    "stop":      ["Stop"],
    "strand":    ["Strand"],
    "symbol":    ["Element symbol", "Gene symbol"],
    "type":      ["Type", "Element type"],
    "subtype":   ["Subtype", "Element subtype"],
    "drug_class": ["Class"],
    "subclass":  ["Subclass"],
    "method":    ["Method"],
    "coverage":  ["% Coverage of reference", "% Coverage of reference sequence"],
    "identity":  ["% Identity to reference", "% Identity to reference sequence"],
}


def amrfinder_job(gid, ctx, organism):
    out = ctx.feat / "amrfinder" / f"{gid}.tsv"
    if out.exists():
        return {"genome_id": gid, "tool": "amrfinder", "status": "cached"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _tmpdir(ctx) as td:
        td = Path(td)
        fa = td / f"{gid}.fna"
        write_plain_fasta(ctx.fasta(gid), fa)
        cmd = ["amrfinder", "-n", fa, "--plus", "--threads", ctx.job_threads,
               "--name", gid, "-o", td / "out.tsv"]
        if organism:
            cmd += ["--organism", organism]
        if ctx.amrfinder_db:
            cmd += ["--database", ctx.amrfinder_db]
        rc, tail = run_cmd(cmd, ctx.logp("amrfinder", gid))
        if rc != 0 or not (td / "out.tsv").exists():
            return {"genome_id": gid, "tool": "amrfinder", "status": "failed", "note": tail}
        atomic_write_bytes(out, (td / "out.tsv").read_bytes())
    return {"genome_id": gid, "tool": "amrfinder", "status": "ok"}


def parse_amrfinder(path, gid):
    df = pd.read_csv(path, sep="\t", dtype=str)
    out = pd.DataFrame(index=df.index)
    for k, alts in AMRF_COLS.items():
        col = next((c for c in alts if c in df.columns), None)
        out[k] = df[col] if col else pd.NA
    out["genome_id"] = gid
    out["tool"] = "amrfinder"
    is_point = out["subtype"].fillna("").str.upper().eq("POINT") | \
        out["method"].fillna("").str.upper().str.startswith("POINT")
    out["kind"] = np.where(is_point, "point", "gene")
    out["feature"] = out["symbol"]
    # Nokta mutasyonunda sembol 'gyrA_S83L'; gen adı alt çizgiden önceki kısım.
    out["gene"] = np.where(is_point, out["symbol"].str.split("_").str[0], out["symbol"])
    for c in ("start", "stop"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    for c in ("coverage", "identity"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.drop(columns="symbol")


def tbprofiler_job(gid, ctx, _organism=None):
    out = ctx.feat / "tbprofiler" / f"{gid}.json"
    if out.exists():
        return {"genome_id": gid, "tool": "tbprofiler", "status": "cached"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _tmpdir(ctx) as td:
        td = Path(td)
        fa = td / f"{gid}.fna"
        write_plain_fasta(ctx.fasta(gid), fa)
        cmd = ["tb-profiler", "profile", "--fasta", fa, "--prefix", gid,
               "--dir", td / "run", "--threads", ctx.job_threads]
        rc, tail = run_cmd(cmd, ctx.logp("tbprofiler", gid))
        res = td / "run" / "results" / f"{gid}.results.json"
        if rc != 0 or not res.exists():
            return {"genome_id": gid, "tool": "tbprofiler", "status": "failed", "note": tail}
        atomic_write_bytes(out, res.read_bytes())
    return {"genome_id": gid, "tool": "tbprofiler", "status": "ok"}


def _tb_drugs(v):
    """TB-Profiler v4 'drugs' ve v6 'annotation' biçimlerinden ilaç adları."""
    drugs = set()
    for d in v.get("drugs") or []:
        if isinstance(d, dict) and d.get("drug"):
            drugs.add(d["drug"])
    for a in v.get("annotation") or []:
        if isinstance(a, dict) and a.get("drug"):
            drugs.add(a["drug"])
    for d in v.get("gene_associated_drugs") or []:
        drugs.add(str(d))
    return ";".join(sorted(drugs)) or pd.NA


def parse_tbprofiler(path, gid):
    """
    dr_variants: bilinen direnç mutasyonları. other_variants: aday direnç
    genlerindeki sınıflandırılmamış varyantlar -- model için değerli (kural
    tabanlı yaklaşımın göremediği sinyal), bu yüzden ayrı 'type' ile tutuyoruz.
    """
    d = json.loads(Path(path).read_text())
    rows = []
    for key, typ in (("dr_variants", "DR"), ("other_variants", "OTHER")):
        for v in d.get(key) or []:
            gene = v.get("gene_name") or v.get("gene") or v.get("locus_tag")
            change = v.get("change") or v.get("nucleotide_change")
            rows.append({
                "genome_id": gid, "tool": "tbprofiler",
                "feature": f"{gene}_{change}", "gene": gene,
                "kind": v.get("type") or "variant", "type": typ,
                "subtype": pd.NA, "drug_class": _tb_drugs(v), "subclass": pd.NA,
                "method": pd.NA, "contig": pd.NA,
                "start": v.get("genome_pos"), "stop": v.get("genome_pos"),
                "strand": pd.NA, "coverage": pd.NA,
                "identity": v.get("freq"),
            })
    lineage = {"genome_id": gid,
               "main_lineage": d.get("main_lineage") or d.get("main_lin"),
               "sub_lineage": d.get("sub_lineage") or d.get("sublin")}
    df = pd.DataFrame(rows)
    if not df.empty:
        df["start"] = pd.to_numeric(df["start"], errors="coerce").astype("Int64")
        df["stop"] = pd.to_numeric(df["stop"], errors="coerce").astype("Int64")
        df["identity"] = pd.to_numeric(df["identity"], errors="coerce")
    return df, lineage


# ---------------------------------------------------------------------------
# TB-Profiler'ın KENDİ ilaç kararı
# ---------------------------------------------------------------------------
# Kaynak: pathogenprofiler.get_dr_summary (TB-Profiler 6.x'in metin/CSV
# raporunu üreten fonksiyon). Orada bir ilaç şu kuralla "R" işaretleniyor:
#
#     dr_variants içinde, annotation'ı type == "drug_resistance" olan ve o
#     ilacı adlandıran en az bir kayıt varsa R; yoksa boş (duyarlı).
#
# Yani karar bizim sınıf sayma kuralımız değil, aracın yayımlanmış kararıdır.
# Hakem "kural tabanını siz kurdunuz, karşılaştırma adil mi" dediğinde
# gösterilecek olan sütun budur. other_variants hiç karara girmez.
#
# Panel: aracın hakkında karar verebildiği ilaç kümesi. Veriden türetiyoruz
# (kohorttaki bütün JSON'larda geçen ilaç adlarının birleşimi), çünkü panel
# veritabanı sürümüne göre değişiyor ve sabit liste eskiyor. Panelde olmayan
# bir ilaç için araç "duyarlı" demiyor, "bilmiyorum" diyor; bu ikisini
# ayırmak zorundayız.

def _dr_variant_drugs(v):
    """Tek bir dr_variant'ın karara giren ilaçları."""
    out = []
    for d in v.get("drugs") or []:
        if isinstance(d, dict) and d.get("drug"):
            out.append(str(d["drug"]).strip().lower())
    if not out:                      # drugs alanı yoksa annotation'a düş
        for a in v.get("annotation") or []:
            if isinstance(a, dict) and a.get("type") == "drug_resistance" \
                    and a.get("drug"):
                out.append(str(a["drug"]).strip().lower())
    return out


def _panel_drugs(v):
    """Varyantın ilişkili olduğu ilaçlar -- karara değil, panele katkı."""
    out = [str(x).strip().lower() for x in (v.get("gene_associated_drugs") or [])]
    for a in v.get("annotation") or []:
        if isinstance(a, dict) and a.get("drug"):
            out.append(str(a["drug"]).strip().lower())
    return out


def tbprofiler_calls(path, gid):
    """(kayıt, panel) -- aracın bu genom için ilaç bazında kararı."""
    d = json.loads(Path(path).read_text())
    called, panel = set(), set()
    for v in d.get("dr_variants") or []:
        names = _dr_variant_drugs(v)
        called.update(names)
        panel.update(names)
        panel.update(_panel_drugs(v))
    for v in d.get("other_variants") or []:
        panel.update(_panel_drugs(v))
    rec = {"genome_id": gid,
           "drtype": d.get("drtype"),
           "n_dr_variants": len(d.get("dr_variants") or []),
           "drugs_R": ";".join(sorted(called))}
    return rec, panel


def tbprofiler_call_matrix(paths):
    """
    paths: {genome_id: json yolu}
    Dönen: (0/1 matris [genom x panel ilacı], kayıt tablosu, panel kümesi)
    Panelde olup hiç R çıkmayan ilaç sütunu da korunur (sabit 0) -- aracın
    "hepsi duyarlı" kararı da bir karardır ve ölçülmelidir.
    """
    recs, panel = [], set()
    for g, p in paths.items():
        try:
            rec, pn = tbprofiler_calls(p, g)
        except Exception as e:
            print(f"  {g} TB-Profiler kararı okunamadı: {e}", flush=True)
            continue
        recs.append(rec)
        panel |= pn
    if not recs:
        return pd.DataFrame(), pd.DataFrame(), set()
    tab = pd.DataFrame(recs).set_index("genome_id")
    cols = sorted(panel)
    mat = pd.DataFrame(0, index=tab.index, columns=cols, dtype=np.int8)
    for g, s in tab["drugs_R"].items():
        for drug in str(s).split(";"):
            if drug and drug in mat.columns:
                mat.at[g, drug] = 1
    mat.index.name = "genome_id"
    return mat, tab.reset_index(), panel


def _split_multi(series):
    """'rifampicin;isoniazid' veya 'QUINOLONE/FLUOROQUINOLONE' -> ayrı etiketler."""
    return (series.astype("string").str.split(r"[;/]")
            .apply(lambda v: [x.strip() for x in v if x and x.strip()] if isinstance(v, list)
                   else []))


# Hangi bulgular "doğrulanmış direnç belirleyicisi" sayılır?
#   AMRFinderPlus: type == AMR  (STRESS = biyosit/metal, VIRULENCE = virülans)
#   TB-Profiler  : type == DR   (OTHER = sınıflandırılmamış varyant)
CONFIDENT_TYPES = {"AMR", "DR"}


def confident_mask(hits):
    """
    Doğrulanmış belirleyiciler. TB-Profiler'da OTHER varyantları DR'leri 18:1
    eziyor (prototipte 3.720'ye 202) ve soy belirteçleriyle dolu; hepsini tek
    sınıf sütununda toplamak gerçek sinyali yok ediyordu (rifampisin kural
    tabanı 0,57 çıkmıştı, oysa rpoB DR varyantı R'lerin %93'ünde var).
    """
    if "type" not in hits.columns:
        return pd.Series(True, index=hits.index)
    t = hits["type"].astype("string").str.upper()
    if not t.isin(CONFIDENT_TYPES).any():
        return pd.Series(True, index=hits.index)   # beklenmeyen şema: hepsini al
    return t.isin(CONFIDENT_TYPES).fillna(False)


def build_aggregates(hits, have):
    """
    Varyant düzeyinin ÜSTÜNDE iki katman. Gerekçe (prototipte ölçüldü):
    Kp x meropenem'de karbapenemaz sinyali alellere bölünüyor -- KPC-2 17,
    OXA-232 13, NDM-1 11, OXA-48 8, NDM-5 5 genom; toplamı ~56 ve R sayısı 55.
    Tek tek hiçbiri ayırt edici görünmüyor, toplamı neredeyse tam ayırıyor.

      gene  : alel/varyant ayrımı silinir (blaKPC-2 -> blaKPC, rpoB_p.S450L -> rpoB)
      class : işlevsel sınıf, YALNIZCA doğrulanmış belirleyicilerden
              (AMRFinder 'subclass': OXA-48 -> CARBAPENEM ama OXA-1 ->
              BETA-LACTAM; TB-Profiler'da ilaç adları). SAYIM tutar, çünkü
              "iki karbapenemaz" ile "bir karbapenemaz" aynı şey değil.
      class_other : doğrulanmamış bulgular (TB'de OTHER varyantları). Ayrı
              tutuluyor ki hem kural tabanı bozulmasın hem ablasyon yapılabilsin.
    """
    out = {}
    if hits.empty:
        return out
    g = hits.copy()
    # gen ailesi: nokta mutasyonlarında 'gene' zaten gen adı; kazanılmış
    # genlerde alel son ekini at (blaKPC-2 -> blaKPC, aac(6')-Ib-cr korunur)
    fam = g["gene"].astype("string").str.replace(r"-\d+[a-z]?$", "", regex=True)
    g["family"] = fam.fillna(g["gene"])
    out["gene"] = (pd.crosstab(g["genome_id"], g["family"]).clip(upper=1)
                   .reindex(have, fill_value=0).astype(np.int8))

    key = g["subclass"].astype("string")
    key = key.where(key.notna() & (key.str.strip() != ""), g["drug_class"].astype("string"))
    g["_cls"] = _split_multi(key)
    conf = confident_mask(g)
    for name, sub in (("class", g[conf]), ("class_other", g[~conf])):
        if sub.empty:
            continue
        # reset_index: explode tekrar eden indeks üretiyor, crosstab onu reddediyor
        ex = (sub[["genome_id", "_cls"]].explode("_cls").dropna(subset=["_cls"])
              .reset_index(drop=True))
        if len(ex):
            out[name] = (pd.crosstab(ex["genome_id"], ex["_cls"])
                         .reindex(have, fill_value=0).astype(np.int16))
    return out


RESISTOME = {
    "amrfinder": (amrfinder_job, "amrfinder", ".tsv"),
    "tbprofiler": (tbprofiler_job, "tbprofiler", ".json"),
}


# ==========================================================================
# 2) k-mer sayımı (saf numpy; dış araç yok)
# ==========================================================================

_LUT = np.full(256, 4, dtype=np.uint8)
for _b, _v in zip(b"ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)):
    _LUT[_b] = _v


def revcomp_codes(codes, k):
    rc = np.zeros_like(codes)
    x = codes.copy()
    for _ in range(k):
        rc = rc * 4 + (3 - (x & 3))
        x >>= 2
    return rc


_CANON_CACHE = {}


def canonical_codes(k):
    """Kanonik k-mer kodları (kendi ters tümleyeninden küçük/eşit olanlar), sıralı."""
    if k not in _CANON_CACHE:
        codes = np.arange(4 ** k, dtype=np.int64)
        _CANON_CACHE[k] = codes[codes <= revcomp_codes(codes, k)]
    return _CANON_CACHE[k]


def count_kmers(recs, k):
    """Kanonik k-mer sayımları; N içeren pencereler atlanır. uint16'ya kırpılır."""
    full = np.zeros(4 ** k, dtype=np.int64)
    for _, seq in recs:
        s = _LUT[np.frombuffer(seq, dtype=np.uint8)]
        n = len(s) - k + 1
        if n <= 0:
            continue
        bad = np.concatenate([[0], np.cumsum(s == 4)])
        ok = (bad[k:] - bad[:-k]) == 0
        v = np.where(s == 4, 0, s).astype(np.int64)
        fwd = np.zeros(n, dtype=np.int64)
        rev = np.zeros(n, dtype=np.int64)
        for j in range(k):
            fwd = fwd * 4 + v[j:j + n]
            rev = rev * 4 + (3 - v[k - 1 - j:k - 1 - j + n])
        canon = np.minimum(fwd, rev)[ok]
        full += np.bincount(canon, minlength=4 ** k)
    return np.minimum(full[canonical_codes(k)], 65535).astype(np.uint16)


def kmer_job(gid, ctx, _organism=None):
    out = ctx.feat / f"kmer{ctx.k}" / f"{gid}.npy"
    if out.exists():
        return {"genome_id": gid, "tool": f"kmer{ctx.k}", "status": "cached"}
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        counts = count_kmers(read_fasta_gz(ctx.fasta(gid)), ctx.k)
    except Exception as e:
        return {"genome_id": gid, "tool": f"kmer{ctx.k}", "status": "failed", "note": str(e)}
    tmp = out.with_name(out.stem + ".tmp.npy")
    np.save(tmp, counts)
    tmp.replace(out)
    return {"genome_id": gid, "tool": f"kmer{ctx.k}", "status": "ok"}


# ==========================================================================
# 3) Anotasyon + Panaroo
# ==========================================================================

def bakta_job(gid, ctx, _organism=None):
    out = ctx.cache / "gff" / "bakta" / f"{gid}.gff3.gz"
    if out.exists():
        return {"genome_id": gid, "tool": "bakta", "status": "cached"}
    out.parent.mkdir(parents=True, exist_ok=True)
    with _tmpdir(ctx) as td:
        td = Path(td)
        fa = td / f"{gid}.fna"
        write_plain_fasta(ctx.fasta(gid), fa)
        # --keep-contig-headers: contig adları norm_id ile aynı kalsın
        cmd = ["bakta", "--db", ctx.bakta_db, "--output", td / "run",
               "--prefix", "ann", "--threads", ctx.job_threads,
               "--keep-contig-headers", "--skip-plot", "--force", fa]
        rc, tail = run_cmd(cmd, ctx.logp("bakta", gid))
        gff = td / "run" / "ann.gff3"
        if rc != 0 or not gff.exists():
            return {"genome_id": gid, "tool": "bakta", "status": "failed", "note": tail}
        atomic_write_bytes(out, gzip.compress(gff.read_bytes(), compresslevel=6))
    return {"genome_id": gid, "tool": "bakta", "status": "ok"}


def annotation_path(ctx, gid):
    if ctx.annotation == "bakta":
        return ctx.cache / "gff" / "bakta" / f"{gid}.gff3.gz"
    return ctx.cache / "gff" / "bvbrc_api" / f"{gid}.gff.gz"   # 03, API'den tek tip


def bvbrc_gff_for_panaroo(gff_gz, fasta_gz, max_drop=0.05):
    """
    BV-BRC GFF'ini Panaroo'nun beklediği biçime getir: sadece CDS satırları,
    contig adları norm_id ile, ID'lerde '|' yok, sonda ##FASTA bölümü.
    Contig'e oturmayan CDS oranı max_drop'u geçerse hata (eşleşme bozuk demek).
    """
    recs = read_fasta_gz(fasta_gz)
    lens = {cid: len(seq) for cid, seq in recs}
    # Yedek eşleşme: API accession'ı ile FASTA başlığı sürüm ekinde ayrışabilir
    # (CP021960 / CP021960.1). Sadece tek anlamlı eşleşmeleri kullan.
    base = {}
    for cid in lens:
        base.setdefault(re.sub(r"\.\d+$", "", cid), []).append(cid)
    alias = {b: v[0] for b, v in base.items() if len(v) == 1 and b not in lens}
    keep, n_cds, dropped = [], 0, 0
    with gzip.open(gff_gz, "rt") as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) != 9 or f[2] != "CDS":
                continue
            n_cds += 1
            cid = norm_id(f[0])
            if cid not in lens:
                bare = re.sub(r"\.\d+$", "", cid)
                cid = (alias.get(cid) or (bare if bare in lens else None)
                       or alias.get(bare) or cid)
            try:
                s, e = int(f[3]), int(f[4])
            except ValueError:
                dropped += 1
                continue
            if cid not in lens or not (1 <= s <= e <= lens[cid]):
                dropped += 1
                continue
            f[0] = cid
            f[8] = f[8].replace("|", "_")
            keep.append("\t".join(f))
    if n_cds == 0 or dropped / n_cds > max_drop:
        raise ValueError(f"{dropped}/{n_cds} CDS contig'lere oturmadı")
    head = ["##gff-version 3"] + [f"##sequence-region {c} 1 {n}" for c, n in lens.items()]
    return "\n".join(head + keep) + "\n##FASTA\n" + fasta_text(recs), n_cds, dropped


def genome_set_hash(ids):
    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()[:12]


def run_panaroo(species, gids, ctx, args):
    """
    Tür düzeyinde tek pangenom. Önceki koşu istenen genomları kapsıyorsa
    yeniden kullanılır.

    Kapsamıyorsa VARSAYILAN: yalnızca istenen genomlarla yeniden kurulur.
    --panaroo-union verilirse eski ve yeni kümenin birleşimi kullanılır; bu
    diğer çiftlerin küme kimliklerini korur ama maliyeti patlatır (prototipte
    alt küme seçimi değişince 200 yerine 353 genomla kuruldu ve 1 saat yerine
    4 saat sürdü; Panaroo'nun maliyeti genom sayısıyla kabaca karesel artar).
    """
    run_dir = ctx.feat / "panaroo" / f"{species}__{ctx.annotation}"
    done = run_dir / "DONE"
    prev = set()
    if done.exists():
        prev = set((run_dir / "genomes.txt").read_text().split())
        if set(gids) <= prev:
            print(f"  Panaroo [{species}/{ctx.annotation}]: önceki koşu yeterli "
                  f"({len(prev)} genom, {done.read_text().strip()})", flush=True)
            return run_dir
        if args.panaroo_union:
            print(f"  Panaroo: yeni genom var, BİRLEŞİM ({len(prev | set(gids))}) "
                  f"üzerinde yeniden kuruluyor (--panaroo-union). Maliyet yüksek.",
                  flush=True)
        else:
            print(f"  Panaroo: istenen küme önceki koşudan farklı "
                  f"({len(prev)} -> {len(gids)} genom); yalnızca istenen genomlarla "
                  f"yeniden kuruluyor. Bu türün diğer çiftlerinin pangenom sütunları "
                  f"artık FARKLI bir koşudan gelir; onları da 04'ten geçirin.",
                  flush=True)
            prev = set()
    target = sorted(prev | set(gids))

    inp = run_dir / "input"
    inp.mkdir(parents=True, exist_ok=True)
    usable, prep_fail = [], []
    for gid in target:
        dest = inp / f"{gid.replace('.', '_')}.gff"   # Panaroo uzantıyı ilk noktadan kesebiliyor
        src = annotation_path(ctx, gid)
        if not src.exists():
            prep_fail.append((gid, "anotasyon yok"))
            continue
        if not dest.exists():
            try:
                if ctx.annotation == "bvbrc":
                    txt, _, _ = bvbrc_gff_for_panaroo(src, ctx.fasta(gid))
                    dest.write_text(txt)
                else:
                    dest.write_bytes(gzip.decompress(src.read_bytes()))
            except Exception as e:
                prep_fail.append((gid, str(e)[:120]))
                continue
        usable.append(gid)
    if prep_fail:
        print(f"  Panaroo girdisi hazırlanamayan {len(prep_fail)} genom "
              f"(ilk 5): {prep_fail[:5]}", flush=True)
    if len(usable) < 3:
        print("  Panaroo: yeterli genom yok, atlanıyor", flush=True)
        return None

    lst = run_dir / "input_list.txt"
    lst.write_text("\n".join(str(inp / f"{g.replace('.', '_')}.gff") for g in usable) + "\n")
    out_tmp = run_dir / "out.tmp"
    shutil.rmtree(out_tmp, ignore_errors=True)
    out_tmp.mkdir()
    cmd = ["panaroo", "-i", lst, "-o", out_tmp, "--clean-mode", args.panaroo_mode,
           "--remove-invalid-genes", "-t", args.threads]
    print(f"  Panaroo çalışıyor: {len(usable)} genom, mod={args.panaroo_mode}, "
          f"{args.threads} çekirdek...", flush=True)
    rc, tail = run_cmd(cmd, ctx.feat / "logs" / "panaroo" / f"{species}__{ctx.annotation}.log")
    if rc != 0 or not (out_tmp / "gene_presence_absence.Rtab").exists():
        print(f"  Panaroo BAŞARISIZ: {tail}", flush=True)
        return None
    out = run_dir / "out"
    shutil.rmtree(out, ignore_errors=True)
    out_tmp.replace(out)
    (run_dir / "genomes.txt").write_text("\n".join(usable) + "\n")
    done.write_text(f"{genome_set_hash(usable)} {now()}\n")
    if not args.keep_panaroo_input:
        shutil.rmtree(inp, ignore_errors=True)
    return run_dir


def read_pangenome(run_dir, gids):
    rtab = pd.read_csv(run_dir / "out" / "gene_presence_absence.Rtab",
                       sep="\t", index_col=0)
    name2gid = {g.replace(".", "_"): g for g in gids}
    cols = [c for c in rtab.columns if c in name2gid]
    m = rtab[cols].T.astype(np.int8)
    m.index = [name2gid[c] for c in m.index]
    m.index.name = "genome_id"
    return m


# ==========================================================================
# Orkestrasyon
# ==========================================================================

def run_jobs(fn, gids, ctx, organism, jobs, label, processes=False):
    """Genom düzeyi işleri paralel çalıştır; durum listesi döndür."""
    if not gids:
        return []
    Pool = ProcessPoolExecutor if processes else ThreadPoolExecutor
    res, done = [], 0
    print(f"  {label}: {len(gids)} genom, {jobs} paralel", flush=True)
    with Pool(max_workers=jobs) as ex:
        futs = [ex.submit(fn, g, ctx, organism) for g in gids]
        for fut in as_completed(futs):
            try:
                res.append(fut.result())
            except Exception as e:  # tek genom tüm koşuyu düşürmesin
                res.append({"genome_id": "?", "tool": label, "status": "failed",
                            "note": repr(e)[:300]})
            done += 1
            if done % 50 == 0 or done == len(gids):
                bad = sum(r["status"] == "failed" for r in res)
                print(f"    {done}/{len(gids)} (başarısız {bad})", flush=True)
    bad = [r for r in res if r["status"] == "failed"]
    for r in bad[:5]:
        print(f"    HATA {r['genome_id']}: {r.get('note', '')}", flush=True)
    return res


def load_pair(pair_dir, max_genomes=0, seed=0):
    """
    Çiftin genom kimlikleri. max_genomes > 0 ise FENOTİPE GÖRE TABAKALI rastgele
    alt küme (sabit seed ile deterministik) -- boru hattını test etmek için;
    bu alt kümeyle üretilen metrikler raporlanmaz.

    Neden tabakalı rastgele: genome_id'ye göre ilk N genom, BV-BRC'ye yüklenme
    partisiyle ilişkili ve parti de fenotiple ilişkili. İlk sürüm böyle
    örnekliyordu ve R oranı kayıyordu (meropenem %45 -> %55, TB %30 -> %18).
    """
    lab = pd.read_csv(pair_dir / "labels.csv", dtype={"genome_id": str})
    species = pair_dir.name.split("__")[0]
    if max_genomes and max_genomes < len(lab):
        frac = max_genomes / len(lab)
        parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
                 for _, g in lab.groupby("pheno")]
        lab = pd.concat(parts)
    return species, sorted(lab["genome_id"].tolist())


def build_pair(pair_dir, species, gids, ctx, args, panaroo_dirs, versions):
    """Genom önbelleğinden çift düzeyi matrisleri yaz."""
    fdir = pair_dir / "features"
    fdir.mkdir(exist_ok=True)
    status = pd.DataFrame({"genome_id": gids}).set_index("genome_id")
    # Tek aileyle çalıştırınca önceki ailelerin kaydı silinmesin: birleştir.
    vpath = fdir / "versions.json"
    info = json.loads(vpath.read_text()) if vpath.exists() else {}
    if info.get("n_genomes") not in (None, len(gids)):
        info = {}  # etiket kümesi değişmiş; eski kayıt geçersiz
    info.update({"pair": pair_dir.name, "species": species, "n_genomes": len(gids),
                 "built_at": now()})
    info.setdefault("tools", {}).update({k: v for k, v in versions.items() if v})
    spath = fdir / "feature_status.csv"
    if spath.exists() and info:
        old = pd.read_csv(spath, dtype={"genome_id": str}).set_index("genome_id")
        status = status.join(old, how="left")
        status = status.where(status.notna(), False).astype(bool)

    # --- direnç belirleyicileri ---
    if "resistome" in args.features:
        tool = SPECIES.get(species, {}).get("resistome", "amrfinder")
        _, sub, ext = RESISTOME[tool]
        long_parts, lineages, have = [], [], []
        for g in gids:
            p = ctx.feat / sub / f"{g}{ext}"
            if not p.exists():
                continue
            have.append(g)
            if tool == "amrfinder":
                long_parts.append(parse_amrfinder(p, g))
            else:
                df, lin = parse_tbprofiler(p, g)
                long_parts.append(df)
                lineages.append(lin)
        long_parts = [d for d in long_parts if not d.empty]
        hits = pd.concat(long_parts, ignore_index=True) if long_parts else pd.DataFrame(
            columns=["genome_id", "feature"])
        hits.to_parquet(fdir / "amr_hits.parquet", index=False)
        # Hiç bulgu olmayan genom = sıfır satırı (başarısız genomdan farklı!)
        mat = (pd.crosstab(hits["genome_id"], hits["feature"]).clip(upper=1)
               .reindex(have, fill_value=0).astype(np.int8))
        mat.index.name = "genome_id"
        mat.reset_index().to_parquet(fdir / "amr_matrix.parquet", index=False)
        for lvl, agg in build_aggregates(hits, have).items():
            agg.index.name = "genome_id"
            agg.reset_index().to_parquet(fdir / f"amr_{lvl}_matrix.parquet", index=False)
            info.setdefault("resistome_levels", {})[lvl] = int(agg.shape[1])
            print(f"      {lvl} düzeyi: {agg.shape[1]} öznitelik", flush=True)
        if len(hits):
            cat = (hits.groupby("feature")
                   .agg(gene=("gene", "first"), kind=("kind", "first"),
                        type=("type", "first"), drug_class=("drug_class", "first"),
                        subclass=("subclass", "first"),
                        n_genomes=("genome_id", "nunique"))
                   .sort_values("n_genomes", ascending=False))
            cat.to_csv(fdir / "amr_features.csv")
        if lineages:
            pd.DataFrame(lineages).to_csv(fdir / "lineage.csv", index=False)
        if tool == "tbprofiler" and have:
            paths = {g: ctx.feat / sub / f"{g}{ext}" for g in have}
            call_mat, call_tab, panel = tbprofiler_call_matrix(paths)
            if not call_mat.empty:
                call_mat.reset_index().to_parquet(
                    fdir / "tbprofiler_calls.parquet", index=False)
                call_tab.to_csv(fdir / "tbprofiler_calls.csv", index=False)
                info["tbprofiler_native"] = {
                    "panel_size": len(panel),
                    "panel": sorted(panel),
                    "R_oranı": {c: round(float(call_mat[c].mean()), 3)
                                for c in call_mat.columns},
                }
                print(f"      TB-Profiler kendi kararı: {len(panel)} ilaçlık panel",
                      flush=True)
        status["resistome"] = status.index.isin(have)
        info["resistome"] = {"tool": tool, "n_features": int(mat.shape[1]),
                             "organism": SPECIES.get(species, {}).get("organism"),
                             "n_hits": int(len(hits)),
                             "type_counts": (hits["type"].value_counts().to_dict()
                                             if "type" in hits.columns else {})}
        print(f"    direnç ({tool}): {len(have)}/{len(gids)} genom, "
              f"{mat.shape[1]} varyant özniteliği", flush=True)

    # --- pangenom ---
    if "pangenome" in args.features:
        run_dir = panaroo_dirs.get(species)
        if run_dir is not None:
            pg = read_pangenome(run_dir, gids)
            n_all = pg.shape[1]
            var = pg.loc[:, (pg.sum() > 0) & (pg.sum() < len(pg))]   # etiketsiz filtre
            # Kaynak dosya adında: bvbrc ve bakta pangenomları yan yana kalır
            # (anotasyon kaynağı karşılaştırması için).
            var.reset_index().to_parquet(fdir / f"pangenome_{ctx.annotation}.parquet",
                                         index=False)
            status[f"pangenome_{ctx.annotation}"] = status.index.isin(var.index)
            info[f"pangenome_{ctx.annotation}"] = {"run_dir": str(run_dir),
                                 "run_id": (run_dir / "DONE").read_text().split()[0],
                                 "clean_mode": args.panaroo_mode,
                                 "n_clusters_total": int(n_all),
                                 "n_clusters_variable": int(var.shape[1]),
                                 "gene_data": str(run_dir / "out" / "gene_data.csv")}
            print(f"    pangenom: {len(var)}/{len(gids)} genom, {var.shape[1]} değişken "
                  f"küme (toplam {n_all})", flush=True)
        else:
            status[f"pangenome_{ctx.annotation}"] = False

    # --- pangenom: BV-BRC protein aileleri (Panaroo'suz) ---
    # 03 her genom için cache/pgfam/<gid>.tsv.gz yazıyor. Burada yalnızca
    # varlık/yokluk matrisine çeviriyoruz: harici araç yok, saniyeler sürüyor,
    # Windows'ta da çalışıyor. Panaroo bloğu ayrı duruyor; ikisi yan yana
    # raporlanabilir (anotasyon/kümeleme kaynağı ablasyonu).
    if "pgfam" in args.features:
        rows, have_pg = [], []
        for g in gids:
            fp = ctx.cache / "pgfam" / f"{g}.tsv.gz"
            if not fp.exists():
                continue
            try:
                t = pd.read_csv(fp, sep="\t", dtype=str, compression="gzip")
            except Exception as e:
                print(f"      {g} pgfam okunamadı: {e}", flush=True)
                continue
            fam = t["pgfam_id"].dropna()
            fam = fam[fam.astype(str).str.strip() != ""]
            if not len(fam):
                have_pg.append(g)       # dosya var ama aile yok: gerçek sıfır satırı
                continue
            vc = fam.value_counts()
            rows.append(pd.DataFrame({"genome_id": g, "pgfam_id": vc.index,
                                      "n": vc.values}))
            have_pg.append(g)
        if have_pg:
            long = pd.concat(rows, ignore_index=True) if rows else \
                pd.DataFrame(columns=["genome_id", "pgfam_id", "n"])
            # KOPYA SAYISI korunuyor (0/1'e kırpmıyoruz): çok kopyalı
            # beta-laktamaz, doygun çiftlerde ayırt edici olabilir.
            pg = (long.pivot_table(index="genome_id", columns="pgfam_id",
                                   values="n", aggfunc="sum", fill_value=0)
                  .reindex(have_pg, fill_value=0).astype(np.int16))
            n_all = pg.shape[1]
            pres = (pg > 0).sum()
            var = pg.loc[:, (pres > 0) & (pres < len(pg))]   # etiketsiz filtre
            var.index.name = "genome_id"
            var.reset_index().to_parquet(fdir / "pgfam_matrix.parquet", index=False)
            status["pgfam"] = status.index.isin(var.index)
            info["pgfam"] = {"kaynak": "BV-BRC genome_feature.pgfam_id",
                             "n_genom": len(have_pg),
                             "n_aile_toplam": int(n_all),
                             "n_aile_degisken": int(var.shape[1])}
            print(f"    pgfam: {len(have_pg)}/{len(gids)} genom, {var.shape[1]} "
                  f"değişken aile (toplam {n_all})", flush=True)
        else:
            status["pgfam"] = False
            print("    pgfam: dosya yok -- 03'ü GFF ile çalıştırın", flush=True)

    # --- k-mer ---
    if "kmer" in args.features:
        kd = ctx.feat / f"kmer{ctx.k}"
        have = [g for g in gids if (kd / f"{g}.npy").exists()]
        if have:
            X = np.stack([np.load(kd / f"{g}.npy") for g in have])
            keep = np.flatnonzero(X.min(0) != X.max(0))      # etiketsiz filtre
            np.savez_compressed(fdir / f"kmer{ctx.k}.npz", X=X[:, keep],
                                genome_id=np.array(have), kmer_index=keep,
                                kmer_code=canonical_codes(ctx.k)[keep], k=ctx.k)
            info["kmer"] = {"k": ctx.k, "n_canonical": int(X.shape[1]),
                            "n_variable": int(len(keep))}
            print(f"    k-mer (k={ctx.k}): {len(have)}/{len(gids)} genom, "
                  f"{len(keep)} değişken / {X.shape[1]}", flush=True)
            del X
        status["kmer"] = status.index.isin(have)

    status.reset_index().to_csv(spath, index=False)
    complete = status.all(axis=1).sum() if status.shape[1] else 0
    info["n_complete"] = int(complete)
    vpath.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"    tüm ailelerde tam: {complete}/{len(gids)} genom -> {fdir}", flush=True)


def check_tool_versions(ctx, versions, allow_mixed):
    """
    Önbellek genom düzeyinde kalıcı, araç sürümü ise oturuma göre değişebilir
    (Kaggle'da yeniden kurulum TB-Profiler'ı 6.7.0'dan 7.0.1'e çıkardı). Aynı
    matriste iki sürümün çıktısını karıştırmak tekrarlanabilirliği bozar, bu
    yüzden ilk koşunun sürümlerini saklayıp sonraki koşularda karşılaştırıyoruz.
    """
    path = ctx.feat / "tool_versions.json"
    ctx.feat.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    # Karşılaştırma İKİ TARAFTA da version_key'den geçer: eski kayıtlar uzun
    # ham dize biçiminde olduğu için aynı sürüm yine aynı sayılır.
    clash = {t: (old[t], v) for t, v in versions.items()
             if v and old.get(t)
             and version_key(t, old[t]) != version_key(t, v)}
    if clash:
        lines = [f"    {t}:  {version_key(t, o)}  ->  {version_key(t, n)}\n"
                 f"      önbellek: {o}\n      şimdi   : {n}"
                 for t, (o, n) in clash.items()]
        msg = ("Araç sürümü önbellekle uyuşmuyor:\n" + "\n".join(lines) +
               "\n  Tek matriste iki sürümün çıktısını karıştırmayın. Ya o aracın\n"
               "  önbelleğini silip baştan üretin (ör. rm -rf "
               f"{ctx.feat}/tbprofiler), ya da sürümü sabitleyip eskisini kurun.\n"
               "  Bilinçli olarak karıştırmak istiyorsanız: --allow-mixed-tool-versions")
        if not allow_mixed:
            raise SystemExit(msg)
        print("UYARI: " + msg, flush=True)
    merged = {**old, **{t: v for t, v in versions.items() if v}}
    if merged != old:
        path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    return merged


def collect_versions(args, need):
    v = {}
    if "amrfinder" in need:
        v["amrfinder"] = tool_version(["amrfinder", "--version"])
        db = ["amrfinder", "--database_version"]
        if args.amrfinder_db:
            db += ["--database", str(args.amrfinder_db)]
        v["amrfinder_db"] = tool_version(db)
    if "tbprofiler" in need:
        v["tbprofiler"] = tool_version(["tb-profiler", "version"])
    if "panaroo" in need:
        v["panaroo"] = tool_version(["panaroo", "--version"])
    if "bakta" in need:
        v["bakta"] = tool_version(["bakta", "--version"])
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", type=Path, default=Path("data/genomes"),
                    help="03'ün ortak önbellek kökü")
    ap.add_argument("--pair", type=Path, nargs="*", default=[],
                    help="çift klasör(ler)i, ör. data/genomes/escherichia_coli__ciprofloxacin")
    ap.add_argument("--all", action="store_true", help="önbellekteki tüm çiftler")
    ap.add_argument("--features", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--annotation", choices=["bvbrc", "bakta"], default="bvbrc",
                    help="Panaroo girdisi: Kaggle'da bvbrc, 4090'da bakta")
    ap.add_argument("--bakta-db", type=Path)
    ap.add_argument("--amrfinder-db", type=Path)
    ap.add_argument("--panaroo-mode", default="moderate",
                    choices=["strict", "moderate", "sensitive"],
                    help="strict nadir plazmid genlerini siler; AMR için moderate")
    ap.add_argument("--keep-panaroo-input", action="store_true")
    ap.add_argument("--panaroo-union", action="store_true",
                    help="önceki koşunun genomlarını da dahil et (pahalı)")
    ap.add_argument("--kmer-k", type=int, default=10)
    ap.add_argument("--max-genomes", type=int, default=0,
                    help="çift başına azami genom (0 = hepsi); boru hattı testi için")
    ap.add_argument("--rebuild-only", action="store_true",
                    help="araçları çalıştırma; önbellekten yalnızca çift düzeyi "
                         "matrisleri yeniden kur (araç kurulumu gerekmez)")
    ap.add_argument("--allow-mixed-tool-versions", action="store_true",
                    help="araç sürümü önbellekle uyuşmasa da devam et")
    ap.add_argument("--subset-seed", type=int, default=0,
                    help="--max-genomes alt kümesinin seed'i")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--jobs", type=int, default=4, help="aynı anda işlenen genom")
    args, _ = ap.parse_known_args(argv)

    pairs = list(args.pair)
    if args.all:
        # __screen klasörleri modelleme çifti değil, tarama havuzu (03 --screen):
        # tek fenotipleri yok ve yüzlerce genom içerirler. --all bunları ATLAR;
        # istenirse --pair ile açıkça verilir (genelde --features resistome ile).
        pairs += sorted(p.parent for p in args.genomes.glob("*__*/labels.csv")
                        if not p.parent.name.endswith("__screen"))
    pairs = list(dict.fromkeys(pairs))
    if not pairs and not args.all:
        raise SystemExit("--pair veya --all verin")
    if not pairs:
        root = args.genomes.resolve()
        msg = [f"--all: '{root}' altında <tür>__<antibiyotik>/labels.csv bulunamadı.",
               f"  çalışma dizini: {Path.cwd()}"]
        if not root.exists():
            msg.append("  bu klasör YOK -> 03'ü bu dizinde çalıştırdınız mı? "
                       "Değilse --genomes ile doğru yolu verin.")
        else:
            sub = sorted(p.name for p in root.iterdir())[:15]
            msg.append(f"  klasörde olanlar: {sub}")
        found = sorted(Path("/").glob("*/*/data/genomes/*__*/labels.csv"))[:5] + \
            sorted(Path.cwd().glob("**/*__*/labels.csv"))[:5]
        if found:
            msg.append("  labels.csv bulunan yerler (ilk birkaçı): "
                       + ", ".join(str(f.parent) for f in found))
        raise SystemExit("\n".join(msg))
    missing = [p for p in pairs if not (p / "labels.csv").exists()]
    if missing:
        raise SystemExit(f"labels.csv yok: {missing}")
    if not 4 <= args.kmer_k <= 13:
        raise SystemExit("--kmer-k 4..13 arası olmalı (bellek: 4^k)")

    ctx = Ctx(args)
    loaded = [(p, *load_pair(p, args.max_genomes, args.subset_seed)) for p in pairs]
    if args.max_genomes:
        print(f"UYARI: --max-genomes {args.max_genomes} -- çift başına tabakalı "
              f"rastgele alt küme (seed={args.subset_seed}). Boru hattı testi; "
              f"sayılar raporlanmaz.", flush=True)
    by_species = {}
    for p, sp, gids in loaded:
        by_species.setdefault(sp, set()).update(gids)
    for sp in by_species:
        if sp not in SPECIES:
            print(f"UYARI: '{sp}' tablo dışında; AMRFinderPlus --organism olmadan "
                  f"(nokta mutasyonu yok) çalışacak.", flush=True)

    # Hangi araçlar gerekiyor? Eksikse işe başlamadan dur.
    need = set()
    if "resistome" in args.features:
        need |= {SPECIES.get(sp, {}).get("resistome", "amrfinder") for sp in by_species}
    if "pangenome" in args.features:
        need.add("panaroo")
        if args.annotation == "bakta":
            need.add("bakta")
            if not args.bakta_db:
                raise SystemExit("--annotation bakta için --bakta-db gerekli")
    if args.rebuild_only:
        need = set()
    hints = {
        "amrfinder": "Kurulum: mamba install -c bioconda ncbi-amrfinderplus && amrfinder -u",
        "tbprofiler": "Kurulum: mamba install -c bioconda tb-profiler",
        "panaroo": "Kurulum: mamba install -c bioconda panaroo",
        "bakta": "Kurulum: mamba install -c bioconda bakta; veritabanı: bakta_db download",
    }
    for t in need:
        require({"tbprofiler": "tb-profiler"}.get(t, t), hints[t])
    if args.rebuild_only:
        vpath = ctx.feat / "tool_versions.json"
        versions = json.loads(vpath.read_text()) if vpath.exists() else {}
        print("--rebuild-only: araçlar çalıştırılmıyor, önbellekten yeniden "
              f"kuruluyor. Kayıtlı sürümler: {json.dumps(versions, ensure_ascii=False)}",
              flush=True)
    else:
        versions = collect_versions(args, need)
        print(f"Araç sürümleri: {json.dumps(versions, ensure_ascii=False)}", flush=True)
        check_tool_versions(ctx, versions, args.allow_mixed_tool_versions)

    all_status = []
    panaroo_dirs = {}
    for sp, gidset in by_species.items():
        gids = sorted(g for g in gidset if ctx.fasta(g).exists())
        miss = len(gidset) - len(gids)
        print(f"\n[{sp}] {len(gids)} genom" + (f" ({miss} FASTA eksik)" if miss else ""),
              flush=True)

        if args.rebuild_only:
            if "pangenome" in args.features:
                rd = ctx.feat / "panaroo" / f"{sp}__{ctx.annotation}"
                panaroo_dirs[sp] = rd if (rd / "DONE").exists() else None
                if panaroo_dirs[sp] is None:
                    print("  pangenom: önceki Panaroo koşusu yok, atlanıyor", flush=True)
            continue
        if "resistome" in args.features:
            tool = SPECIES.get(sp, {}).get("resistome", "amrfinder")
            fn = RESISTOME[tool][0]
            all_status += run_jobs(fn, gids, ctx, SPECIES.get(sp, {}).get("organism"),
                                   args.jobs, tool)
        if "kmer" in args.features:
            all_status += run_jobs(kmer_job, gids, ctx, None, args.jobs,
                                   f"kmer{ctx.k}", processes=True)
        if "pangenome" in args.features:
            if args.annotation == "bakta":
                all_status += run_jobs(bakta_job, gids, ctx, None, args.jobs, "bakta")
            panaroo_dirs[sp] = run_panaroo(sp, gids, ctx, args)

    if all_status:
        st = pd.DataFrame(all_status)
        log = ctx.feat / "job_status.csv"
        st["at"] = now()
        st.to_csv(log, mode="a", header=not log.exists(), index=False)

    print("\nÇift düzeyi matrisler:", flush=True)
    for p, sp, gids in loaded:
        print(f"  {p.name}", flush=True)
        build_pair(p, sp, gids, ctx, args, panaroo_dirs, versions)
    shutil.rmtree(ctx.tmp, ignore_errors=True)
    return 0


def _pasted_into_notebook():
    """Hücreye yapıştırıldı mı? (%run'da sys.argv[0] betiğin kendisi olur.)"""
    import sys
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        # Argümansız main() zorunlu argümanlarda SystemExit verir; çağırmıyoruz.
        print('Fonksiyonlar tanımlandı. Sonraki hücrede çalıştırın, ör.:\n'
              'main(["--all"])\n'
              'veya: %run 04_build_features.py --help')
    else:
        raise SystemExit(main())
