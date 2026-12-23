#!/usr/bin/env python3
"""
Seçilen tür-antibiyotik çifti için genom FASTA'larını, BV-BRC anotasyonunu (GFF)
ve metaveriyi indir.

Prototip (Kaggle):
    %run 03_fetch_genomes.py --species "Klebsiella pneumoniae" -a meropenem -n 500
Tam ölçek (4090, anotasyon Bakta ile 04'te yapılacaksa GFF gerekmez):
    python 03_fetch_genomes.py --species "Klebsiella pneumoniae" -a meropenem -n 0 --no-gff

Disk düzeni (genom düzeyinde PAYLAŞILAN önbellek; bir genom bir kez iner):
    data/genomes/
      fasta/<gid>.fna.gz              tüm çiftler için ortak
      gff/bvbrc_api/<gid>.gff.gz      BV-BRC (PATRIC/RAST) CDS'leri, API'den kurulur
      manifest.csv                    genom düzeyi: durum, contig, uzunluk, md5
      metadata.csv                    genom düzeyi: QC + MLST + köken
      <tür>__<antibiyotik>/           çift düzeyi: sadece etiketler ve alt kümeler
        labels.csv, metadata.csv, manifest.csv

GFF NEDEN API'DEN: FTP'de yakın tarihli genomların klasörü yok ve bu genomlar
belirli çalışmalardan (Kolombiya, S. Arabistan, Nijerya) gelip çoğunlukla R.
GFF'i bir kısım genom için FTP'den, kalanı için başka yerden almak kaynak
farkını fenotiple ilişkilendirir. Bu yüzden TÜM genomlar aynı API sorgusuyla.

Eski düzendeki (<çift>/fasta/*.fna.gz) dosyalar ilk çalıştırmada ortak önbelleğe
taşınır. Yarıda kalırsa aynı komutu tekrar çalıştırın: inmiş dosyalar atlanır,
başarısız olanlar yeniden denenir.
"""

import argparse
import gzip
import hashlib
import io
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from ftplib import FTP, FTP_TLS
from pathlib import Path

import pandas as pd
import requests

API = "https://www.bv-brc.org/api"
FTP_HOST = "ftp.bvbrc.org"

META_FIELDS = [
    "genome_id", "genome_name", "taxon_id", "genome_status", "genome_quality",
    "contigs", "genome_length", "gc_content", "checkm_completeness",
    "checkm_contamination", "mlst", "isolation_country", "collection_year",
    "host_name", "isolation_source", "assembly_accession", "biosample_accession",
    "bioproject_accession", "sequencing_centers", "completion_date",
]

MANIFEST_COLS = [
    "genome_id", "fasta_status", "fasta_source", "n_contigs", "length_bp", "md5",
    "fasta_note", "gff_status", "gff_source", "n_cds", "n_pgfam", "gff_note",
    "updated_at",
]


# --------------------------------------------------------------------------
# Etiket seçimi (değişmedi)
# --------------------------------------------------------------------------

def select_screen_genomes(pheno_path, species, n, seed, min_abx):
    """
    Tarama için TÜR DÜZEYİNDE genom seçimi (tek antibiyotik değil).

    02b bütün çiftleri önbellekteki genomlardan değerlendirdiği için, bir
    genomu bir kez indirip o türün bütün antibiyotikleri için kullanabiliriz.
    Seçim ölçütü sonuçlardan bağımsız ve basit tutuluyor: en az --min-abx
    antibiyotikte R/S etiketi olan genomlar arasından DÜZGÜN RASTGELE örnek.

    "En çok antibiyotikte test edilmiş genomlar" gibi bir sıralama kullanmıyoruz;
    o, referans suşlara ve belirli projelere sistematik olarak kayar ve tarama
    sonucunu açıklaması zor biçimde taraflı hale getirir.
    """
    df = pd.read_parquet(pheno_path)
    sel = df[(df["_species"] == species) & df["pheno"].isin(["R", "S"])].copy()
    if sel.empty:
        raise SystemExit(f"'{species}' için R/S etiketli kayıt yok.")
    sel["genome_id"] = sel["genome_id"].astype(str)
    cnt = sel.groupby("genome_id")["antibiotic"].nunique()
    elig = cnt[cnt >= min_abx]
    print(f"Uygun genom: {len(elig)} (>= {min_abx} antibiyotikte etiketli; "
          f"tür genelinde {cnt.size} genom, {sel['antibiotic'].nunique()} antibiyotik)")
    if elig.empty:
        raise SystemExit("ölçütü karşılayan genom yok; --min-abx düşürün.")
    ids = elig.index.to_series()
    if n and n < len(ids):
        ids = ids.sample(n, random_state=seed)
        print(f"Örneklem: {len(ids)} genom (düzgün rastgele, seed={seed})")
    out = pd.DataFrame({"genome_id": sorted(ids)})
    out["pheno"] = ""                      # tarama modunda tek fenotip yok
    out["n_abx"] = out["genome_id"].map(cnt)
    return out


def profiled_genomes(cache):
    """
    Direnç profili ZATEN çıkarılmış genomlar (AMRFinderPlus TSV ya da
    TB-Profiler JSON önbellekte).

    Neden gerekli: AMRFinderPlus ve TB-Profiler yalnızca Linux'ta koşuyor.
    İş istasyonu Windows olduğu için kohortu bu küme belirliyor; bir çiftin
    genomlarını buna kısıtlamak, aynı çift içinde BAZI genomların profilli
    bazılarının profilsiz olmasını engeller. Karışık bir çift, profilli olmayı
    fenotiple ilişkilendirebilecek sistematik bir fark yaratırdı.
    """
    feat = Path(cache) / "features"
    out = set()
    d = feat / "amrfinder"
    if d.exists():
        out |= {p.name[:-len(".tsv")] for p in d.glob("*.tsv")}
    d = feat / "tbprofiler"
    if d.exists():
        out |= {p.name[:-len(".json")] for p in d.glob("*.json")}
    return out


def select_genomes(pheno_path, species, antibiotic, n, seed, balanced,
                   only_profiled=None):
    """Temiz fenotip tablosundan bir çift seç; n>0 ise tabakalı örnekle."""
    df = pd.read_parquet(pheno_path)
    sel = df[(df["_species"] == species)
             & (df["antibiotic"] == antibiotic.lower())
             & (df["pheno"].isin(["R", "S"]))].copy()
    if sel.empty:
        avail = df.loc[df["_species"] == species, "antibiotic"].value_counts().head(10)
        raise SystemExit(f"'{species}' + '{antibiotic}' bulunamadı.\n{avail}")

    sel = sel.drop_duplicates("genome_id")
    print(f"Uygun genom: {len(sel)} (R={(sel.pheno=='R').sum()}, S={(sel.pheno=='S').sum()})")
    if only_profiled is not None:
        before = len(sel)
        sel = sel[sel["genome_id"].astype(str).isin(only_profiled)]
        print(f"Direnç profili olanlarla sınırlandı: {len(sel)}/{before} "
              f"(R={(sel.pheno=='R').sum()}, S={(sel.pheno=='S').sum()})")
        if sel.empty:
            raise SystemExit(
                "Bu çiftte profilli genom yok. Önbelleği (features/amrfinder, "
                "features/tbprofiler) kopyaladınız mı? Kısıtlamayı kaldırmak "
                "için --no-restrict-profiled kullanın.")

    if n and n < len(sel):
        if balanced:
            per = n // 2
            parts = [g.sample(min(per, len(g)), random_state=seed)
                     for _, g in sel.groupby("pheno")]
        else:
            frac = n / len(sel)
            parts = [g.sample(max(1, round(len(g) * frac)), random_state=seed)
                     for _, g in sel.groupby("pheno")]
        sel = pd.concat(parts)
        print(f"Örneklem: {len(sel)} (R={(sel.pheno=='R').sum()}, "
              f"S={(sel.pheno=='S').sum()}, seed={seed}, "
              f"{'dengeli' if balanced else 'doğal oran'})")

    keep = ["genome_id", "pheno", "antibiotic", "measurement", "measurement_sign",
            "measurement_value", "measurement_unit", "method_std",
            "testing_standard", "testing_standard_year"]
    return sel[[c for c in keep if c in sel.columns]].sort_values("genome_id")


# --------------------------------------------------------------------------
# Metaveri (genom düzeyinde önbellekli)
# --------------------------------------------------------------------------

def fetch_metadata(session, ids):
    """genome çekirdeğinden toplu metaveri (QC + filogeni bölmesi için)."""
    rows = []
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        rql = f"in(genome_id,({','.join(chunk)}))&limit({len(chunk)})"
        r = session.get(f"{API}/genome/?{rql}",
                        headers={"Accept": "application/json"}, timeout=180)
        if r.status_code != 200:
            print(f"  metaveri HTTP {r.status_code}: {r.text[:200]!r}", flush=True)
            continue
        rows.extend(r.json())
        time.sleep(0.3)
    meta = pd.DataFrame(rows)
    for f in META_FIELDS:
        if f not in meta.columns:
            meta[f] = pd.NA
    return meta[META_FIELDS]


def update_metadata(session, ids, shared_path):
    """Ortak metaveriden eksik genomları çek, birleştir, kaydet."""
    if shared_path.exists():
        shared = pd.read_csv(shared_path, dtype={"genome_id": str})
    else:
        shared = pd.DataFrame(columns=META_FIELDS)
    if any(f not in shared.columns for f in META_FIELDS):
        # Yeni alan eklendi (ör. bioproject_accession): hepsini yeniden çek
        print("  metaveri alanları değişmiş; önbellek yenileniyor", flush=True)
        shared = shared.iloc[0:0].reindex(columns=META_FIELDS)
    have = set(shared["genome_id"].astype(str))
    missing = [g for g in ids if g not in have]
    print(f"  önbellekte {len(ids) - len(missing)}, çekilecek {len(missing)}", flush=True)
    if missing:
        new = fetch_metadata(session, missing)
        new["genome_id"] = new["genome_id"].astype(str)
        shared = (pd.concat([shared, new], ignore_index=True)
                  .drop_duplicates("genome_id", keep="last"))
        _atomic_csv(shared.sort_values("genome_id"), shared_path)
    return shared[shared["genome_id"].astype(str).isin(ids)]


# --------------------------------------------------------------------------
# İndirme
# --------------------------------------------------------------------------

class _ReuseSessionFTP(FTP_TLS):
    """vsftpd veri kanalında kontrol kanalının TLS oturumunu yeniden ister."""
    def ntransfercmd(self, cmd, rest=None):
        conn, size = FTP.ntransfercmd(self, cmd, rest)
        if self._prot_p:
            conn = self.context.wrap_socket(conn, server_hostname=self.host,
                                            session=self.sock.session)
        return conn, size


def _ftp_get(path):
    """BV-BRC FTP'den tek dosya; hata durumunda None."""
    for attempt in range(3):
        try:
            ftp = _ReuseSessionFTP(FTP_HOST, timeout=120)
            ftp.login()
            ftp.prot_p()
            buf = io.BytesIO()
            ftp.retrbinary(f"RETR {path}", buf.write)
            ftp.quit()
            return buf.getvalue()
        except Exception as e:
            # 550 = dosya yok; tekrar denemek anlamsız
            if str(e)[:3] in ("550", "450"):
                return None
            time.sleep(2 ** attempt * 3)
    return None


def _fasta_from_api(session, gid):
    url = f"{API}/genome_sequence/?eq(genome_id,{gid})&limit(25000)"
    for attempt in range(4):
        try:
            r = session.get(url, headers={"Accept": "application/dna+fasta"}, timeout=300)
        except requests.RequestException:
            time.sleep(2 ** attempt * 3)
            continue
        if r.status_code == 200:
            return r.content
        if 400 <= r.status_code < 500 and r.status_code != 429:
            return None
        time.sleep(2 ** attempt * 3)
    return None


def _fasta_from_ftp(gid):
    return _ftp_get(f"genomes/{gid}/{gid}.fna")


GFF_SOURCE = "api_patric_v1"   # sorgu/biçim değişirse artır -> önbellek yenilenir
CDS_FIELDS = ["patric_id", "feature_id", "accession", "start", "end", "strand",
              "product", "gene", "annotation", "feature_type",
              # Protein aileleri: BV-BRC'nin KÜRESEL (pgfam) ve yerel (plfam)
              # ortolog atamaları. Pangenom matrisi bunlardan kuruluyor, yani
              # Panaroo'ya -- dolayısıyla Linux'a -- gerek kalmıyor.
              "pgfam_id", "plfam_id"]
PGFAM_COLS = ["patric_id", "accession", "pgfam_id", "plfam_id", "gene", "product"]


def _write_pgfam(path, fams):
    """
    Genom başına protein ailesi tablosu (gzip TSV).

    Panaroo yerine BU kullanılıyor: BV-BRC her CDS'e küresel bir protein
    ailesi (PGF_...) atıyor, yani ortolog kümeleme bütün veritabanı üzerinde
    ZATEN yapılmış durumda. Pangenom matrisi bu atamalardan kuruluyor.

    Panaroo'ya göre kazanç: harici araç yok (Windows'ta da çalışır), saatler
    yerine saniyeler, ve kümeleme kohorta göre DEĞİŞMİYOR -- yeni genom
    eklemek eski sütunları kaydırmıyor.
    Kayıp: kümeleme kohort içinde de novo değil; aileye atanamamış CDS'ler
    (pgfam_id boş) matrise girmiyor. İkisi de Yöntemler'de yazılacak.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not fams:
        _write_gz(path, ("\t".join(PGFAM_COLS) + "\n").encode())
        return
    lines = ["\t".join(PGFAM_COLS)]
    for f in fams:
        lines.append("\t".join(str(f.get(c) or "").replace("\t", " ")
                               for c in PGFAM_COLS))
    _write_gz(path, ("\n".join(lines) + "\n").encode())


def _gff_escape(v):
    """GFF3 özellik değerlerinde ; = , & % ve tab kaçırılmalı."""
    v = str(v)
    for ch, code in (("%", "%25"), (";", "%3B"), ("=", "%3D"), (",", "%2C"),
                     ("&", "%26"), ("\t", "%09"), ("\n", " ")):
        v = v.replace(ch, code)
    return v


def _gff_from_api(session, gid):
    """
    genome_feature'dan PATRIC CDS'lerini JSON olarak çekip GFF3 kur.
    annotation=PATRIC filtresi şart: aynı genomda RefSeq CDS'leri de dönüyor.
    Döndürür: (gff_bytes | None, n_cds, not, protein_ailesi_satırları)
    """
    rql = (f"and(eq(genome_id,{gid}),eq(annotation,PATRIC),eq(feature_type,CDS))"
           f"&select({','.join(CDS_FIELDS)})&limit(25000)")
    url = f"{API}/genome_feature/?{rql}"
    rows = None
    for attempt in range(4):
        try:
            r = session.get(url, headers={"Accept": "application/json"}, timeout=300)
        except requests.RequestException:
            time.sleep(2 ** attempt * 3)
            continue
        if r.status_code == 200:
            rows = r.json()
            break
        if 400 <= r.status_code < 500 and r.status_code != 429:
            return None, 0, f"HTTP {r.status_code}", []
        time.sleep(2 ** attempt * 3)
    if rows is None:
        return None, 0, "API yanıt vermedi", []

    feats, fams = [], []
    for f in rows:
        fid = f.get("patric_id") or f.get("feature_id")
        if fid and (f.get("pgfam_id") or f.get("plfam_id")):
            fams.append({"patric_id": fid, "accession": f.get("accession"),
                         "pgfam_id": f.get("pgfam_id"),
                         "plfam_id": f.get("plfam_id"),
                         "gene": f.get("gene"), "product": f.get("product")})
        try:
            a, b = int(f["start"]), int(f["end"])
        except (KeyError, TypeError, ValueError):
            continue
        acc = f.get("accession")
        if not acc or f.get("strand") not in ("+", "-"):
            continue
        if not fid:
            continue
        feats.append((acc, min(a, b), max(a, b), f["strand"], fid,
                      f.get("product"), f.get("gene")))
    feats.sort(key=lambda t: (t[0], t[1], t[2]))
    lines = ["##gff-version 3"]
    for acc, a, b, strand, fid, product, gene in feats:
        attrs = [f"ID={_gff_escape(fid)}"]
        if gene:
            attrs.append(f"gene={_gff_escape(gene)}")
        if product:
            attrs.append(f"product={_gff_escape(product)}")
        lines.append(f"{acc}\tPATRIC\tCDS\t{a}\t{b}\t.\t{strand}\t0\t{';'.join(attrs)}")
    return ("\n".join(lines) + "\n").encode(), len(feats), "", fams


def fasta_stats(data):
    """(contig sayısı, toplam baz) -- hem doğrulama hem manifest için."""
    n = data.count(b"\n>") + (1 if data.lstrip().startswith(b">") else 0)
    bp = sum(len(x.strip()) for x in data.splitlines() if x and not x.startswith(b">"))
    return n, bp


def validate_fasta(data):
    """FASTA mı, kaç contig, kaç baz? Yarım inen dosyayı burada yakalıyoruz."""
    if not data or not data.lstrip().startswith(b">"):
        return False, 0, 0, "fasta değil / boş"
    n, bp = fasta_stats(data)
    if bp < 500_000:
        return False, n, bp, f"çok kısa ({bp} bp)"
    return True, n, bp, ""


def validate_gff(data, n_cds, length_bp=None):
    if not data or n_cds == 0:
        return False, "PATRIC CDS yok"
    if n_cds < 100:
        return False, f"çok az CDS ({n_cds})"
    # Bakteri genomlarında ~1 CDS / kb; çok sapma = yarım yanıt veya hatalı genom
    if length_bp and not 0.5 < n_cds / (length_bp / 1000) < 1.5:
        return False, f"CDS yoğunluğu şüpheli ({n_cds} CDS / {length_bp} bp)"
    return True, ""


def _write_gz(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(data)
    tmp.replace(path)  # atomik: yarım dosya kalmasın


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def process_genome(gid, cache, prev, want_gff):
    """
    Tek genom: FASTA (+GFF) önbellekte yoksa indir. Önbellekte varsa ve
    manifest satırı eksikse istatistikleri dosyadan yeniden hesapla -- böylece
    manifest her zaman tam olur (eski sürümde 'cached' satırları boş kalıyordu).
    """
    fpath = cache / "fasta" / f"{gid}.fna.gz"
    gpath = cache / "gff" / "bvbrc_api" / f"{gid}.gff.gz"
    ppath = cache / "pgfam" / f"{gid}.tsv.gz"
    row = dict(prev) if prev else {"genome_id": gid}
    row["genome_id"] = gid
    changed = False

    # --- FASTA ---
    have_fasta = fpath.exists() and fpath.stat().st_size > 0
    if have_fasta and row.get("fasta_status") == "ok" and row.get("md5"):
        pass  # tam kayıt var, dokunma
    elif have_fasta:
        data = gzip.decompress(fpath.read_bytes())
        ok, n, bp, why = validate_fasta(data)
        row.update(fasta_status="ok" if ok else "failed", fasta_source="cache",
                   n_contigs=n, length_bp=bp, md5=hashlib.md5(data).hexdigest(),
                   fasta_note=why)
        if not ok:
            fpath.unlink()  # bozuk önbellek; bir sonraki çalıştırmada yeniden iner
        changed = True
    else:
        session = requests.Session()
        data, source = _fasta_from_api(session, gid), "api"
        ok, n, bp, why = validate_fasta(data)
        if not ok:
            data, source = _fasta_from_ftp(gid), "ftp"
            ok, n, bp, why = validate_fasta(data)
        if ok:
            _write_gz(fpath, data)
            row.update(fasta_status="ok", fasta_source=source, n_contigs=n,
                       length_bp=bp, md5=hashlib.md5(data).hexdigest(), fasta_note="")
        else:
            row.update(fasta_status="failed", fasta_source=None, n_contigs=None,
                       length_bp=None, md5=None, fasta_note=why)
        changed = True

    # --- GFF (BV-BRC/RAST anotasyonu; Kaggle prototipinde Panaroo girdisi) ---
    if row.get("fasta_status") != "ok":
        if row.get("gff_status") != "skipped":
            row.update(gff_status="skipped", gff_note="fasta yok")
            changed = True
    elif (gpath.exists() and row.get("gff_status") == "ok"
          and row.get("gff_source") == GFF_SOURCE and ppath.exists()):
        pass  # güncel kaynaktan kurulmuş, dokunma
    elif (gpath.exists() and row.get("gff_status") == "ok"
          and row.get("gff_source") == GFF_SOURCE and want_gff):
        # GFF güncel ama protein aileleri yok (eski koşu): yalnızca onları çek.
        _, _, _, fams = _gff_from_api(requests.Session(), gid)
        _write_pgfam(ppath, fams)
        row["n_pgfam"] = len(fams)
        changed = True
    elif want_gff:
        # Eski (FTP) GFF'ler de burada yeniden kurulur: tek tip kaynak
        data, n_cds, why, fams = _gff_from_api(requests.Session(), gid)
        ok, why2 = validate_gff(data, n_cds, row.get("length_bp"))
        if ok:
            _write_gz(gpath, data)
        _write_pgfam(ppath, fams)
        row.update(gff_status="ok" if ok else "failed", gff_source=GFF_SOURCE,
                   n_cds=n_cds, gff_note=why or why2, n_pgfam=len(fams))
        changed = True
    elif not row.get("gff_status"):
        row.update(gff_status="skipped", gff_note="--no-gff")
        changed = True

    if changed:
        row["updated_at"] = _now()
    return row, changed


# --------------------------------------------------------------------------
# Önbellek yönetimi
# --------------------------------------------------------------------------

def migrate_old_layout(cache):
    """<çift>/fasta/*.fna.gz -> fasta/*.fna.gz (eski düzenden geçiş)."""
    moved = dup = 0
    for p in cache.glob("*__*/fasta/*.fna.gz"):
        dest = cache / "fasta" / p.name
        if dest.exists():
            p.unlink()
            dup += 1
        else:
            p.replace(dest)
            moved += 1
    for d in cache.glob("*__*/fasta"):
        try:
            d.rmdir()
        except OSError:
            pass
    if moved or dup:
        print(f"Eski düzen taşındı: {moved} dosya ortak önbelleğe, "
              f"{dup} kopya silindi", flush=True)


def load_manifest(path):
    if not path.exists():
        return {}
    m = pd.read_csv(path, dtype={"genome_id": str})
    m = m.astype(object).where(m.notna(), None)  # pd.NA bool() hatası verir
    return {r["genome_id"]: r for r in m.to_dict("records")}


def save_manifest(rows, path):
    df = pd.DataFrame(list(rows.values()))
    for c in MANIFEST_COLS:
        if c not in df.columns:
            df[c] = None
    _atomic_csv(df[MANIFEST_COLS].sort_values("genome_id"), path)


def _atomic_csv(df, path):
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# --------------------------------------------------------------------------
# Genom kalite kontrolü (06 bölmeyi dondurmadan ÖNCE uygulanmalı)
# --------------------------------------------------------------------------

# Makul genom uzunluğu aralıkları (Mb). Plazmid yükü için üst sınır geniş tutuldu.
# Örnek: TB × rifampin'de 7,98 Mb'lık (beklenenin ~2 katı) karışık assembly.
GENOME_SIZE_MB = {
    "Escherichia coli": (4.2, 6.5),
    "Klebsiella pneumoniae": (4.8, 6.8),
    "Mycobacterium tuberculosis": (4.0, 4.8),
}
MAX_CONTIGS = 1000          # aşırı parçalı assembly
MIN_COMPLETENESS = 90.0     # CheckM, BV-BRC metaverisi (varsa)
MAX_CONTAMINATION = 5.0


def genome_qc(species, labels, pair_man, meta):
    """
    Her genom için (geçti mi, neden). Kurallar sabit ve raporlanır; eşikler
    sonuçlara bakılarak DEĞİŞTİRİLMEZ. Tabloda olmayan türde uzunluk için
    çift içi sağlam aykırı değer kuralı (medyan ± 5·MAD) kullanılır.
    """
    df = (labels[["genome_id", "pheno"]]
          .merge(pair_man[["genome_id", "length_bp", "n_contigs"]], on="genome_id", how="left")
          .merge(meta[["genome_id", "genome_quality", "checkm_completeness",
                       "checkm_contamination"]], on="genome_id", how="left"))
    L = pd.to_numeric(df["length_bp"], errors="coerce")
    if species in GENOME_SIZE_MB:
        lo, hi = (x * 1e6 for x in GENOME_SIZE_MB[species])
    else:
        med = L.median()
        mad = (L - med).abs().median() * 1.4826
        lo, hi = med - 5 * mad, med + 5 * mad
    comp = pd.to_numeric(df["checkm_completeness"], errors="coerce")
    cont = pd.to_numeric(df["checkm_contamination"], errors="coerce")
    rules = [
        # Eksik uzunluk sessizce GEÇMEMELİ: aşağıdaki kurallar NaN'da False
        # döndüğü için ölçülemeyen genom "QC geçti" sayılırdı.
        ("uzunluk bilinmiyor", L.isna()),
        ("uzunluk aralık dışı", (L < lo) | (L > hi)),
        ("aşırı parçalı", pd.to_numeric(df["n_contigs"], errors="coerce") > MAX_CONTIGS),
        ("BV-BRC kalite: Poor", df["genome_quality"].astype(str).str.lower().eq("poor")),
        ("CheckM tamlık düşük", comp < MIN_COMPLETENESS),
        ("CheckM kontaminasyon yüksek", cont > MAX_CONTAMINATION),
    ]
    reason = pd.Series("", index=df.index)
    for name, hit in rules:
        hit = hit.fillna(False)
        reason[hit] = reason[hit].where(reason[hit] == "", reason[hit] + "; ") + name
    df["qc_pass"] = reason == ""
    df["qc_reason"] = reason
    df["qc_length_range_mb"] = f"{lo / 1e6:.2f}-{hi / 1e6:.2f}"
    return df


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pheno", type=Path,
                    default=Path("data/interim/phenotypes_clean.parquet"))
    ap.add_argument("--species", required=True)
    ap.add_argument("-a", "--antibiotic", default=None,
                    help="tek çift indirmek için; --screen ile gerekmez")
    ap.add_argument("--screen", action="store_true",
                    help="tür düzeyinde indirme: 02b taraması için, tek "
                         "antibiyotiğe bağlı olmadan")
    ap.add_argument("--restrict-profiled", action="store_true",
                    help="yalnızca direnç profili önbellekte olan genomları "
                         "seç (Windows iş istasyonu akışı)")
    ap.add_argument("--no-restrict-profiled", dest="restrict_profiled",
                    action="store_false")
    ap.set_defaults(restrict_profiled=False)
    ap.add_argument("--min-abx", type=int, default=3,
                    help="--screen: genom en az kaç antibiyotikte etiketli olmalı")
    ap.add_argument("-n", "--n", type=int, default=500, help="0 = hepsi")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--balanced", action="store_true", help="50/50 R/S örnekle")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-gff", action="store_true",
                    help="BV-BRC GFF indirme (anotasyon Bakta ile yapılacaksa)")
    ap.add_argument("--out", type=Path, default=Path("data/genomes"),
                    help="ortak genom önbelleği kökü")
    args, _ = ap.parse_known_args(argv)

    if not args.screen and not args.antibiotic:
        raise SystemExit("-a/--antibiotic verin, ya da tür düzeyinde indirme "
                         "için --screen kullanın.")

    cache = args.out
    (cache / "fasta").mkdir(parents=True, exist_ok=True)
    (cache / "gff" / "bvbrc_api").mkdir(parents=True, exist_ok=True)
    tag = "screen" if args.screen else slug(args.antibiotic)
    pair_dir = cache / f"{slug(args.species)}__{tag}"
    pair_dir.mkdir(parents=True, exist_ok=True)
    migrate_old_layout(cache)

    if args.screen:
        labels = select_screen_genomes(args.pheno, args.species, args.n,
                                       args.seed, args.min_abx)
    else:
        prof = None
        if args.restrict_profiled:
            prof = profiled_genomes(cache)
            print(f"Önbellekte direnç profili olan genom: {len(prof)}")
        labels = select_genomes(args.pheno, args.species, args.antibiotic,
                                args.n, args.seed, args.balanced, prof)
    labels["genome_id"] = labels["genome_id"].astype(str)
    ids = labels["genome_id"].tolist()

    session = requests.Session()
    print("\nMetaveri...", flush=True)
    meta = update_metadata(session, ids, cache / "metadata.csv")
    meta.to_csv(pair_dir / "metadata.csv", index=False)
    print(f"  {meta['genome_id'].notna().sum()}/{len(ids)} genom için metaveri var")

    man_path = cache / "manifest.csv"
    manifest = load_manifest(man_path)
    want_gff = not args.no_gff
    print(f"\nGenomlar ({args.workers} paralel, GFF={'evet' if want_gff else 'hayır'})...",
          flush=True)
    done = n_changed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_genome, g, cache, manifest.get(g), want_gff): g
                for g in ids}
        for fut in as_completed(futs):
            row, changed = fut.result()
            manifest[row["genome_id"]] = row
            done += 1
            n_changed += changed
            if done % 25 == 0 or done == len(ids):
                n_ok = sum(manifest[g].get("fasta_status") == "ok"
                           for g in ids if g in manifest)
                print(f"  {done}/{len(ids)} (FASTA hazır {n_ok})", flush=True)
            if n_changed and n_changed % 200 == 0:
                save_manifest(manifest, man_path)  # ara kayıt: kopma halinde kayıp az
    save_manifest(manifest, man_path)

    # reindex (seçim değil): --no-gff ile gff_source/n_cds anahtarları hiç
    # oluşmaz; sütun seçimi KeyError verirdi.
    pair_man = pd.DataFrame([manifest[g] for g in ids]).reindex(
        columns=MANIFEST_COLS)
    pair_man.sort_values("genome_id").to_csv(pair_dir / "manifest.csv", index=False)

    print(f"\nFASTA durumu:\n{pair_man['fasta_status'].value_counts().to_string()}")
    if want_gff:
        print(f"GFF durumu:\n{pair_man['gff_status'].value_counts().to_string()}")
    else:
        print("GFF: istenmedi (--no-gff)")
    failed = pair_man[pair_man["fasta_status"] != "ok"]
    if len(failed):
        print(f"\nBaşarısız {len(failed)} genom (aynı komutla tekrar deneyin):")
        print(failed[["genome_id", "fasta_note"]].head(10).to_string(index=False))
    gff_bad = pair_man[(pair_man["fasta_status"] == "ok") & (pair_man["gff_status"] == "failed")]
    if want_gff and len(gff_bad):
        print(f"\nUYARI: {len(gff_bad)} genomda GFF yok; bunlar Panaroo özniteliklerinde "
              f"eksik kalır (04 raporlar).")
        print(gff_bad["gff_note"].value_counts().head().to_string())
    # Eksiklik fenotiple ilişkili mi? (sızıntı kontrolü)
    if want_gff and not args.screen:
        chk = pair_man.merge(labels[["genome_id", "pheno"]], on="genome_id")
        chk = chk[chk["fasta_status"] == "ok"]
        if (chk["gff_status"] != "ok").any():
            print("\nGFF durumuna göre R oranı (yakın olmalı):")
            print(chk.groupby("gff_status")["pheno"].apply(lambda s: round((s == "R").mean(), 2))
                  .to_string())

    ok_ids = set(pair_man.loc[pair_man["fasta_status"] == "ok", "genome_id"])
    avail = labels[labels["genome_id"].isin(ok_ids)]

    qc = genome_qc(args.species, avail, pair_man, meta)
    qc.to_csv(pair_dir / "qc.csv", index=False)
    bad = qc[~qc["qc_pass"]]
    print(f"\nGenom QC: {len(qc) - len(bad)}/{len(qc)} geçti "
          f"(uzunluk aralığı {qc['qc_length_range_mb'].iloc[0]} Mb)")
    if len(bad):
        print(bad["qc_reason"].str.split("; ").explode().value_counts().to_string())
        if not args.screen:
            print("QC durumuna göre R oranı (yakın olmalı):")
            print(qc.groupby("qc_pass")["pheno"].apply(lambda s: round((s == "R").mean(), 2))
                  .rename(index={True: "geçti", False: "elendi"}).to_string())
    final = avail[avail["genome_id"].isin(set(qc.loc[qc["qc_pass"], "genome_id"]))]
    final.to_csv(pair_dir / "labels.csv", index=False)
    if args.screen:
        print(f"\nKullanılabilir: {len(final)} genom (tarama modu; fenotipler "
              f"02b'de çift çift okunur)")
        print("Sıradaki adım:\n"
              f'  main04(["--pair", "{pair_dir}", "--features", "resistome"])')
    else:
        print(f"\nKullanılabilir: {len(final)} genom "
              f"(R={(final.pheno=='R').sum()}, S={(final.pheno=='S').sum()})")
    print(f"Çift klasörü: {pair_dir}   Ortak önbellek: {cache}")
    return 0


def _pasted_into_notebook():
    """Hücreye yapıştırıldı mı? (%run'da sys.argv[0] betiğin kendisi olur.)"""
    import sys
    return Path(sys.argv[0]).name.startswith(("ipykernel", "colab_kernel"))


if __name__ == "__main__":
    if _pasted_into_notebook():
        # Argümansız main() zorunlu argümanlarda SystemExit verir; çağırmıyoruz.
        print('Fonksiyonlar tanımlandı. Sonraki hücrede çalıştırın, ör.:\n'
              'main(["--species", "Klebsiella pneumoniae", "-a", "meropenem", "-n", "500"])\n'
              'tarama için (tür düzeyi, tek antibiyotiğe bağlı değil):\n'
              'main(["--species", "Escherichia coli", "--screen", "-n", "1000"])\n'
              'veya: %run 03_fetch_genomes.py --help')
    else:
        raise SystemExit(main())
