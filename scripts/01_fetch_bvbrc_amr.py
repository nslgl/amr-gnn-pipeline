#!/usr/bin/env python3
"""
BV-BRC AMR fenotip tablosunu çek ve laboratuvar kanıtına göre filtrele.

Kaggle'da (internet açık) veya iş istasyonunda çalışır. Genom FASTA indirmez --
bu adım sadece "hangi tür-antibiyotik çiftinde kaç temiz izolat var" sorusunu
cevaplar. Odaklanacağımız patojenleri bu çıktıya bakarak seçeceğiz.

Kullanım (notebook):
    main(["--out", "data/raw"])
    main(["--out", "data/raw", "--taxa", "1352", "287"])   # küçük türlerle test

Yarıda kalırsa aynı komutu tekrar çalıştırın: .done işaretli türler atlanır.
"""

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

API = "https://www.bv-brc.org/api"
CORE = "genome_amr"

# İlgilendiğimiz taksonlar (NCBI taxid). ESKAPE + E. coli + M. tuberculosis.
DEFAULT_TAXA = {
    562: "Escherichia coli",
    573: "Klebsiella pneumoniae",
    1280: "Staphylococcus aureus",
    287: "Pseudomonas aeruginosa",
    470: "Acinetobacter baumannii",
    1773: "Mycobacterium tuberculosis",
    1352: "Enterococcus faecium",
    1313: "Streptococcus pneumoniae",
    28901: "Salmonella enterica",
    197: "Campylobacter jejuni",
}

# genome_amr çekirdeğinden istediğimiz alanlar.
FIELDS = [
    "genome_id",
    "genome_name",
    "taxon_id",
    "antibiotic",
    "resistant_phenotype",
    "measurement",
    "measurement_sign",
    "measurement_value",
    "measurement_unit",
    "laboratory_typing_method",
    "laboratory_typing_platform",
    "testing_standard",
    "testing_standard_year",
    "evidence",
    "pmid",
]

PAGE = 10000  # sayfa boyutu; sorun çıkarsa --page ile düşürün.


class ClientError(Exception):
    """4xx: sorgu hatalı. Tekrar denemek anlamsız."""


def rql_get(session: requests.Session, core: str, rql: str,
            extra_headers: dict | None = None, return_response: bool = False):
    """
    RQL sorgusunu GET ile gönder. 4xx'te tekrar denemez, sunucunun
    hata mesajını gösterir (önceki sürüm 400'ü boşuna 5 kez deniyordu).
    """
    url = f"{API}/{core}/?{rql}"
    headers = {"Accept": "application/json", **(extra_headers or {})}
    for attempt in range(5):
        try:
            r = session.get(url, headers=headers, timeout=300)
        except requests.RequestException as e:
            wait = 2 ** attempt * 5
            print(f"  ağ hatası: {e} -- {wait}s sonra tekrar", flush=True)
            time.sleep(wait)
            continue
        if r.status_code == 200:
            return (r.json(), r) if return_response else r.json()
        if 400 <= r.status_code < 500 and r.status_code != 429:
            raise ClientError(f"HTTP {r.status_code}: {r.text[:300]!r}\n  URL: {url[:300]}")
        wait = 2 ** attempt * 5
        print(f"  HTTP {r.status_code}, {wait}s bekleniyor...", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"5 denemede alınamadı: {url[:200]}")


def probe(session: requests.Session) -> None:
    """genome_amr'dan tek kayıt çekip gerçek alan adlarını göster."""
    rec = rql_get(session, "genome_amr", "limit(1)")
    print("genome_amr örnek kaydı:")
    print(json.dumps(rec[0] if rec else {}, indent=2, ensure_ascii=False))
    for f in ("taxon_lineage_ids", "taxon_id", "genome_name", "evidence"):
        print(f"  {f:20s} {'VAR' if rec and f in rec[0] else 'YOK'}")


# Taksona göre filtreleme. genome_amr çekirdeğinde taxon_lineage_ids alanı
# YOK (sunucu "undefined field" diyor), bu yüzden taxon_id kullanıyoruz.
#
# DİKKAT -- bunu makalede raporlamamız gerekebilir: eq(taxon_id,X) sadece tam
# olarak X'e atanmış genomları getirir. Alt tür/serovar düzeyinde taxid almış
# izolatlar (özellikle Salmonella enterica) dışarıda kalır. Kapsama kaybını
# ölçmek için genome çekirdeğinden lineage sorgusu yapan bir mod ekleyeceğiz;
# şimdilik envanter sayıları bu nedenle ALT SINIR kabul edilmeli.
#
# Laboratuvar filtresi SUNUCU tarafında uygulanıyor (değer probe ile doğrulandı:
# evidence == "Laboratory Method"). Bu, indirilecek veriyi ~15M'den ~1M'ye düşürür.
LAB_FILTER = "eq(evidence,Laboratory%20Method)"
OFFSET_CAP = 100_000  # BV-BRC bu derinliğin ötesinde offset sayfalamayı reddediyor


def base_filter(taxid: int) -> str:
    return f"eq(taxon_id,{taxid})&{LAB_FILTER}"


def count(session: requests.Session, rql: str) -> int:
    """Content-Range başlığından toplam kayıt sayısını oku (tek kayıt çeker)."""
    _, resp = rql_get(session, CORE, f"{rql}&limit(1)", return_response=True)
    m = re.search(r"/(\d+)", resp.headers.get("Content-Range", ""))
    if not m:
        raise RuntimeError(f"Content-Range okunamadı: {resp.headers.get('Content-Range')!r}")
    return int(m.group(1))


def partitions(session: requests.Session, taxid: int, total: int) -> list[tuple[str, int]]:
    """
    100k'yı aşan türleri, her parçası sınırın altında kalacak şekilde böl.
    genome_id son hanesine göre 10 parça (ör. 562.1234 -> '4').
    Parçaların toplamı türün toplamına EŞİT değilse durur: sessiz veri
    kaybındansa hata tercih ederiz.
    """
    base = base_filter(taxid)
    if total <= OFFSET_CAP:
        return [(base, total)]

    parts = []
    for d in "0123456789":
        rql = f"{base}&eq(genome_id,*{d})"
        n = count(session, rql)
        if n > OFFSET_CAP:
            # Hâlâ büyükse son iki haneye göre böl
            for d2 in "0123456789":
                rql2 = f"{base}&eq(genome_id,*{d2}{d})"
                n2 = count(session, rql2)
                if n2 > OFFSET_CAP:
                    raise RuntimeError(f"parça hâlâ çok büyük: {rql2} ({n2})")
                parts.append((rql2, n2))
        else:
            parts.append((rql, n))

    s = sum(n for _, n in parts)
    if s != total:
        raise RuntimeError(f"parça toplamı ({s}) != tür toplamı ({total}); "
                           f"genome_id wildcard bölmesi kayıt kaçırıyor")
    print(f"  {len(parts)} parçaya bölündü (en büyük: {max(n for _, n in parts)})",
          flush=True)
    return parts


def fetch_partition(session: requests.Session, rql: str, expected: int,
                    page: int, fh) -> int:
    """Bir parçayı offset sayfalamayla indirip dosyaya akıt."""
    got = 0
    for start in range(0, expected, page):
        batch = rql_get(session, CORE, f"{rql}&sort(+id)&limit({page},{start})")
        for r in batch:
            fh.write(json.dumps(r) + "\n")
        got += len(batch)
        time.sleep(0.3)
    return got


def fetch_taxon(taxid: int, session: requests.Session, out_dir: Path,
                page: int = PAGE) -> Path:
    """
    Bir türün laboratuvar kanıtlı kayıtlarını data/raw/amr_<taxid>.jsonl'e yaz.
    Tamamlanmış türler .done işaretiyle atlanır (Kaggle oturumu koparsa
    kaldığı yerden devam).
    """
    path = out_dir / f"amr_{taxid}.jsonl"
    done = out_dir / f"amr_{taxid}.done"
    if done.exists():
        print(f"  zaten indirilmiş, atlanıyor ({path.name})", flush=True)
        return path

    total = count(session, base_filter(taxid))
    print(f"  laboratuvar kanıtlı kayıt: {total}", flush=True)
    got = 0
    with path.open("w") as fh:
        for rql, n in partitions(session, taxid, total):
            got += fetch_partition(session, rql, n, page, fh)
            print(f"  {got}/{total}", flush=True)

    if got != total:
        raise RuntimeError(f"beklenen {total}, gelen {got} -- dosya tamamlanmadı")
    done.write_text(str(total))
    return path


def is_lab_evidence(row: dict) -> bool:
    """
    HAKEM BURAYA BAKAR. BV-BRC kayıtlarının önemli bir kısmı laboratuvarda
    ölçülmemiş, genomdan kural tabanlı tahmin edilmiştir. Tahmin edilmiş
    etiketlerle model eğitirsek, kendi tahminimizi başka bir tahmine karşı
    doğrulamış oluruz -- makale bu yüzden reddedilir.
    """
    ev = (row.get("evidence") or "").strip().lower()
    if ev:
        return "laborator" in ev  # "Laboratory Method"
    # evidence boşsa, ölçüm yöntemi veya MIC değeri varsa kabul et
    method = (row.get("laboratory_typing_method") or "").strip()
    return bool(method) and "computational" not in method.lower()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--taxa", type=int, nargs="*", default=sorted(DEFAULT_TAXA))
    ap.add_argument("--page", type=int, default=PAGE)
    ap.add_argument("--probe", action="store_true",
                    help="sadece 1 kayıt çekip alan adlarını göster")
    # parse_known_args: notebook çekirdeğinin eklediği "-f kernel.json"
    # argümanını yok sayar, böylece hücreye yapıştırıldığında da çalışır.
    args, _ = ap.parse_known_args(argv)

    session = requests.Session()
    if args.probe:
        probe(session)
        return 0
    args.out.mkdir(parents=True, exist_ok=True)

    failed = []
    for taxid in args.taxa:
        name = DEFAULT_TAXA.get(taxid, str(taxid))
        print(f"[{taxid}] {name}", flush=True)
        try:
            fetch_taxon(taxid, session, args.out, page=args.page)
        except Exception as e:
            print(f"  ATLANDI: {e}", file=sys.stderr, flush=True)
            failed.append(taxid)

    # Tamamlanan türleri tek TSV'de birleştir (satır satır, belleğe yığmadan)
    tsv_path = args.out / "bvbrc_amr_lab.tsv"
    cols = ["_species"] + FIELDS
    method_counts: Counter = Counter()
    n_rows = 0
    with tsv_path.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for taxid in args.taxa:
            if not (args.out / f"amr_{taxid}.done").exists():
                continue
            name = DEFAULT_TAXA.get(taxid, str(taxid))
            with (args.out / f"amr_{taxid}.jsonl").open() as fh:
                for line in fh:
                    r = json.loads(line)
                    if not is_lab_evidence(r):  # sunucu filtresine ek güvence
                        continue
                    r["_species"] = name
                    w.writerow(r)
                    method_counts[r.get("laboratory_typing_method") or "<boş>"] += 1
                    n_rows += 1

    print(f"\nBirleşik tablo: {tsv_path} ({n_rows} satır)")
    print("\nlaboratory_typing_method dağılımı:")
    for v, n in method_counts.most_common(10):
        print(f"  {n:>8}  {v}")
    if failed:
        print(f"\nTamamlanamayan türler: {failed} -- aynı komutu tekrar çalıştırın")
    return 0


if __name__ == "__main__":
    try:
        get_ipython  # type: ignore[name-defined]  # notebook içindeyiz
        main()
    except NameError:
        raise SystemExit(main())
