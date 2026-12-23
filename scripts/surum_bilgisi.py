"""Makale icin donanim/yazilim surumlerini toplar.
Calistir (amr-gnn klasorunde, e_env acikken):  python surum_bilgisi.py
Cikti: ekrana yazar ve surumler.txt dosyasina kaydeder."""
import sys, platform, subprocess, shutil, os, glob, importlib, json
out = []
def say(s=""):
    print(s); out.append(str(s))
def run(cmd, shell=False, timeout=60):
    try:
        r = subprocess.run(cmd, shell=shell, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"(calistirilamadi: {e})"

say("== SISTEM ==")
say(f"OS: {platform.platform()}")
say(f"Python: {sys.version.split()[0]}  ({sys.executable})")
if platform.system() == "Windows":
    ps = lambda q: run(["powershell", "-NoProfile", "-Command", q])
    say("CPU: " + ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"))
    say("Cekirdek/mantiksal: " + ps("$p=Get-CimInstance Win32_Processor; '{0} / {1}' -f ($p|Measure-Object NumberOfCores -Sum).Sum, ($p|Measure-Object NumberOfLogicalProcessors -Sum).Sum"))
    say("RAM (GB): " + ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"))
    say("GPU: " + ps("(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '; '"))
else:
    say("CPU: " + run("lscpu | grep 'Model name'", shell=True))
    say("RAM: " + run("free -g | head -2", shell=True))

say("\n== PYTHON PAKETLERI ==")
for m in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "joblib", "torch", "torch_geometric", "pyarrow", "statsmodels"]:
    try:
        mod = importlib.import_module(m)
        say(f"{m}: {getattr(mod, '__version__', '?')}")
    except Exception:
        say(f"{m}: yuklu degil")

say("\n== ARACLAR (bu makinede) ==")
for tool, flag in [("amrfinder", "--version"), ("tb-profiler", "version"), ("kmc", ""), ("jellyfish", "--version"), ("checkm", "--version")]:
    p = shutil.which(tool)
    say(f"{tool}: " + (run([p, flag] if flag else [p]).splitlines()[0] if p else "bu makinede yok"))
if shutil.which("amrfinder"):
    say("AMRFinder veritabani: " + run(["amrfinder", "--database_version"]).replace("\n", " | "))

say("\n== PROJEDE SURUM IZLERI (AMRFinderPlus / TB-Profiler / protokol) ==")
pats = ["**/*version*", "**/*surum*", "**/*protocol*", "**/*protokol*", "**/amrfinder*.log", "**/*.yml", "**/requirements*.txt"]
seen = set()
for p in pats:
    for f in glob.glob(p, recursive=True):
        if os.path.isfile(f) and f not in seen and os.path.getsize(f) < 5_000_000:
            seen.add(f); say(f"  {f}")
# amrfinder ciktilarinda surum satiri
for f in glob.glob("data/**/*amr*", recursive=True)[:200]:
    if os.path.isfile(f) and f.endswith((".tsv", ".txt", ".log", ".json")):
        try:
            with open(f, encoding="utf-8", errors="ignore") as h:
                for _, line in zip(range(15), h):
                    l = line.lower()
                    if "software version" in l or "database version" in l or "tb-profiler" in l and "version" in l:
                        say(f"  {f}: {line.strip()[:160]}"); break
        except Exception:
            pass
say("\n== conda ortami ==")
say(run("conda list --export", shell=True)[:3000] if shutil.which("conda") else "conda bulunamadi")
open("surumler.txt", "w", encoding="utf-8").write("\n".join(out))
say("\nKaydedildi: surumler.txt")
