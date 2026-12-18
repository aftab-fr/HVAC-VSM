"""Step 6: download the three remaining datasets and describe their contents.

  ADRENALIN      Zenodo record 19553414 (DOI 10.5281/zenodo.19553414)
  PREDIS-MHI     recherche.data.gouv, DOI 10.57745/TZDEIH (Dataverse)
  LBNL Bldg 59   Dryad, DOI 10.7941/D1N33Q (anonymous API downloads may be refused)

Each dataset goes to data/<name>/. A file list is written to logs/<name>_tree.txt and the heads of
some files are printed, so that loaders can be written. Safe to run again: finished files are skipped.
"""
import json
import sys
import traceback
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-script", "Accept": "*/*"}
MAX_TOTAL = 12 << 30  # do not pull more than 12 GB per dataset without asking


def section(t):
    print(f"\n===== {t} =====", flush=True)


def get_json(url):
    req = urllib.request.Request(url, headers={**UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def download(url, dest, expect=None):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0 and (expect is None or dest.stat().st_size == expect):
        print(f"  have {dest.name} ({dest.stat().st_size >> 20} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        done, step = 0, 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if done >> 20 >= step + 100:
                step = done >> 20
                print(f"    {dest.name}: {step} MB", flush=True)
    tmp.replace(dest)
    print(f"  saved {dest.name} ({done >> 20} MB)", flush=True)
    return True


def unzip_all(d):
    for z in sorted(d.rglob("*.zip")):
        target = z.with_suffix("")
        if target.exists():
            continue
        try:
            with zipfile.ZipFile(z) as zf:
                zf.extractall(target)
            print(f"  unzipped {z.relative_to(d)}")
        except Exception as e:
            print(f"  unzip failed {z.name}: {e!r}")
    for z in sorted(d.rglob("*.zip")):  # one more level for zips inside zips
        target = z.with_suffix("")
        if not target.exists():
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(target)
                print(f"  unzipped nested {z.relative_to(d)}")
            except Exception as e:
                print(f"  nested unzip failed {z.name}: {e!r}")


def describe(name, d, max_heads=10, per_dir=3):
    files = sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() not in (".zip", ".part"))
    (HERE / "logs" / f"{name}_tree.txt").write_text(
        "\n".join(f"{p.stat().st_size:>13d}  {p.relative_to(d).as_posix()}" for p in files), encoding="utf-8")
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) >> 20} MB -> logs/{name}_tree.txt")
    ext = {}
    for p in files:
        ext[p.suffix.lower()] = ext.get(p.suffix.lower(), 0) + 1
    print("by extension:", ext)
    print("folders:", sorted({p.relative_to(d).parent.as_posix() for p in files})[:80])
    for p in files:  # documentation
        if p.suffix.lower() in (".txt", ".md", ".json", ".ttl") and p.stat().st_size < 400000 or "readme" in p.name.lower() or "key" in p.name.lower():
            try:
                txt = p.read_text(encoding="utf-8", errors="replace")
                print(f"--- doc {p.relative_to(d).as_posix()} ({p.stat().st_size} bytes)\n{txt[:3500]}")
            except Exception as e:
                print("   unreadable", p.name, repr(e))
    shown, seen_dirs = 0, {}
    for p in files:
        if p.suffix.lower() in (".csv", ".tsv", ".tab") and shown < max_heads:
            k = p.parent
            if seen_dirs.get(k, 0) >= per_dir:
                continue
            seen_dirs[k] = seen_dirs.get(k, 0) + 1
            with open(p, "rb") as f:
                print(f"--- head of {p.relative_to(d).as_posix()} ({p.stat().st_size >> 10} kB)")
                for _ in range(4):
                    print("   ", f.readline().decode("utf-8", "replace").rstrip()[:400])
                f.seek(max(0, p.stat().st_size - 400))
                tail = f.read().decode("utf-8", "replace").rstrip().splitlines()
                print("    ... last line:", tail[-1][:400] if tail else "")
            shown += 1
    names = [p.relative_to(d).as_posix() for p in files if p.suffix.lower() in (".csv", ".tsv", ".tab", ".xlsx", ".parquet")]
    print(f"data files ({len(names)}):", names[:200])


def adrenalin():
    section("ADRENALIN (Zenodo 19553414)")
    d = HERE / "data" / "adrenalin"
    rec = get_json("https://zenodo.org/api/records/19553414")
    files = rec.get("files", [])
    total = sum(f.get("size", 0) for f in files)
    print("title:", rec.get("metadata", {}).get("title"), "| licence:", rec.get("metadata", {}).get("license"))
    print(f"{len(files)} files, {total >> 20} MB")
    for f in files:
        print(f"   {f.get('size', 0) >> 10:>9d} kB  {f.get('key')}")
    if total > MAX_TOTAL:
        print("TOO LARGE: not downloading automatically. Download the needed files manually into data/adrenalin.")
        return
    for f in files:
        url = f.get("links", {}).get("self") or f"https://zenodo.org/api/records/19553414/files/{urllib.parse.quote(f['key'])}/content"
        download(url, d / f["key"], f.get("size"))
    unzip_all(d)
    describe("adrenalin", d, max_heads=40, per_dir=3)
    print("ADRENALIN OK")


def predis():
    section("PREDIS-MHI thermal (Dataverse, doi:10.57745/TZDEIH)")
    d = HERE / "data" / "predis_mhi"
    base = "https://entrepot.recherche.data.gouv.fr"
    meta = get_json(f"{base}/api/datasets/:persistentId/?persistentId=doi:10.57745/TZDEIH")
    files = meta["data"]["latestVersion"]["files"]
    total = sum(f["dataFile"].get("filesize", 0) for f in files)
    lic = meta["data"]["latestVersion"].get("license")
    print(f"{len(files)} files, {total >> 20} MB | licence: {lic}")
    for f in files[:300]:
        df = f["dataFile"]
        print(f"   {df.get('filesize', 0) >> 10:>9d} kB  {f.get('directoryLabel', '')}/{df.get('filename')}")
    if total > MAX_TOTAL:
        print("TOO LARGE: not downloading automatically.")
        return
    for f in files:
        df = f["dataFile"]
        sub = f.get("directoryLabel", "")
        try:
            download(f"{base}/api/access/datafile/{df['id']}?format=original", d / sub / df["filename"])
        except Exception as e:
            print("   failed", df.get("filename"), repr(e))
    unzip_all(d)
    describe("predis_mhi", d, max_heads=40, per_dir=20)
    print("PREDIS OK")


def lbnl59():
    section("LBNL Building 59 (Dryad, doi:10.7941/D1N33Q)")
    d = HERE / "data" / "lbnl59"
    d.mkdir(parents=True, exist_ok=True)
    if not any(d.glob("*.zip")) and not any(p for p in d.rglob("*.csv")):
        enc = urllib.parse.quote("doi:10.7941/D1N33Q", safe="")
        try:
            ds = get_json(f"https://datadryad.org/api/v2/datasets/{enc}")
            ver = ds["_links"]["stash:version"]["href"]
            fl = get_json(f"https://datadryad.org{ver}/files")
            for f in fl["_embedded"]["stash:files"]:
                href = f["_links"]["stash:download"]["href"]
                print(f"   {f.get('size', 0) >> 10:>9d} kB  {f.get('path')}  {href}")
                try:
                    download(f"https://datadryad.org{href}", d / f["path"], f.get("size"))
                except Exception as e:
                    print("   download refused:", repr(e))
        except Exception as e:
            print("Dryad API failed:", repr(e))
    if not any(d.glob("*.zip")) and not any(p for p in d.rglob("*.csv")):
        print("NO FILES. Manual step: open https://datadryad.org/dataset/doi:10.7941/D1N33Q in a browser,\n"
              "download Building_59.zip and the three small files, save them into data\\lbnl59\\ and run step 6 again.")
        return
    unzip_all(d)
    describe("lbnl59", d, max_heads=14)
    print("LBNL59 OK")


if __name__ == "__main__":
    (HERE / "logs").mkdir(exist_ok=True)
    for fn in (adrenalin, predis, lbnl59):
        try:
            fn()
        except Exception:
            traceback.print_exc()
            print("PART FAILED", flush=True)
    section("step 6 finished")
