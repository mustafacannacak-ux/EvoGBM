"""Download the OpenML tables of this folder to ~/scikit_learn_data (about 67 MB).

evogbm_new holds the 49 tables of tables.json, evogbm_dev the 15 development tables.
One table (socmob) may only be used for non-commercial scholarly and teaching purposes.

    python benchmarks/tree_search/download_tables.py
"""

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path.home() / "scikit_learn_data"
DEV = (30, 60, 181, 182, 189, 197, 225, 287, 507, 1046, 1489, 1504, 40701, 40983, 40984)


def fetch(job):
    folder, number, url = job
    path = ROOT / folder / f"{number}.pq"
    if not path.exists():
        request = urllib.request.Request(url, headers={"User-Agent": "python"})
        content = urllib.request.urlopen(request, timeout=90).read()
        if content[:4] != b"PAR1" or content[-4:] != b"PAR1":
            raise OSError(f"{url} is not a complete parquet file")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path.stat().st_size


if __name__ == "__main__":
    base = "https://data.openml.org/datasets/{0:04d}/{1:04d}/dataset_{1}.pq"
    tables = json.loads((HERE / "tables.json").read_text())
    jobs = [("evogbm_new", t["id"], t["url"].replace("http://", "https://")) for t in tables]
    jobs += [("evogbm_dev", i, base.format(i // 10000, i)) for i in DEV]
    with ThreadPoolExecutor(6) as pool:
        sizes = list(pool.map(fetch, jobs))
    print(len(sizes), "files,", round(sum(sizes) / 1e6, 1), "MB")
