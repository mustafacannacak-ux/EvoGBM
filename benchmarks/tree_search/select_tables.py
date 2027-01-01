"""Choose the 49 tables of corrected_splits.py from the metadata in candidates.json; no table is opened."""

# ruff: noqa: E402, E741
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
from concurrent.futures import ThreadPoolExecutor

R = json.load(open(HERE / "candidates.json"))
paper = {
    23,
    29,
    31,
    37,
    44,
    54,
    1461,
    1462,
    1464,
    1494,
    1510,
    1590,
    28,
    40975,
    44956,
    44957,
    44959,
    44960,
    44977,
}  # the 29 datasets of the paper
dev = {
    1489,
    182,
    40701,
    40983,
    40984,
    40982,
    44980,
    44978,
    44971,
    44972,
    45402,
    44981,
}  # the 15 development datasets and close relatives
family = {
    "mfeat-fourier",
    "mfeat-zernike",
    "mfeat-karhunen",
    "pc3",
    "pc1",
    "kc1",
    "kc2",
}  # one table per family: mfeat-morphological, pc4
leak = {"MiceProtein"}  # columns that give the class away
out = []
why = {}
for r in R:
    w = (
        "paper"
        if r["id"] in paper
        else "dev"
        if r["id"] in dev
        else "same family"
        if r["name"] in family
        else "leaks the class"
        if r["name"] in leak
        else "fewer than 500 rows"
        if r["n"] < 500
        else "over 100 features"
        if r["p"] > 100
        else "over 10 classes"
        if r["classes"] > 10
        else None
    )
    if w:
        why.setdefault(w, []).append(r["name"])
    else:
        out.append(r)
H = {"User-Agent": "python"}


def size(r):
    i = r["id"]
    try:
        d = json.load(
            urllib.request.urlopen(
                urllib.request.Request(f"https://www.openml.org/api/v1/json/data/{i}", headers=H),
                timeout=30,
            )
        )["data_set_description"]
        u = (
            d.get("parquet_url")
            or f"https://data.openml.org/datasets/{i // 10000:04d}/{i:04d}/dataset_{i}.pq"
        )
        h = urllib.request.urlopen(
            urllib.request.Request(u.replace("http://", "https://"), headers=H, method="HEAD"),
            timeout=30,
        )
        r.update(
            target=d.get("default_target_attribute"),
            ignore=d.get("ignore_attribute"),
            licence=d.get("licence"),
            url=u,
            mb=int(h.headers.get("Content-Length", 0)) / 1e6,
        )
    except Exception as e:
        r.update(error=str(e), mb=None)
    return r


with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(size, out))
json.dump(out, open(HERE / "tables.json", "w"), indent=1)
for k, v in why.items():
    print("excluded:", k, len(v), v)
for g, f in (
    ("binary", lambda r: r["classes"] == 2),
    ("multi", lambda r: r["classes"] > 2),
    ("reg", lambda r: r["classes"] == 0),
):
    s = [r for r in out if f(r)]
    print(
        "\n",
        g,
        len(s),
        "with categories",
        sum(r["cat"] > 0 for r in s),
        "MB",
        round(sum(r["mb"] or 0 for r in s), 2),
    )
    for r in s:
        print(
            "  ",
            r["id"],
            r["name"],
            r["n"],
            r["p"],
            "cat",
            r["cat"],
            "K",
            r["classes"],
            "miss",
            r["miss"],
            "| target",
            r.get("target"),
            "| ignore",
            r.get("ignore"),
            "|",
            r.get("licence"),
            "| MB",
            r["mb"] and round(r["mb"], 3),
            r.get("error", ""),
        )
print("total", len(out), round(sum(r["mb"] or 0 for r in out), 2), "MB")
