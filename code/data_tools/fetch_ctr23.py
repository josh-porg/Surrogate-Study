"""Fetch the OpenML-CTR23 regression suite (Fischer, Feurer & Bischl 2023; OpenML study 353) for E7 (D-LARGE).

Keeps the datasets that suit a surrogate study: every feature numeric, 1 000 <= n <= 100 000 rows, at most 20 inputs.
Each one is written as data/public/ctr23/<name>.csv (inputs, then the target as the last column `y`) with a manifest
(data/public/ctr23/manifest.json: OpenML id, URL, licence, citation, MD5 checked against OpenML, SHA-256 of the CSV).
Public data under the licences in the manifest; re-runs skip datasets already fetched.

    python code/data_tools/fetch_ctr23.py
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "public" / "ctr23"
API = "https://www.openml.org/api/v1/json"
N_MIN, N_MAX, D_MAX = 1_000, 100_000, 20


def get(url, binary=False):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "surrogate-study"}), timeout=120) as r:
        b = r.read()
    return b if binary else json.loads(b.decode("utf8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man_f = OUT / "manifest.json"
    manifest = json.loads(man_f.read_text(encoding="utf8")) if man_f.exists() else {}
    study = get(f"{API}/study/353")["study"]
    data_ids = study.get("data", {}).get("data_id") or []
    if not data_ids:                                          # a task suite: map task ids to data ids
        tasks = study["tasks"]["task_id"]
        data_ids = []
        for t in tasks:
            ti = get(f"{API}/task/{t}")["task"]["input"]
            data_ids += [x["data_set"]["data_set_id"] for x in ti if x["name"] == "source_data"]
    print(f"{len(data_ids)} datasets in the suite")
    from scipy.io import arff
    for did in data_ids:
        meta = get(f"{API}/data/{did}")["data_set_description"]
        name = meta["name"]
        if name in manifest:
            continue
        q = {x["name"]: x.get("value") for x in get(f"{API}/data/qualities/{did}")["data_qualities"]["quality"]}
        n, nf = int(float(q["NumberOfInstances"])), int(float(q["NumberOfFeatures"])) - 1
        nsym = int(float(q.get("NumberOfSymbolicFeatures") or 0))
        if not (N_MIN <= n <= N_MAX) or nf > D_MAX or nsym > 0:
            print(f"  skip {name}: n={n}, d={nf}, symbolic={nsym}"); continue
        raw = get(meta["url"], binary=True)
        if hashlib.md5(raw).hexdigest() != meta.get("md5_checksum", hashlib.md5(raw).hexdigest()):
            print(f"  skip {name}: MD5 mismatch"); continue
        try:
            rec, attrs = arff.loadarff(io.StringIO(raw.decode("utf8", errors="replace")))
        except (NotImplementedError, ValueError) as ex:          # string attributes: not a numeric dataset
            print(f"  skip {name}: {ex}"); continue
        target = meta.get("default_target_attribute")
        cols = [a for a in attrs.names() if a != target and a not in (meta.get("ignore_attribute") or [])
                and a not in (meta.get("row_id_attribute") or [])]
        try:
            X = np.column_stack([np.asarray(rec[c], float) for c in cols]); y = np.asarray(rec[target], float)
        except (ValueError, KeyError) as ex:                    # target name not in the ARFF, non-numeric column
            print(f"  skip {name}: {ex}"); continue
        ok = np.isfinite(X).all(1) & np.isfinite(y)
        X, y = X[ok], y[ok]
        csv = OUT / f"{name}.csv"
        header = ",".join(c.replace(",", "_") for c in cols) + ",y"
        np.savetxt(csv, np.column_stack([X, y]), delimiter=",", header=header, comments="", fmt="%.10g")
        manifest[name] = dict(openml_id=int(did), url=meta["url"], licence=meta.get("licence"),
                              citation=meta.get("citation"), original=meta.get("original_data_url"),
                              n=int(len(y)), d=len(cols), target=target, md5_openml=meta.get("md5_checksum"),
                              sha256_csv=hashlib.sha256(csv.read_bytes()).hexdigest())
        man_f.write_text(json.dumps(manifest, indent=1), encoding="utf8")
        print(f"  {name}: n={len(y)}, d={len(cols)}, licence={meta.get('licence')}")
    print(f"{len(manifest)} datasets in {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
