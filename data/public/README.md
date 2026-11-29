# Public datasets

`ctr23/`: the numeric datasets of the OpenML-CTR23 regression suite (Fischer, Feurer & Bischl 2023; OpenML study 353)
with 1 000–100 000 rows and at most 20 inputs, fetched by `code/data_tools/fetch_ctr23.py` for E7 (STUDY D-24).
`ctr23/manifest.json` lists each dataset's OpenML id, source URL, licence (CC BY 4.0, CC0 or public), citation, the
MD5 checked against OpenML and the SHA-256 of the CSV. Each CSV holds the inputs and the target as the last column `y`.
These are public data. The real study data (R-FEA, R-AIR) never leave the laptop and are not here.
