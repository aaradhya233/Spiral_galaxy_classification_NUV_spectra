"""Compare the original binary labels with an explicit-bar-code reading of the GALEX Atlas morphological types."""
import csv
import re
import sys

import pandas as pd

catalog_csv, res = sys.argv[1], sys.argv[2]
rows = list(csv.reader(open(catalog_csv, encoding="utf-8")))
header, body = rows[0], rows[2:]
body = [r[:5] + [",".join(r[5:7])] + r[7:] if len(r) == len(header) + 1 else r for r in body]
cat = pd.DataFrame(body, columns=header)
cat["Target Name"] = cat["Target Name"].str.strip()
cat["type"] = cat["Morphological Type"].str.strip()


def bar_class(t):
    """barred = SB/IB/SAB/IAB, unbarred = SA/IA (explicit RC3 family), unknown = no family given."""
    core = re.sub(r"^\([^)]*\)\s*", "", t or "")  # drop outer-ring prefix like (R') or (R)
    if re.match(r"(SAB|IAB)", core):
        return "weak_bar"
    if re.match(r"(SB|IB)", core):
        return "barred"
    if re.match(r"(SA|IA)", core):
        return "unbarred"
    return "unknown"


lab = pd.concat([pd.read_csv(f"{res}/trainlabel (1).csv").assign(split="train"),
                 pd.read_csv(f"{res}/testlabel (1).csv").assign(split="test")])
lab["Target Name"] = lab["Target Name"].str.strip()
m = lab.merge(cat[["Target Name", "type", "RC3 T type"]], on="Target Name", how="left")
m["family"] = m["type"].map(bar_class)
print(pd.crosstab(m["family"], m["Label"].fillna(-1).astype(int), margins=True))
print()
print(pd.crosstab([m["split"], m["family"]], m["Label"].fillna(-1).astype(int)))
print("\nexamples labelled 0 with no bar family:")
print(m[(m.family == "unknown") & (m.Label == 0)]["type"].value_counts().head(15))
m.to_csv(sys.argv[3], index=False)
