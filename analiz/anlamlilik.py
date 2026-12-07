"""Fotoğraf başına sayım hatası: bootstrap %95 GA + eşleştirilmiş Wilcoxon + Benjamini-Hochberg."""
import json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

T = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sonuclar", "tablolar")
rng = np.random.default_rng(42)
B = 10000

def analiz(df, modeller, baz="A"):
    err = {m: (df[m] - df["arac_sayisi"]).abs().to_numpy(float) for m in modeller}
    n = len(df)
    idx = rng.integers(0, n, size=(B, n))
    out = {"n": n, "model": {}}
    for m in modeller:
        bs = err[m][idx].mean(1)
        out["model"][m] = {"mae": err[m].mean(), "ga": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    karsi = {}
    for m in modeller:
        if m == baz: continue
        d = err[baz] - err[m]  # pozitif = m daha az hata
        bs = d[idx].mean(1)
        p = wilcoxon(err[baz], err[m]).pvalue
        karsi[m] = {"fark": d.mean(), "ga": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "p": float(p)}
    # Benjamini-Hochberg
    ks = sorted(karsi, key=lambda k: karsi[k]["p"]); mm = len(ks); prev = 1.0
    for r, k in reversed(list(enumerate(ks, 1))):
        prev = min(prev, karsi[k]["p"] * mm / r); karsi[k]["p_bh"] = prev
    out["karsi_A"] = karsi
    return out

gece = pd.read_csv(os.path.join(T, "gece_arac_sayimlari.csv"))
sis = pd.read_csv(os.path.join(T, "sis_arac_sayimlari.csv"))
R = {"gece": analiz(gece, ["A", "B", "C", "D"])}
for k in sorted(sis["kaynak"].unique()):
    R["sis_" + k] = analiz(sis[sis["kaynak"] == k], ["A", "S1", "S2", "S3"])
R["sis_hepsi"] = analiz(sis, ["A", "S1", "S2", "S3"])
for k, v in R.items():
    print(f"\n== {k} (n={v['n']})")
    for m, d in v["model"].items(): print(f"  {m}: MAE {d['mae']:.2f}  GA [{d['ga'][0]:.2f}, {d['ga'][1]:.2f}]")
    for m, d in v["karsi_A"].items(): print(f"  A-{m}: fark {d['fark']:+.2f} GA [{d['ga'][0]:+.2f}, {d['ga'][1]:+.2f}]  p={d['p']:.2g}  p_BH={d['p_bh']:.2g}")
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "anlamlilik.json"), "w"), indent=1, default=float)

