"""
v6 (banka sermayesi, kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi, beklentiler, ücretler) ile v5 modelinin para politikası etki-tepkilerinin LP-IV tepkileriyle karşılaştırılması.
Çıktı: lp_fit.png, lp_fit.json
"""
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tr_dsge3 as M
from dsge_est import Solver, mp_irf, IX
MODEL_DIR = Path(__file__).resolve().parent
H = 9
LP = json.load(open(MODEL_DIR / "lp_bank.json", encoding="utf-8"))
PAN = [("gdp", "y", "GSYH (%)"), ("inv", "inv", "Reel yatırım (%)"), ("credit", "bl", "Reel kredi (%)"),
       ("blts_std", "blts", "Kredi standartları (net %)"), ("spread", "spread_a", "Kredi faizi farkı (yıllık puan)")]
V5_OFF = dict(v6_bank=0, v6_mpp=0, v6_fis=0, v6_fx=0, v6_exp=0, v6_wage=0)   # v5: v6 blokları kapalı

def irfs(table, extra=None, draws=None, names=None, n=200, seed=3):
    base = dict(M.BASE); base.update(pd.read_csv(MODEL_DIR / table, index_col=0).post_mean.to_dict()); base.update(extra or {})
    out = []
    thetas = [None]
    if draws is not None:
        rng = np.random.default_rng(seed); thetas = draws[rng.choice(len(draws), min(n, len(draws)), replace=False)]
    for th in thetas:
        p = dict(base)
        if th is not None: p.update(dict(zip(names, th)))
        sol = Solver().solve(p)
        if sol is None: continue
        out.append(mp_irf(*sol, p, H))
    return out

if __name__ == "__main__":
    names = list(pd.read_csv(MODEL_DIR / "s1_posterior_table.csv", index_col=0).index)
    d5 = irfs("s1_posterior_table.csv", draws=np.load(MODEL_DIR / "s1_draws.npy"), names=names)
    v4 = irfs("s1_posterior_table_v5.csv", V5_OFF)[0]
    fig, axg = plt.subplots(2, 3, figsize=(11, 6.6)); axes = axg.flat; hh = np.arange(H); summ = {}
    for ax, (lk, mk, lab) in zip(axes, PAN):
        b, se = np.array(LP[lk]["b"]), np.array(LP[lk]["se"])
        ax.fill_between(hh, b - 1.645 * se, b + 1.645 * se, color="#898781", alpha=0.18, lw=0)
        ax.plot(hh, b, color="#52514e", lw=2, ls="--", label="LP-IV (veri)")
        m5 = np.array([o[mk] for o in d5]); q = np.percentile(m5, [16, 50, 84], 0)
        ax.fill_between(hh, q[0], q[2], color="#2a78d6", alpha=0.25, lw=0)
        ax.plot(hh, q[1], color="#2a78d6", lw=2, label="v6 model (%68 bant)")
        ax.plot(hh, v4[mk], color="#eb6834", lw=1.6, label="v5 model")
        ax.axhline(0, color="#898781", lw=0.8); ax.set_title(lab, loc="left", fontsize=10); ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel("Çeyrek")
        summ[lk] = {"lp": b.round(2).tolist(), "v6": q[1].round(2).tolist(), "v5": np.round(v4[mk], 2).tolist()}
    h_, l_ = axg[0, 0].get_legend_handles_labels(); axg[1, 2].axis("off"); axg[1, 2].legend(h_, l_, frameon=False, fontsize=10, loc="center")
    fig.suptitle("Faiz +1 puan şoku: model ve LP-IV tepkileri\n(2006Ç1–2019Ç4; gri: LP-IV %90 bandı)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(MODEL_DIR / "lp_fit.png", dpi=150)
    json.dump(summ, open(MODEL_DIR / "lp_fit.json", "w"), indent=1)
    for k, v in summ.items(): print(k, v)
