"""
Banka kanalı ön testi: para politikası şokunun kredi ve banka değişkenlerine etkisi (LP-IV, 2006Ç1–2019Ç4).
Şok ve kontroller lpiv.py ile aynıdır: Δi_t (yıllık puan), araç = Romer-Romer tipi şok; kontroller dy, pi, dq, Δi, doil
(2 gecikme) ve bağımlı değişkenin kendi 2 gecikmesi. Tepkiler politika faizinde etki anında +1 puanlık artışa göredir.
  - Kredi faizi farkı: ticari kredi faizi − politika faizi (yıllık puan), fark: y_{t+h} − y_{t−1}
  - Reel kredi: mevduat bankaları toplam kredileri / TÜFE (log ×100), fark
  - Kredi/GSYH (BIS), fark
  - Kredi standartları, sermaye yeterliliği kısıtının standartlara etkisi, kredi talebi (TCMB Banka Kredileri Eğilim Anketi,
    işletmeler; net yüzde; eksi = sıkılaştırma / talepte azalma), düzey: y_{t+h}
  - Karşılaştırma için GSYH ve reel yatırım (log ×100), fark
"""
from pathlib import Path
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from lpiv import load, rr_shock, nw_se
MODEL_DIR = Path(__file__).resolve().parent
H = 8

def lp(y, m, rr, h, kind):
    lhs = (y.shift(-h) - y.shift(1)) if kind == "diff" else y.shift(-h)
    own = [y.diff().shift(1), y.diff().shift(2)] if kind == "diff" else [y.shift(1), y.shift(2)]
    C = pd.concat(own + [m[c].shift(l) for c in ["dy", "pi", "dq", "di", "doil"] for l in (1, 2)], axis=1)
    df = pd.concat([lhs.rename("y"), m["di"].rename("x"), rr.rename("z"), C], axis=1).loc["2006Q1":"2019Q4"].dropna()
    W = np.column_stack([np.ones(len(df)), df.drop(columns=["y", "x", "z"]).values])
    r = lambda v: v - W @ np.linalg.lstsq(W, v, rcond=None)[0]
    yv, x, z = r(df.y.values), r(df.x.values), r(df.z.values)
    pi1 = z @ x / (z @ z); xh = pi1 * z
    b = xh @ yv / (xh @ x); e = yv - b * x
    return b, nw_se(xh[:, None], e, h + 1)[0], len(df)

def run():
    m, _ = load(); rr = rr_shock(m)
    d = pd.read_csv(MODEL_DIR / "data/evds_raw.csv", index_col=0)
    f = pd.read_csv(MODEL_DIR / "data/financial.csv", index_col=0)
    b = pd.read_csv(MODEL_DIR / "data/bank.csv", index_col=0)
    rate = d["aofm"].fillna(d["polrate_bis"])
    V = {"spread": ("Kredi faizi farkı (yıllık puan)", f.loan_rate - rate, "diff"),
         "loan_rate": ("Ticari kredi faizi (yıllık puan)", f.loan_rate, "diff"),
         "credit": ("Reel kredi (%)", 100 * np.log(b.loans_db / d.cpi_sa), "diff"),
         "credit_gdp": ("Kredi/GSYH (puan)", f.credit_gdp, "diff"),
         "blts_std": ("Kredi standartları (net %, − = sıkılaşma)", b.blts_std, "level"),
         "blts_capital": ("Sermaye kısıtının standartlara etkisi (net %)", b.blts_capital, "level"),
         "blts_demand": ("Kredi talebi (net %)", b.blts_demand, "level"),
         "blts_expect": ("Ekonomik beklentilerin standartlara etkisi", b.blts_expect, "level"),
         "blts_collateral": ("Teminat riskinin standartlara etkisi", b.blts_collateral, "level"),
         "blts_funding": ("Piyasa fonlamasının standartlara etkisi", b.blts_funding, "level"),
         "blts_liquidity": ("Likidite pozisyonunun standartlara etkisi", b.blts_liquidity, "level"),
         "gdp": ("GSYH (%)", 100 * np.log(d.gdp), "diff"),
         "inv": ("Reel yatırım (%)", 100 * np.log(f.inv), "diff")}
    out = {}
    for k, (lab, y, kind) in V.items():
        res = np.array([lp(y, m, rr, h, kind)[:2] for h in range(H + 1)])
        out[k] = dict(label=lab, b=res[:, 0].round(3).tolist(), se=res[:, 1].round(3).tolist())
    return out

if __name__ == "__main__":
    out = run()
    json.dump(out, open(MODEL_DIR / "lp_bank.json", "w"), ensure_ascii=False, indent=1)
    for k, v in out.items():
        b, se = np.array(v["b"]), np.array(v["se"])
        print(f"{v['label']:46s}", " ".join(f"{x:6.2f}{'*' if abs(x) > 1.645 * s else ' '}" for x, s in zip(b, se)))
    fig, axes = plt.subplots(4, 4, figsize=(13, 10)); hh = np.arange(H + 1)
    for ax, (k, v) in zip(axes.flat, out.items()):
        b, se = np.array(v["b"]), np.array(v["se"])
        ax.fill_between(hh, b - 1.645 * se, b + 1.645 * se, color="#2a78d6", alpha=0.18, lw=0)
        ax.fill_between(hh, b - se, b + se, color="#2a78d6", alpha=0.25, lw=0)
        ax.plot(hh, b, color="#2a78d6", lw=2); ax.axhline(0, color="#898781", lw=0.8)
        ax.set_title(v["label"], loc="left", fontsize=9.5); ax.set_xticks([0, 2, 4, 6, 8])
    for ax in axes[3]: ax.set_xlabel("Çeyrek")
    for ax in list(axes.flat)[len(out):]: ax.axis("off")
    fig.suptitle("Faiz +1 puan şokuna LP-IV tepkileri, 2006Ç1–2019Ç4 (%68 ve %90 bantlar)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(MODEL_DIR / "lp_bank.png", dpi=150)
