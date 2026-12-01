"""
v6 bloklarının (banka sermayesi / kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi, melez beklentiler, nominal ücretler)
şoklarına etki-tepkiler (1 standart sapma, posterior medyanı ve %68 bandı) ve güvenilirlik karşı-olgusalı.
Çıktı: v6_soklar.png, v6_guvenilirlik.png, v6_summary.json
"""
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import tr_dsge3 as M
from dsge_est import Solver, IX, SX, N

MODEL_DIR = Path(__file__).resolve().parent
H = 21
SURF, INK2, MUTED, GRID = "#fcfcfb", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
SHOCKS = [("e_csp", "Kredi arzı (kalıcı standart\nsıkılaşması)", "#e34948"), ("e_mpp", "Makroihtiyati\nsıkılaştırma", "#eb6834"),
          ("e_g", "Kamu harcaması", "#1baf7a"), ("e_fxi", "Döviz satışı\n(müdahale)", "#2a78d6"),
          ("e_pb", "Güvenilirlik kaybı\n(algılanan hedef ↑)", "#6250d6"), ("e_mw", "Asgari ücret\n(ücret maliyeti)", "#eda100")]
VARS = [("y", "GSYH (%)", 1), ("pi", "TÜFE enfl. (yıllık puan)", 4), ("bl", "Reel kredi (%)", 1), ("i", "Politika faizi (yıllık puan)", 4),
        ("q", "Reel kur (%, + = değer kaybı)", 1)]

def params(theta=None, names=None, extra=None):
    p = dict(M.BASE); p.update(pd.read_csv(MODEL_DIR / "s1_posterior_table.csv", index_col=0).post_mean.to_dict())
    if theta is not None: p.update(dict(zip(names, theta)))
    p.update(extra or {}); return p

def irf(p, shock, h=H):
    sol = Solver().solve(p)
    if sol is None: return None
    P, Q = sol[:2]; z = np.zeros((h, N)); z[0] = Q[:, SX[shock]] * p["sd_" + shock[2:]]
    for t in range(1, h): z[t] = P @ z[t - 1]
    return z

if __name__ == "__main__":
    names = list(pd.read_csv(MODEL_DIR / "s1_posterior_table.csv", index_col=0).index)
    D = np.load(MODEL_DIR / "s1_draws.npy"); rng = np.random.default_rng(7); D = D[rng.choice(len(D), 200, replace=False)]
    Z = {s: [] for s, _, _ in SHOCKS}
    for th in D:
        p = params(th, names)
        for s, _, _ in SHOCKS:
            z = irf(p, s)
            if z is not None: Z[s].append(z)
    Z = {s: np.array(v) for s, v in Z.items()}
    fig, ax = plt.subplots(len(SHOCKS), len(VARS), figsize=(13, 13.5), sharex=True); hh = np.arange(H); summ = {}
    kb_ = M.BASE.get("kb", 40.0)
    for r, (s, lab, col) in enumerate(SHOCKS):
        summ[s] = {}
        for c, (v, vl, sc) in enumerate(VARS):
            x = sc * Z[s][:, :, IX[v]]; q = np.percentile(x, [16, 50, 84], 0); a = ax[r, c]
            a.fill_between(hh, q[0], q[2], color=col, alpha=0.22, lw=0); a.plot(hh, q[1], color=col, lw=1.8); a.axhline(0, color=MUTED, lw=0.7)
            if r == 0: a.set_title(vl, fontsize=9.5, loc="left")
            if c == 0: a.set_ylabel(lab, fontsize=9)
            summ[s][v] = {"h0": round(float(q[1][0]), 3), "h4": round(float(q[1][4]), 3), "h8": round(float(q[1][8]), 3),
                          "h12": round(float(q[1][12]), 3), "h20": round(float(q[1][20]), 3),
                          "h8_p16": round(float(q[0][8]), 3), "h8_p84": round(float(q[2][8]), 3)}
        bl = -np.median(Z[s][:, :, IX["spr"]], 0) * params()["kb"]; summ[s]["blts"] = {f"h{h}": round(float(bl[h]), 2) for h in (0, 4, 8, 12, 20)}
    for a in ax[-1]: a.set_xlabel("Çeyrek"); a.set_xticks([0, 4, 8, 12, 16, 20])
    fig.suptitle("v6 bloklarının şokları: 1 standart sapmalık şoka tepkiler (2006Ç1–2019Ç4 posterior medyanı, %68 bant)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(MODEL_DIR / "v6_soklar.png", dpi=140); plt.close(fig)

    # güvenilirlik karşı-olgusalı: tahmin edilen ω ile tam güvenilirlik (ω = 1); maliyet şoku ve faiz şoku
    p0 = params(); cf = {}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for j, (s, ttl) in enumerate([("e_cp", "Yerli maliyet şoku: TÜFE enfl. (yıllık puan)"), ("e_m", "Faiz şoku: TÜFE enfl. (yıllık puan)"),
                                  ("e_m", "Faiz şoku: GSYH (%)")]):
        v = "y" if j == 2 else "pi"; sc = 1 if j == 2 else 4
        for om, col, lab, key in [(p0["om_x"], "#e34948", f"Tahmin edilen güvenilirlik (ω = {p0['om_x']:.2f})", "tahmin"),
                                  (1.0, "#2a78d6", "Tam güvenilirlik (ω = 1)", "tam")]:
            z = irf(params(extra={"om_x": om}), s)
            if s == "e_m": z = z * 0.25 / z[0, IX["i"]]   # faiz etki anında yıllık +1 puan
            ax[j].plot(hh, sc * z[:, IX[v]], color=col, lw=1.8, label=lab)
            cf[f"{s}|{v}|{key}"] = {"h0": round(float(sc * z[0, IX[v]]), 3), "h4": round(float(sc * z[4, IX[v]]), 3),
                "h8": round(float(sc * z[8, IX[v]]), 3), "kum8": round(float(sc * z[:9, IX[v]].sum()), 3), "kum20": round(float(sc * z[:, IX[v]].sum()), 3)}
        ax[j].axhline(0, color=MUTED, lw=0.7); ax[j].set_title(ttl, loc="left", fontsize=9.5); ax[j].set_xlabel("Çeyrek")
    ax[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Güvenilirliğin rolü: melez beklentiler ile tam güvenilirlik karşılaştırması (posterior ortalama)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(MODEL_DIR / "v6_guvenilirlik.png", dpi=150); plt.close(fig)
    # fedakârlık oranı: 8 çeyreklik kümülatif GSYH kaybı / kümülatif enflasyon düşüşü
    for k in ("tahmin", "tam"):
        cf[f"fedakarlik|{k}"] = round(cf[f"e_m|y|{k}"]["kum8"] / cf[f"e_m|pi|{k}"]["kum8"] * 4, 3)
    json.dump({"irf": summ, "guvenilirlik": cf}, open(MODEL_DIR / "v6_summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(cf, indent=1, ensure_ascii=False))
    for s in summ: print(s, {v: summ[s][v]["h8"] for v in summ[s] if v != "blts"}, summ[s]["blts"])
