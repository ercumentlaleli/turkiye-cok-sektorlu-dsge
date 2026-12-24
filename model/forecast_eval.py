"""
Örneklem dışı tahmin performansı, 2024Ç1–2026Ç2.
  python forecast_eval.py mode <T> <başlangıç 0|1>   : rejim değişkenli modelin yalnızca T çeyreğine kadarki veriyle posterior modu
  python forecast_eval.py run [yol sayısı] [dusuk] [v7]; mode komutuna da v7 eklenebilir (msdsge_v7.py)
  python forecast_eval.py run                        : tahminler, hata ölçüleri, grafikler
Bilgi setleri (tahmin ufku boyunca bilinen gözlenenler):
  kosulsuz: hiçbiri | dis: Brent ve AB-4 göstergesi | dis_faiz: + politika faizi | dis_faiz_kur: + reel kur
  dis_faiz_ps: dış dünya + faiz, ancak faiz patikası yalnızca para politikası şoklarıyla sağlanır (diğer senaryolarda model faizi hangi
  şokların getirdiğini kendisi çıkarır ve yüksek faizi kısmen yüksek enflasyon haberi olarak okur)
Koşullama, gelecek gözlenenlerin ortak normal dağılımı üzerinden yapılır (Waggoner-Zha 1999 ile aynı koşullu dağılım); rejim yolları
simüle edilir ve koşul verisinin olabilirliğiyle ağırlıklandırılır. Parametreler moddadır: bantlar parametre belirsizliğini içermez.
"""
import os; from pathlib import Path; os.chdir(Path(__file__).resolve().parent)   # göreli yollar model/ klasörüne göredir
import sys, json, glob
import numpy as np, pandas as pd
import msdsge as MS, dsge_est as DE, msdsge_v7 as V7

NEW = "v7" in sys.argv; sys.argv = [x for x in sys.argv if x != "v7"]   # "v7" eklenirse üç politika rejimli, zamanla değişen eğilim enflasyonlu model
CLS = V7.MS7Estimator if NEW else MS.MSEstimator; TAG = "_v7" if NEW else ""; MODE = "fc7_mode" if NEW else "fc_mode"

ORIGINS = ["2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1"]
END = "2026Q2"; HMAX = 10
SETS = {"kosulsuz": [], "dis": ["doil", "ystar"], "dis_faiz": ["doil", "ystar", "i"], "dis_faiz_kur": ["doil", "ystar", "i", "dq"]}

def joint_forecast(path, a, P, Ts, RR, Zs, cs, H):
    """Verilen rejim yolu için gelecek gözlenenlerin [y_1..y_h] ortak ortalaması ve kovaryansı."""
    k = len(H); h = len(path); m = np.zeros(h * k); V = np.zeros((h * k, h * k)); C = []   # C[s] = Cov(durum_t, y_s)
    for t, s in enumerate(path):
        a = Ts[s] @ a; P = Ts[s] @ P @ Ts[s].T + RR[s]; C = [Ts[s] @ c for c in C]; Z = Zs[s]
        m[t * k:(t + 1) * k] = Z @ a + cs[s]
        for r, c in enumerate(C):
            b = Z @ c; V[t * k:(t + 1) * k, r * k:(r + 1) * k] = b; V[r * k:(r + 1) * k, t * k:(t + 1) * k] = b.T
        PZ = P @ Z.T; V[t * k:(t + 1) * k, t * k:(t + 1) * k] = Z @ PZ + H; C.append(PZ)
    return m, V

def policy_response(path, Ts, Rs, Zs):
    """Θ: (h·k) x h; s döneminde 1 standart sapmalık para politikası şokunun gözlenenlere etkisi."""
    h, k = len(path), len(Zs[0]); TH = np.zeros((h * k, h)); e = MS.SX["e_m"]
    for s in range(h):
        x = Rs[path[s]][:, e]
        for t in range(s, h):
            if t > s: x = Ts[path[t]] @ x
            TH[t * k:(t + 1) * k, s] = Zs[path[t]] @ x
    return TH

def forecasts(E, ss, Yhist, Yfut, npath, seed=0, ndraw=5):
    """Her bilgi seti için (ağırlıklı ortalama, çekilişler, ağırlıklar, etkin yol sayısı). Yfut: h x k gerçekleşme (taban çıkarılmış)."""
    Ts, Rs, Zs, cs, Pi = ss; rng = np.random.default_rng(seed); h, k = Yfut.shape; H = E.H
    _, filt, a, Pm = MS.kim_filter(Ts, Rs, Zs, cs, H, Pi, Yhist, return_state=True)
    RR = [R @ R.T for R in Rs]; S = len(Ts); acc = {q: [] for q in [*SETS, "dis_faiz_ps"]}; memo = {}
    for _ in range(npath):
        s = s0 = rng.choice(S, p=filt[-1] / filt[-1].sum()); path = []
        for _t in range(h): s = rng.choice(S, p=Pi[s] / Pi[s].sum()); path.append(int(s))
        key = (int(s0), *path)
        if key not in memo: memo[key] = (*joint_forecast(path, a[s0], Pm[s0], Ts, RR, Zs, cs, H), policy_response(path, Ts, Rs, Zs))
        m, V, TH = memo[key]; eps = rng.standard_normal((ndraw, h * k))
        Lv = np.linalg.cholesky(V + 1e-9 * np.eye(h * k)); x = m + eps @ Lv.T
        for q, names in SETS.items():
            idx = np.array([t * k + E.obsn.index(n) for t in range(h) for n in names], int)
            if len(idx) == 0: acc[q].append((0.0, m, x)); continue
            y = Yfut.ravel()[idx]; F = V[np.ix_(idx, idx)]; G = np.linalg.solve(F, V[idx]).T; v = y - m[idx]
            lw = -0.5 * (v @ np.linalg.solve(F, v) + np.linalg.slogdet(F)[1])
            acc[q].append((lw, m + G @ v, x + (y - x[:, idx]) @ G.T))          # Matheron güncellemesi: koşullu dağılımdan çekiliş
            if q == "dis":
                ji = np.arange(h) * k + E.obsn.index("i"); A = TH @ np.linalg.inv(TH[ji]); yi = Yfut.ravel()[ji]; _, m1, x1 = acc[q][-1]
                acc["dis_faiz_ps"].append((lw, m1 + A @ (yi - m1[ji]), x1 + (yi - x1[:, ji]) @ A.T))
    out = {}
    for q, L in acc.items():
        lw = np.array([l[0] for l in L]); w = np.exp(lw - lw.max()); w /= w.sum()
        out[q] = (np.tensordot(w, np.array([l[1] for l in L]), 1).reshape(h, k), np.concatenate([l[2] for l in L]).reshape(-1, h, k),
                  np.repeat(w, ndraw) / ndraw, float(1 / np.sum(w ** 2)))
    return out, filt[-1]

if __name__ == "__main__" and sys.argv[1] == "mode":
    T, st = sys.argv[2], int(sys.argv[3]); E = CLS(end=T); m0 = json.load(open("ms_mode.json"))
    if NEW: X, C = V7.starts(E.names); x0 = X[st]
    else: assert m0["names"] == E.names; x0, C = np.array(m0["starts"][st]), np.load("ms_cov.npy")
    if NEW: x0, _ = E.find_mode_bfgs(x0, C, forward=True)      # önce ucuz ileri fark, sonra merkezi farkla son adım
    x, lp = E.find_mode_bfgs(x0, C)
    json.dump(dict(names=E.names, theta=list(x), lp=lp), open(f"{MODE}_{T}_{st}.json", "w")); print(T, st, round(lp, 3), flush=True)

class FixedEstimator(MS.MSEstimator):
    """Rejimsiz kıyas modeli: 2006–2019 posterior ortalaması ve 2006–2019 ortalamaları, sonradan hiç güncellenmez."""
    def regime_params(self, th):
        return [dict(self.p1) for _ in MS.STATES], np.eye(MS.S), {"off_" + o: 0.0 for o in MS.NOMINAL}

ANN = lambda x: 100 * (np.exp(np.asarray(x) / 100) - 1)
def targets(path, hist):
    """path: (..., h, k) tahmin (ham birim), hist: son çeyrekler (>=3) -> hedef değişkenler (..., h)."""
    ix = {o: j for j, o in enumerate(OBSN)}; h = path.shape[-2]
    def yoy(o):
        full = np.concatenate([np.broadcast_to(hist[-3:, ix[o]], path.shape[:-2] + (3,)), path[..., ix[o]]], -1)
        return ANN(sum(full[..., j:j + h] for j in range(4)))
    return {"enf_yillik": yoy("pi"), "enf_ceyrek": path[..., ix["pi"]], "faiz": 4 * path[..., ix["i"]], "gsyh_yillik": yoy("dy"),
            "gsyh_ceyrek": path[..., ix["dy"]], "reel_kur": ANN(-np.cumsum(path[..., ix["dq"]], -1))}
LAB = {"enf_yillik": "Yıllık TÜFE enflasyonu (%)", "enf_ceyrek": "Çeyreklik TÜFE enflasyonu (puan)", "faiz": "Politika faizi (yıllık, %)",
       "gsyh_yillik": "Yıllık GSYH büyümesi (%)", "gsyh_ceyrek": "Çeyreklik GSYH büyümesi (puan)", "reel_kur": "TL reel değeri (tahmin başlangıcına göre, %)"}
SLAB = {"kosulsuz": "Koşulsuz", "dis": "Dış dünya biliniyor", "dis_faiz": "Dış dünya + faiz", "dis_faiz_kur": "Dış dünya + faiz + kur", "dis_faiz_ps": "Dış dünya + faiz (politika şokuyla)",
        "sabit|kosulsuz": "Sabit model (2006–19), koşulsuz", "sabit|dis": "Sabit model (2006–19), dış dünya", "ry": "Rastgele yürüyüş", "ar1": "AR(1)"}

def wq(x, w, qs):
    """Ağırlıklı yüzdelikler; x: (n, h)."""
    o = np.argsort(x, 0); xs = np.take_along_axis(x, o, 0); cw = np.cumsum(w[o], 0)
    return np.array([[xs[min(np.searchsorted(cw[:, j], q), len(x) - 1), j] for j in range(x.shape[1])] for q in qs])

def benchmarks(raw, T, h):
    """Rastgele yürüyüş (büyüme için: son değer; reel kur için: değişim yok) ve genişleyen pencereli AR(1)."""
    d = raw.loc[:T]; k = raw.shape[1]; rw = np.zeros((h, k)); ar = np.zeros((h, k))
    for j, o in enumerate(raw.columns):
        s = d[o].copy(); s.loc["2020Q2":"2020Q4"] = np.nan; last = s.dropna().iloc[-1]
        rw[:, j] = 0.0 if o == "dq" else last
        z = pd.concat([s, s.shift()], axis=1).dropna().values
        b = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z[:, 1]]), z[:, 0], rcond=None)[0]; x = last
        for t in range(h): x = b[0] + b[1] * x; ar[t, j] = x
    return {"ry": rw, "ar1": ar}

if __name__ == "__main__" and sys.argv[1] == "run":
    npath = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    F = FixedEstimator(); OBSN = F.obsn; base = F.base[OBSN]; raw = F.Ydf + base; raw_all, b_ = DE.load_obs("2006Q1", END); raw_full = (raw_all + b_)[OBSN]
    F.H = np.diag([DE.ME_SHARE.get(o, 0) * np.nanvar(F.Ydf[o].loc[:"2019Q4"]) for o in OBSN]) + 1e-8 * np.eye(len(OBSN))
    ssF = F.state_space(np.zeros(len(F.names))); dates = list(F.Ydf.index); rec, paths, info, survey = [], {}, {}, []
    ref = CLS(); ref.state_space(V7.starts(ref.names)[0][0] if NEW else np.array(json.load(open("ms_mode.json"))["theta"])); P0 = ref.P0   # çözüm iterasyonunun başlangıcı
    pick = min if len(sys.argv) > 3 and sys.argv[3] == "dusuk" else max   # "dusuk": duyarlılık için ikinci tepe
    for T in ORIGINS:
        fs = sorted(glob.glob(f"{MODE}_{T}_*.json"))
        md = pick((json.load(open(f)) for f in fs), key=lambda q: q["lp"]) if fs else json.load(open("ms_mode.json"))   # dosya yoksa: yalnız deneme
        E = CLS(end=T); E.P0 = P0; ss = E.state_space(np.array(md["theta"])); iT = dates.index(T); h = min(HMAX, len(dates) - 1 - iT)
        Yf = F.Ydf.values[iT + 1:iT + 1 + h]; hist = raw_full.loc[:T].values
        act = targets(raw_full.values[iT + 1:iT + 1 + h], hist); R = {}
        f1, pr = forecasts(E, ss, E.Y, Yf, npath); f2, _ = forecasts(F, ssF, F.Ydf.loc[:T].values, Yf, 1)
        for pre, ff, sets in (("", f1, f1), ("sabit|", f2, ("kosulsuz", "dis"))):
            for q in sets:
                mean, dr, w, ess = ff[q]; tm = targets(mean + base.values, hist); td = targets(dr + base.values, hist)
                R[pre + q] = {v: (tm[v], wq(td[v], w, [.05, .16, .84, .95]) if pre == "" else None) for v in LAB}; R[pre + q]["ess"] = ess
        for q, x in benchmarks(raw_full, T, h).items(): R[q] = {v: (y, None) for v, y in targets(x, hist).items()}
        dt = dict(zip(md["names"], md["theta"]))
        info[T] = dict(lp=[round(json.load(open(f))["lp"], 2) for f in fs], **{f"pA{a + 1}": round(float(sum(x for x, q in zip(pr, E.states) if q[0] == a)), 2) for a in range(1, max(q[0] for q in E.states) + 1)},
                       pB2=round(float(sum(x for x, q in zip(pr, E.states) if q[1] == 1)), 2),
                       ess={q: round(f1[q][3]) for q in f1}, param={q: round(dt[q], 2) for q in ("B2_thH", "off_pi", "off_i", "off_i2", "off_i3", "A2_phi_pi", "A3_phi_pi", "sd_tau1", "sd_tau2", "pA33") if q in dt})
        for q, r in R.items():
            for v in LAB:
                p, b = r[v]
                for t in range(h):
                    rec.append(dict(origin=T, hedef=dates[iT + 1 + t], h=t + 1, bilgi=q, degisken=v, tahmin=p[t], gerceklesen=act[v][t],
                                    **({} if b is None else dict(p05=b[0, t], p16=b[1, t], p84=b[2, t], p95=b[3, t]))))
        if h >= 4: survey.append(dict(origin=T, anket=float(ANN(raw_full.loc[T, "exp4"])), gerceklesen=float(act["enf_yillik"][3])))
        print(T, info[T], flush=True)
    D = pd.DataFrame(rec); D["hata"] = D.tahmin - D.gerceklesen; D.round(4).to_csv(f"forecast_paths{TAG}.csv", index=False)
    json.dump(dict(info=info, anket=survey), open(f"forecast_info{TAG}.json", "w"), indent=1, ensure_ascii=False)

if __name__ == "__main__" and sys.argv[1] in ("run", "report"):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"; BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    D = pd.read_csv(f"forecast_paths{TAG}.csv"); J = json.load(open(f"forecast_info{TAG}.json"))
    raw_all, b_ = DE.load_obs("2006Q1", END); rw = raw_all + b_; ds = list(rw.index)
    AC = {"enf_yillik": ANN(rw.pi.rolling(4).sum()), "faiz": 4 * rw.i, "gsyh_yillik": ANN(rw.dy.rolling(4).sum())}
    AC = {k: pd.Series(np.asarray(v), index=ds) for k, v in AC.items()}
    # --- hata ölçüleri: ufka göre KOKH (RMSE), ortalama hata, bant kapsama
    g = D.groupby(["degisken", "bilgi", "h"])
    M_ = pd.DataFrame({"n": g.size(), "rmse": g.hata.apply(lambda e: np.sqrt((e ** 2).mean())), "ort_hata": g.hata.mean(),
                       "kapsama68": g.apply(lambda d: ((d.gerceklesen >= d.p16) & (d.gerceklesen <= d.p84)).mean() if d.p16.notna().all() else np.nan),
                       "kapsama90": g.apply(lambda d: ((d.gerceklesen >= d.p05) & (d.gerceklesen <= d.p95)).mean() if d.p05.notna().all() else np.nan)})
    M_.round(3).to_csv(f"forecast_metrics{TAG}.csv")
    ORD = ["kosulsuz", "dis", "dis_faiz", "dis_faiz_ps", "dis_faiz_kur", "sabit|kosulsuz", "sabit|dis", "ry", "ar1"]
    for v in LAB: print("\n" + LAB[v]); print(M_.rmse.loc[v].unstack().loc[ORD, [1, 2, 4, 6, 8]].rename(index=SLAB).round(2).to_string())
    print("\nOrtalama hata (tahmin − gerçekleşen)"); print(M_.ort_hata.unstack().loc[(slice(None), ["kosulsuz", "dis", "dis_faiz_kur"]), [1, 4, 8]].round(2).to_string())
    print("\nKapsama"); print(M_[["kapsama68", "kapsama90"]].loc[(slice(None), ["kosulsuz", "dis"]), :].groupby(level=[0, 1]).mean().round(2).to_string())
    print("\nAnket", pd.DataFrame(J["anket"]).round(1).to_string())
    KV = ["enf_yillik", "faiz", "reel_kur", "gsyh_yillik"]; i0 = ds.index("2022Q4")
    tick = lambda ax: (ax.set_xticks([ds.index(q) for q in ds[i0:] if q.endswith("Q1")]), ax.set_xticklabels([q[:4] + "Ç1" for q in ds[i0:] if q.endswith("Q1")]))
    def actual(ax, v, o0):
        s = AC[v] if v in AC else pd.Series(ANN(-rw.dq.cumsum().values + rw.dq.cumsum()[o0]), index=ds)
        ax.plot(range(i0, len(ds)), s.values[i0:], color=INK, lw=2.4, label="Gerçekleşen", zorder=5)
    # 1) sabit başlangıç: 2023Ç4
    o0 = "2023Q4"; x0 = ds.index(o0); fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, v in zip(axes.flat, KV):
        actual(ax, v, o0); d = D[(D.origin == o0) & (D.degisken == v)]; st = AC[v][o0] if v in AC else 0.0
        for q, c, ls in (("kosulsuz", BLUE, "-"), ("dis", AQUA, "--"), ("dis_faiz", ORANGE, "-"), ("dis_faiz_kur", MUTED, "-")):
            if v == "faiz" and q.startswith("dis_faiz") or v == "reel_kur" and q == "dis_faiz_kur": continue
            e = d[d.bilgi == q].sort_values("h"); xx = x0 + np.r_[0, e.h]
            if q == "kosulsuz": ax.fill_between(xx, np.r_[st, e.p16], np.r_[st, e.p84], color=c, alpha=0.15, lw=0)
            ax.plot(xx, np.r_[st, e.tahmin], color=c, lw=1.8, ls=ls, label=SLAB[q])
        ax.axvline(x0, color=MUTED, lw=0.8, ls=":"); ax.set_title(LAB[v] if v != "reel_kur" else "TL reel değeri (2023Ç4'e göre, %)", loc="left", color=INK, fontsize=10); tick(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("2023Ç4'te yapılsaydı: 2024Ç1–2026Ç2 tahminleri (mavi alan: koşulsuz tahminin %68 bandı)", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"fc_1_sabit_baslangic{TAG}.png", dpi=150); plt.close(fig)
    # 2) her çeyrek yenilenen tahminler, yalnız dış dünya biliniyor
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6)); cm = plt.get_cmap("Blues")
    for ax, v in zip(axes.flat, KV):
        actual(ax, v, o0)
        lev = pd.Series(ANN(-rw.dq.cumsum().values + rw.dq.cumsum()[o0]), index=ds)
        for j, o in enumerate(ORIGINS):
            e = D[(D.origin == o) & (D.degisken == v) & (D.bilgi == "dis")].sort_values("h"); st = AC[v][o] if v in AC else lev[o]
            y = e.tahmin.values if v in AC else (100 + st) * (1 + e.tahmin.values / 100) - 100
            ax.plot(ds.index(o) + np.r_[0, e.h], np.r_[st, y], color=cm(0.35 + 0.055 * j), lw=1.5, marker="o", ms=2.5, label="Her çeyrekte yapılan tahmin" if j == 5 else None)
        ax.set_title(LAB[v] if v != "reel_kur" else "TL reel değeri (2023Ç4'e göre, %)", loc="left", color=INK, fontsize=10); tick(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Her çeyrek yeniden tahmin: yalnızca dış dünya (Brent, AB-4 göstergesi) bilinseydi", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(f"fc_2_her_ceyrek_dis_dunya{TAG}.png", dpi=150); plt.close(fig)
    # 3) ufka göre KOKH
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, v in zip(axes.flat, KV):
        for q, c, ls in (("kosulsuz", BLUE, "-"), ("dis", AQUA, "--"), ("dis_faiz_kur", ORANGE, "-"), ("sabit|kosulsuz", "#8b5cc7", "-"), ("ry", MUTED, "-"), ("ar1", MUTED, ":")):
            if v in ("faiz", "reel_kur") and q == "dis_faiz_kur": continue
            r_ = M_.rmse.loc[v, q]; r_ = r_[r_.index <= 8]; ax.plot(r_.index, r_.values, color=c, ls=ls, lw=1.8, label=SLAB[q])
        ax.set_title(LAB[v], loc="left", color=INK, fontsize=10); ax.set_xlabel("Ufuk (çeyrek)"); ax.set_ylim(0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Tahmin hatasının büyüklüğü (hata karelerinin ortalamasının karekökü, puan; düşük olan iyidir)", x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.96)); fig.savefig(f"fc_3_hata_ufuk{TAG}.png", dpi=150); plt.close(fig)

if __name__ == "__main__" and sys.argv[1] == "compare":
    # v6 (iki politika rejimi, sabit rejim ortalamaları) ile v7'nin (üç politika rejimi, zamanla değişen eğilim) karşılaştırması
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"; BLUE, ORANGE = "#2a78d6", "#eb6834"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})
    O, N_ = pd.read_csv("forecast_paths.csv"), pd.read_csv("forecast_paths_v7.csv"); KV = ["enf_yillik", "faiz", "reel_kur", "gsyh_yillik"]
    rm = lambda D: D.groupby(["degisken", "bilgi", "h"]).hata.apply(lambda e: np.sqrt((e ** 2).mean()))
    a, b = rm(O), rm(N_); rows = []
    for v in KV:
        for q in ("kosulsuz", "dis", "dis_faiz", "dis_faiz_ps", "dis_faiz_kur"):
            for h in (1, 2, 4, 8): rows.append(dict(degisken=v, bilgi=q, h=h, v6=a[v, q, h], v7=b[v, q, h], ar1=a[v, "ar1", h], ry=a[v, "ry", h]))
    pd.DataFrame(rows).round(2).to_csv("forecast_compare.csv", index=False); print(pd.DataFrame(rows).round(1).to_string())
    raw_all, b_ = DE.load_obs("2006Q1", END); rw = raw_all + b_; ds = list(rw.index); i0 = ds.index("2022Q4"); o0 = "2023Q4"; x0 = ds.index(o0)
    AC = {"enf_yillik": ANN(rw.pi.rolling(4).sum()), "faiz": 4 * rw.i, "gsyh_yillik": ANN(rw.dy.rolling(4).sum()), "reel_kur": ANN(-rw.dq.cumsum() + rw.dq.cumsum()[o0])}
    fig, axes = plt.subplots(3, 4, figsize=(15, 9.6))
    for j, v in enumerate(KV):
        s = np.asarray(AC[v]); ttl = LAB[v] if v != "reel_kur" else "TL reel değeri (2023Ç4 = 0, %)"
        for i, (D, c, nm) in enumerate(((O, ORANGE, "Eski (v6)"), (N_, BLUE, "Yeni (v7)"))):
            ax = axes[i, j]; ax.plot(range(i0, len(ds)), s[i0:], color=INK, lw=2.4, zorder=5, label="Gerçekleşen")
            for k, o in enumerate(ORIGINS):
                e = D[(D.origin == o) & (D.degisken == v) & (D.bilgi == "dis")].sort_values("h"); st = s[ds.index(o)]
                y = e.tahmin.values if v != "reel_kur" else (100 + st) * (1 + e.tahmin.values / 100) - 100
                ax.plot(ds.index(o) + np.r_[0, e.h], np.r_[st, y], color=c, alpha=0.35 + 0.06 * k, lw=1.4, label=f"{nm}: her çeyrek yenilenen tahmin" if k == 9 else None)
            ax.set_xticks([ds.index(q) for q in ds[i0:] if q.endswith("Q1")]); ax.set_xticklabels([q[:4] for q in ds[i0:] if q.endswith("Q1")])
            ax.set_title(f"{nm}: {ttl}", loc="left", fontsize=9, color=INK)
        lo = min(axes[0, j].get_ylim()[0], axes[1, j].get_ylim()[0]); hi = max(axes[0, j].get_ylim()[1], axes[1, j].get_ylim()[1])
        for i in (0, 1): axes[i, j].set_ylim(lo, hi)
        ax = axes[2, j]
        for x, c, ls, nm in ((a[v, "dis"], ORANGE, "-", "Eski (v6)"), (b[v, "dis"], BLUE, "-", "Yeni (v7)"), (a[v, "ar1"], MUTED, ":", "AR(1)"), (a[v, "ry"], MUTED, "-", "Rastgele yürüyüş")):
            x = x[x.index <= 8]; ax.plot(x.index, x.values, color=c, ls=ls, lw=1.8, label=nm)
        if v == "enf_yillik":
            q = pd.DataFrame(json.load(open("forecast_info.json"))["anket"]); ax.plot([4], [np.sqrt(((q.anket - q.gerceklesen) ** 2).mean())], "D", color=INK, ms=6, label="Piyasa anketi (12 ay)")
        ax.set_ylim(0); ax.set_xlabel("Ufuk (çeyrek)"); ax.set_title("Hata büyüklüğü (KOKH, puan)", loc="left", fontsize=9, color=INK)
    hs = axes[2, 0].get_legend_handles_labels(); g0 = axes[0, 0].get_legend_handles_labels()
    fig.legend([g0[0][0], *hs[0]], [g0[1][0], *hs[1]], loc="lower center", ncol=6, frameon=False, labelcolor=INK2)
    fig.suptitle("Eski ve yeni model: yalnızca dış dünya bilinirken her çeyrek yapılan tahminler", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 0.97)); fig.savefig("fc_4_eski_yeni.png", dpi=150); plt.close(fig)
