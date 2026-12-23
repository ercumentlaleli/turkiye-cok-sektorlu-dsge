"""Dönemsel karşılaştırma: 2023Ç3–2026Ç2 (ortodoks para politikası dönemi, 12 gözlem).
Politika kuralı, fiyat katılıkları/endeksleme ve şok varyansları yeniden tahmin edilir;
diğer yapısal parametreler 2006–2019 posterior ortalamasında sabit tutulur. Önseller 1. dönemle aynı."""
import os; from pathlib import Path; os.chdir(Path(__file__).resolve().parent)   # göreli yollar model/ klasörüne göredir
import sys, json, numpy as np, pandas as pd
from dsge_est import *
s1 = pd.read_csv("s1_posterior_table.csv", index_col=0)
FREE = ["thH", "thF", "dH", "dF", "rho_i", "phi_pi", "phi_dy", "phi_e",
        "sd_a", "sd_d", "sd_prem", "sd_oil", "sd_ystar", "sd_rstar", "sd_m", "sd_cp", "sd_mu", "sd_nw",
        # v6: makroihtiyati ve döviz müdahalesi tepkileri, ücret endekslemesi, güvenilirlik ve yeni şokların varyansları
        "phi_mc", "phi_fq", "iW", "om_x", "g_c",
        "sd_kb", "sd_csp", "sd_mpp", "sd_g", "sd_adm", "sd_fxi", "sd_dol", "sd_pb", "sd_mw"]
allp = {p[0]: p for p in default_priors()}
FREE = [k for k in FREE if k in allp]   # yalnızca açık blokların parametreleri
pri = [allp[k] for k in FREE]
fixed = {k: float(s1.post_mean[k]) for k in s1.index if k not in FREE}
E = Estimator(sys.argv[2] if len(sys.argv) > 2 else "2023Q3", "2026Q2", priors=pri, fixed=fixed,
              irf_weight=0)   # LP-IV hedefleri 2006–19 dönemine aittir; alt dönem tahmininde kullanılmaz
stage = sys.argv[1]
if stage == "mode":   # 2006–19 ortalamaları, önceki 2023–26 modu ve ortalamasından BFGS; ayrı tepeler "starts" listesine yazılır
    m0 = json.load(open("s2_mode.json")); assert m0["names"] == FREE; cov = np.load("s2_cov.npy"); sd = np.sqrt(np.diag(cov))
    x0s = [np.array([s1.post_mean[k] for k in FREE])] + m0.get("starts", [m0["theta"]]) + [np.load("s2_draws.npy").reshape(-1, len(FREE)).mean(0)]
    print("T=", len(E.Y)); print(E.means.round(2).to_dict()); peaks = []
    for x, lp in sorted((E.find_mode_bfgs(x, cov) for x in x0s), key=lambda r: -r[1]):
        print("tepe", round(lp, 3), flush=True)
        if all(np.max(np.abs(x - q[0]) / sd) > 0.5 for q in peaks): peaks.append((x, lp))
    best, lp = peaks[0]
    json.dump(dict(names=FREE, theta=list(best), lp=lp, starts=[list(q[0]) for q in peaks], starts_lp=[q[1] for q in peaks], fixed=fixed), open("s2_mode.json", "w"))
    for n_, v in zip(FREE, best): print(f"{n_:8s} {v:8.3f}  (2006-19: {s1.post_mean[n_]:.3f})")
elif stage == "pilot":   # python step2.py pilot 2023Q3 <tohum> <çekiliş>
    seed = int(sys.argv[3]); st = json.load(open("s2_mode.json"))["starts"]
    np.save(f"s2_pilot{seed}.npy", E.pilot(np.array(st[(seed - 1) % len(st)]), np.load("s2_cov.npy"), int(sys.argv[4]), seed))
elif stage == "cov":
    import glob
    np.save("s2_cov.npy", np.cov(np.vstack([(lambda d: d[len(d) // 2:])(np.load(f)) for f in sorted(glob.glob("s2_pilot*.npy"))]).T))
else:                    # python step2.py chain 2023Q3 <tohum> <çekiliş> [ölçek]
    seed = int(sys.argv[3]); m = json.load(open("s2_mode.json")); cov = np.load("s2_cov.npy"); st = m["starts"]; c0 = np.array(st[(seed - 1) % len(st)])
    x0 = c0 + 0.3 * np.linalg.cholesky(cov) @ np.random.default_rng(seed + 10).standard_normal(len(c0))
    if not np.isfinite(E.logpost(x0)): x0 = c0
    E.rwmh(x0, cov, int(sys.argv[4]) if len(sys.argv) > 4 else 200000, float(sys.argv[5]) if len(sys.argv) > 5 else 0.35, seed, f"s2_chain{seed}.npy")
