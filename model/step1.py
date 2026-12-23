import os; from pathlib import Path; os.chdir(Path(__file__).resolve().parent)   # göreli yollar model/ klasörüne göredir
import sys, json, numpy as np
from dsge_est import *
E = Estimator("2006Q1", "2019Q4")
stage = sys.argv[1]
if stage == "mode":
    # python step1.py mode: önceki mod(lar), posterior ortalaması ve iki rastgele posterior çekilişinden BFGS; en yüksek tepe ana moddur.
    # Bulunan tüm ayrı tepeler s1_mode.json içindeki "starts" listesine yazılır (zincirler bunlardan başlatılır).
    cov = np.load("s1_cov.npy"); X = np.load("s1_draws.npy"); m = json.load(open("s1_mode.json")); rng = np.random.default_rng(101)
    assert m["names"] == E.names, "Parametre listesi değişti: başlangıç dosyaları uyumsuz"
    x0s = m.get("starts", [m["theta"]]) + [X.mean(0)] + list(X[rng.choice(len(X), 2, replace=False)])
    found = sorted((E.find_mode_bfgs(x, cov) for x in x0s), key=lambda r: -r[1]); sd = np.sqrt(np.diag(cov)); peaks = []
    for x, lp in found:
        print("tepe", round(lp, 3), flush=True)
        if all(np.max(np.abs(x - q[0]) / sd) > 0.5 for q in peaks): peaks.append((x, lp))
    json.dump(dict(names=E.names, theta=list(peaks[0][0]), lp=peaks[0][1], starts=[list(q[0]) for q in peaks],
                   starts_lp=[q[1] for q in peaks]), open("s1_mode.json", "w"))
    for n_, v in zip(E.names, peaks[0][0]): print(f"{n_:10s} {v:9.3f}")
elif stage == "pilot":   # python step1.py pilot <tohum> <çekiliş>: öneri kovaryansı için uyarlamalı zincir
    seed, nd = int(sys.argv[2]), int(sys.argv[3]); X = np.load("s1_draws.npy")
    np.save(f"s1_pilot{seed}.npy", E.pilot(X[np.random.default_rng(100 + seed).integers(len(X))], np.load("s1_cov.npy"), nd, seed))
elif stage == "cov":     # pilotların ikinci yarılarından birleşik öneri kovaryansı -> s1_cov.npy
    import glob
    np.save("s1_cov.npy", np.cov(np.vstack([(lambda d: d[len(d) // 2:])(np.load(f)) for f in sorted(glob.glob("s1_pilot*.npy"))]).T))
elif stage == "chain":   # zincirler sırayla farklı tepelerden başlar; böylece R-hat tepeler arası geçişi de sınar
    seed, nd = int(sys.argv[2]), int(sys.argv[3]); scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.24
    m = json.load(open("s1_mode.json")); cov = np.load("s1_cov.npy"); st = m.get("starts", [m["theta"]]); c0 = np.array(st[(seed - 1) % len(st)])
    x0 = c0 + 0.3 * np.linalg.cholesky(cov) @ np.random.default_rng(seed + 10).standard_normal(len(c0))
    if not np.isfinite(E.logpost(x0)): x0 = c0
    E.rwmh(x0, cov, nd, scale, seed, f"s1_chain{seed}.npy")
elif stage == "cont":   # mevcut zinciri son çekilişten sürdür (kesinti sonrası): python step1.py cont <tohum> <toplam çekiliş>
    seed, ntot = int(sys.argv[2]), int(sys.argv[3])
    cov = np.load("s1_cov.npy"); old = np.load(f"s1_chain{seed}.npy"); n0 = len(old)
    rest = E.rwmh(old[-1], cov, ntot - n0, float(sys.argv[4]) if len(sys.argv) > 4 else 0.24, 1000 + seed + n0, f"s1_cont{seed}.npy")
    np.save(f"s1_chain{seed}.npy", np.vstack([old, rest]))
