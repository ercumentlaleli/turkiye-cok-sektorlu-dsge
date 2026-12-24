"""Rejim değişkenli model (msdsge.py) tahmini: python step_ms.py mode | pilot <tohum> <çekiliş> | cov | chain <tohum> <çekiliş> [ölçek] | cont <tohum> <ek çekiliş> [ölçek]"""
import os; from pathlib import Path; os.chdir(Path(__file__).resolve().parent)   # göreli yollar model/ klasörüne göredir
import sys, json, time
import numpy as np
import msdsge as MS
E = MS.MSEstimator()
stage = sys.argv[1]

if stage == "mode":   # önceki mod ve posterior ortalamasından (ve başlangıç değerlerinden) BFGS; ayrı tepeler "starts" listesine yazılır
    m0 = json.load(open("ms_mode.json")); assert m0["names"] == E.names; cov = np.load("ms_cov.npy"); sd = np.sqrt(np.diag(cov)); peaks = []
    x0s = m0.get("starts", [m0["theta"]]) + [np.load("ms_draws.npy").reshape(-1, len(E.names)).mean(0)]
    if len(sys.argv) > 2: x0s = [x0s[int(sys.argv[2])]]   # python step_ms.py mode <başlangıç no>: tek başlangıç (paralel çalıştırmak için)
    for x, lp in sorted((E.find_mode_bfgs(x, cov) for x in x0s), key=lambda r: -r[1]):
        print("tepe", round(lp, 3), flush=True)
        if all(np.max(np.abs(x - q[0]) / sd) > 0.5 for q in peaks): peaks.append((x, lp))
    best, lp = peaks[0]
    out = f"ms_mode_start{sys.argv[2]}.json" if len(sys.argv) > 2 else "ms_mode.json"
    json.dump(dict(names=E.names, theta=list(best), lp=lp, starts=[list(q[0]) for q in peaks], starts_lp=[q[1] for q in peaks]), open(out, "w"))
    for n_, v in zip(E.names, best): print(f"{n_:12s} {v:9.3f}")
elif stage == "pilot":   # python step_ms.py pilot <tohum> <çekiliş>
    seed = int(sys.argv[2]); m = json.load(open("ms_mode.json")); st = m.get("starts", [m["theta"]])
    np.save(f"ms_pilot{seed}.npy", E.pilot(np.array(st[(seed - 1) % len(st)]), np.load("ms_cov.npy"), int(sys.argv[3]), seed))
elif stage == "cov":
    import glob
    np.save("ms_cov.npy", np.cov(np.vstack([(lambda d: d[len(d) // 2:])(np.load(f)) for f in sorted(glob.glob("ms_pilot*.npy"))]).T))
elif stage == "chain":
    seed, nd = int(sys.argv[2]), int(sys.argv[3]); scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.42
    m = json.load(open("ms_mode.json")); cov = np.load("ms_cov.npy"); st = m.get("starts", [m["theta"]]); c0 = np.array(st[(seed - 1) % len(st)])
    rng = np.random.default_rng(seed); Lc = np.linalg.cholesky(cov)
    x = c0 + 0.5 * Lc @ rng.standard_normal(len(c0)); lpx = E.logpost(x)
    if not np.isfinite(lpx): x = c0; lpx = E.logpost(x)
    draws = np.zeros((nd, len(x))); acc = 0; t0 = time.time()
    for it in range(nd):
        y = x + scale * Lc @ rng.standard_normal(len(x)); lpy = E.logpost(y)
        if np.log(rng.uniform()) < lpy - lpx: x, lpx = y, lpy; acc += 1
        draws[it] = x
        if (it + 1) % 1000 == 0:
            print(f"ms_chain{seed} {it+1} acc={acc/(it+1):.3f} lp={lpx:.1f} t={time.time()-t0:.0f}s", flush=True)
            np.save(f"ms_chain{seed}.npy", draws[:it + 1])
    np.save(f"ms_chain{seed}.npy", draws)
elif stage == "cont":   # mevcut zinciri son çekilişten sürdür (modlar arası yavaş geçiş için)
    seed, nd = int(sys.argv[2]), int(sys.argv[3])
    cov = np.load("ms_cov.npy"); Lc = np.linalg.cholesky(cov)
    old = np.load(f"ms_chain{seed}.npy"); n0 = len(old)
    rng = np.random.default_rng(1000 + seed + n0)
    x = old[-1].copy(); lpx = E.logpost(x)
    draws = np.vstack([old, np.zeros((nd, len(x)))]); acc = 0; t0 = time.time(); scale = float(sys.argv[4]) if len(sys.argv) > 4 else 0.42
    for it in range(nd):
        y = x + scale * Lc @ rng.standard_normal(len(x)); lpy = E.logpost(y)
        if np.log(rng.uniform()) < lpy - lpx: x, lpx = y, lpy; acc += 1
        draws[n0 + it] = x
        if (it + 1) % 1000 == 0:
            print(f"ms_chain{seed} {n0+it+1} acc={acc/(it+1):.3f} lp={lpx:.1f} t={time.time()-t0:.0f}s", flush=True)
            np.save(f"ms_chain{seed}.npy", draws[:n0 + it + 1])
    np.save(f"ms_chain{seed}.npy", draws)
