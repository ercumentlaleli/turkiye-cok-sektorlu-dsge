"""
Rejim değişkenli (Markov-switching) DSGE: 2006–2026 birlikte tahmin.

Rejimler iki bağımsız Markov zincirinden oluşur:
  A: para politikası rejimi    (1 = aktif, 2 = pasif)        -> phi_pi, phi_dy, rho_i, phi_e, sd_m
  B: fiyatlama ortamı           (1 = normal, 2 = yüksek enfl.) -> thH, dH, sd_cp ve nominal gözlenenlerin ortalaması
Birleşik durum s = (a, b), S = 4; geçiş matrisi Pi = kron(PA, PB).

Çözüm: Farmer, Waggoner ve Zha (2011) minimum durum değişkenli çözümü; rejime bağlı
  A0(s)·Σ_j Pi[s,j]·P_j·P_s + A1(s)·P_s + A2(s) = 0  ->  P_s  (fonksiyonel iterasyon)
  Q_s = -(A0(s)·Σ_j Pi[s,j]·P_j + A1(s))^{-1} B(s)
Ajanlar rejim değişimini beklentilerine yansıttığından pasif rejimde phi_pi < 1 olsa da çözüm tekil olabilir.
Olabilirlik: Kim (1994) filtresi (rejim olasılıkları Hamilton filtresiyle; durumlar her adımda birleştirilir).
"""
from pathlib import Path
MODEL_DIR = Path(__file__).resolve().parent
import sys, json, time
import numpy as np, pandas as pd, scipy.linalg as la
sys.path.insert(0, str(MODEL_DIR))
import dsge_est as DE
from dsge_est import logprior_one

M = DE.M; VARS, SHOCKS, IX, N = DE.VARS, DE.SHOCKS, DE.IX, DE.N
SX = {s: k for k, s in enumerate(SHOCKS)}
REG_A = ["phi_pi", "phi_dy", "rho_i", "phi_e", "sd_m"]
REG_B = ["thH", "dH", "sd_cp"]
NOMINAL = ["pi", "i", "exp4", "spread", "dw"]      # rejim B'ye göre ortalaması değişen gözlenenler
STATES = [(a, b) for a in (0, 1) for b in (0, 1)]
S = len(STATES)

def solve_ms(plist, Pi, tol=1e-9, maxit=4000, P0=None):
    """plist: S rejimin parametre sözlükleri; Pi: SxS geçiş matrisi. Döner: [(P_s, Q_s)] veya None."""
    S = len(plist); mats = [M.build(p) for p in plist]
    A0, A1, A2 = (np.stack([m[k] for m in mats]) for k in range(3))
    col = np.where(np.any(A2 != 0, axis=(0, 1)))[0]          # P'nin yalnızca gecikmesi modelde yer alan sütunları sıfırdan farklıdır
    P = np.zeros((S, N, N)) if P0 is None else np.stack(P0)
    def step(X):   # X: P'nin sıfırdan farklı sütunları (S, N, len(col))
        G = A1.copy(); G[:, :, col] += A0 @ np.tensordot(Pi, X, axes=1)
        return -np.linalg.solve(G, A2[:, :, col])
    # fonksiyonel iterasyon, Anderson hızlandırmasıyla (aynı sabit nokta; son adım her zaman düz iterasyondur)
    X = P[:, :, col]; dF, dG = [], []; fo = go = None
    for it in range(maxit):
        try: Xn = step(X)
        except np.linalg.LinAlgError: return None
        f = (Xn - X).ravel(); g = Xn.ravel(); diff = np.max(np.abs(f))
        if not np.isfinite(diff) or diff > 1e6: return None
        if diff < tol: X = Xn; break
        if fo is not None: dF.append(f - fo); dG.append(g - go); dF, dG = dF[-8:], dG[-8:]
        fo, go = f, g
        if dF and it >= 5 and diff < 0.1:
            Fm = np.array(dF); A = Fm @ Fm.T
            gam = np.linalg.lstsq(A + 1e-14 * np.trace(A) * np.eye(len(A)), Fm @ f, rcond=None)[0]
            g = g - gam @ np.array(dG)
        X = g.reshape(Xn.shape)
    else:
        return None
    P = np.zeros((S, N, N)); P[:, :, col] = X
    out = []
    for s in range(S):
        A0, A1, A2, B = mats[s]
        EP = sum(Pi[s, j] * P[j] for j in range(S))
        out.append((P[s], -np.linalg.solve(A0 @ EP + A1, B)))
    if max(np.max(np.abs(np.linalg.eigvals(o[0]))) for o in out) > 1.5: return None   # patlayan çözüm
    return out

def expected_inflation(P, Pi, h=4):
    """Her rejim s için E[Σ_{j=1..h} π_{t+j} | z_t, s_t=s] satırı; gelecekteki rejim geçişlerini hesaba katar:
    m_0 = e_π,  m_j(s) = Σ_r Pi[s,r]·m_{j-1}(r)·P_r."""
    S = len(Pi); m = [np.eye(N)[IX["pi"]] for _ in range(S)]; tot = [np.zeros(N) for _ in range(S)]
    for _ in range(h):
        mP = [m[r] @ P[r] for r in range(S)]
        m = [sum(Pi[s, r] * mP[r] for r in range(S)) for s in range(S)]
        tot = [tot[s] + m[s] for s in range(S)]
    return tot

def kim_filter(Ts, Rs, Zs, cs, H, Pi, Y, p0=None, return_state=False):
    """Ts, Rs, Zs, cs: rejime göre durum geçiş/şok/gözlem matrisleri ve gözlem sabitleri. Döner: log-olabilirlik, düzleştirilmemiş rejim olasılıkları."""
    n = Ts[0].shape[0]; T_ = len(Y); S = len(Ts)
    # başlangıç: rejim 1'in koşulsuz dağılımı
    pr = np.full(S, 1.0 / S) if p0 is None else p0.copy()
    a = [np.zeros(n) for _ in range(S)]
    Pm = [la.solve_discrete_lyapunov(Ts[0], Rs[0] @ Rs[0].T) for _ in range(S)]
    ll = 0.0; filt = np.zeros((T_, S))
    # toplu (batch) hesap: ilk boyut önceki rejim i, ikinci boyut şimdiki rejim j
    T = np.stack(Ts); K_ = np.where(np.any(T != 0, axis=(0, 1)))[0]; Tk = T[:, :, K_]; Tkt = Tk.transpose(0, 2, 1); RR = np.stack([R @ R.T for R in Rs]); Z = np.stack(Zs); c = np.stack(cs)
    a = np.stack(a); Pm = np.stack(Pm)
    for t in range(T_):
        ok = ~np.isnan(Y[t]); m = int(ok.sum())
        ap = np.einsum("jkl,il->ijk", T, a)
        Pp = (Tk[None] @ Pm[:, None][..., K_[:, None], K_]) @ Tkt[None] + RR[None]
        if m:
            Zt = Z[:, ok]; PZ = Pp @ Zt.transpose(0, 2, 1)[None]                      # (i,j,n,m)
            v = Y[t, ok] - c[None][:, :, ok] - np.einsum("jkl,ijl->ijk", Zt, ap)
            F = Zt[None] @ PZ + H[np.ix_(ok, ok)]
            try: Lc = np.linalg.cholesky(F)
            except np.linalg.LinAlgError: return -np.inf, None
            Li = np.linalg.solve(Lc, np.concatenate([PZ.transpose(0, 1, 3, 2), v[..., None]], axis=-1))
            W, u = Li[..., :-1], Li[..., -1]                                          # W = L^{-1} Z P,  u = L^{-1} v
            a_new = ap + np.einsum("ijmn,ijm->ijn", W, u); P_new = Pp - W.transpose(0, 1, 3, 2) @ W
            lg = -0.5 * (m * np.log(2 * np.pi) + (u ** 2).sum(-1)) - np.log(np.diagonal(Lc, axis1=-2, axis2=-1)).sum(-1)
        else:
            a_new, P_new, lg = ap, Pp, np.zeros((S, S))
        mx = lg.max(); joint = (pr[:, None] * Pi) * np.exp(lg - mx)                   # log-toplam-üs: taşma/sıfırlanma önlenir
        tot = joint.sum()
        if not np.isfinite(tot) or tot <= 0: return -np.inf, None
        ll += np.log(tot) + mx; joint /= tot
        pr = joint.sum(0); filt[t] = pr
        w = joint / np.maximum(pr, 1e-300)                                            # Kim birleştirmesi
        a = np.einsum("ij,ijn->jn", w, a_new); d = a_new - a[None]
        dt = d.transpose(1, 2, 0)                                                     # (j,n,i)
        Pm = (w[..., None, None] * P_new).sum(0) + (dt * w.T[:, None, :]) @ dt.transpose(0, 2, 1)
    return (ll, filt, a, Pm) if return_state else (ll, filt)   # a, Pm: son çeyrekte rejime göre durum ortalaması ve kovaryansı


# ------------------------------------------------------------------ tahmin
BASE_FIX = None
def load_data(start="2006Q1", end="2026Q2"):
    obs, _ = DE.load_obs(start, end)          # tüm örneklem ortalamasından arındırılmış
    raw = obs + _                              # ham seriler
    base = raw.loc["2006Q1":"2019Q4"].mean()   # normal rejim ortalamaları (2006–19)
    Y = raw - base                             # nominal gözlenenlerin rejim B=2 kayması ayrıca tahmin edilir
    Y.loc["2020Q2":"2020Q4"] = np.nan          # salgın çeyrekleri
    return Y, base

def default_ms_priors(obsn=()):
    extra = [("off_dw", 5.0, "normal", 5.0, 5.0)] if "dw" in obsn else []   # v6: nominal ücret büyümesinin rejim kayması
    return extra + [  # (isim, başlangıç, tip, ort, sd)
        ("A2_phi_pi", 0.8, "gamma", 1.0, 0.4), ("A2_phi_dy", 0.2, "gamma", 0.25, 0.1), ("A2_rho_i", 0.7, "beta", 0.75, 0.1),
        ("A2_phi_e", 0.08, "gamma", 0.1, 0.05), ("A2_sd_m", 1.0, "invg", 0.5, 4.0),
        ("B2_thH", 0.5, "beta", 0.6, 0.15), ("B2_dH", 0.4, "beta", 0.5, 0.15), ("B2_sd_cp", 2.0, "invg", 1.0, 4.0),
        ("off_pi", 6.0, "normal", 5.0, 5.0), ("off_i", 5.0, "normal", 5.0, 5.0), ("off_exp4", 20.0, "normal", 20.0, 15.0),
        ("off_spread", 2.0, "normal", 2.0, 3.0),
        ("pA11", 0.95, "beta", 0.95, 0.03), ("pA22", 0.85, "beta", 0.85, 0.1),
        ("pB11", 0.95, "beta", 0.95, 0.03), ("pB22", 0.85, "beta", 0.85, 0.1),
        ("sd_a", 1.7, "invg", 0.5, 4.0), ("sd_d", 0.45, "invg", 0.5, 4.0), ("sd_prem", 0.35, "invg", 0.5, 4.0),
        ("sd_oil", 15.0, "invg", 5.0, 4.0), ("sd_ystar", 0.6, "invg", 0.5, 4.0), ("sd_rstar", 0.5, "invg", 0.5, 4.0),
        ("sd_mu", 1.4, "invg", 0.5, 4.0), ("sd_nw", 3.5, "invg", 0.5, 4.0)]

class MSEstimator:
    states = STATES                                    # (politika rejimi, fiyatlama rejimi) çiftleri
    default_priors = staticmethod(default_ms_priors)

    def __init__(self, start="2006Q1", end="2026Q2", priors=None):
        pm = pd.read_csv(MODEL_DIR / "s1_posterior_table.csv", index_col=0).post_mean.to_dict()
        self.p1 = dict(M.BASE); self.p1.update(pm)          # rejim (1,1): 2006–19 posterior ortalaması
        self.obs = [o for o in DE.OBS if o[0] not in DE.V6_OBS or self.p1.get(DE.V6_OBS[o[0]], 0)]   # açık blokların gözlenenleri
        self.obsn = [o[0] for o in self.obs]
        self.Ydf, self.base = load_data(start, end); self.Ydf = self.Ydf[self.obsn]; self.Y = self.Ydf.values
        self.priors = priors or self.default_priors(self.obsn); self.names = [q[0] for q in self.priors]
        v = np.nanvar(self.Y, axis=0)
        self.H = np.diag([DE.ME_SHARE.get(o, 0) * v[k] for k, o in enumerate(self.obsn)]) + 1e-8 * np.eye(len(self.obsn))
        self.P0 = None

    find_mode_bfgs = DE.Estimator.find_mode_bfgs   # aynı mod araması ve uyarlamalı pilot (yalnızca self.logpost kullanır)
    pilot = DE.Estimator.pilot

    def regime_params(self, th):
        d = dict(zip(self.names, th)); plist = []
        for (a, b) in STATES:
            p = dict(self.p1)
            for k in ("sd_a", "sd_d", "sd_prem", "sd_oil", "sd_ystar", "sd_rstar", "sd_mu", "sd_nw"): p[k] = d[k]
            if a == 1:
                for k in REG_A: p[k] = d["A2_" + k]
            if b == 1:
                for k in REG_B: p[k] = d["B2_" + k]
            plist.append(p)
        PA = np.array([[d["pA11"], 1 - d["pA11"]], [1 - d["pA22"], d["pA22"]]])
        PB = np.array([[d["pB11"], 1 - d["pB11"]], [1 - d["pB22"], d["pB22"]]])
        return plist, np.kron(PA, PB), d

    def logprior(self, th):
        lp = 0.0
        for x, (_, _, t, m, s) in zip(th, self.priors):
            lp += logprior_one(x, t, m, s)
            if not np.isfinite(lp): return -np.inf
        return lp

    def state_space(self, th):
        plist, Pi, d = self.regime_params(th)
        sol = solve_ms(plist, Pi, P0=self.P0)
        if sol is None: return None
        self.P0 = [s_[0] for s_ in sol]
        Ts, Rs, Zs, cs = [], [], [], []
        epi = expected_inflation([x[0] for x in sol], Pi)   # anket beklentisi çözümle aynı rejim geçişlerini kullanır
        Zf = [DE.obs_matrix(sol[s][0], plist[s], self.obs, epi4=epi[s]) for s in range(len(sol))]
        # durum vektörü [z_t; z_{t-1}(L)]: gözlem denklemlerinde gecikmesi kullanılan değişkenler (L) dışındaki gecikmeler atılır
        # ve z_t içinde ne geçişte ne gözlemde kullanılan değişkenler atılır (olabilirlik aynı)
        L = np.where(np.any([np.any(z[:, N:] != 0, axis=0) for z in Zf], axis=0))[0]; nL = len(L)
        U = np.where(np.any([np.any(z[:, :N] != 0, axis=0) for z in Zf] + [np.any(x[0] != 0, axis=0) for x in sol], axis=0)
                     | np.isin(np.arange(N), L))[0]; nU = len(U)
        for s, (a, b) in enumerate(self.states):
            P, Q = sol[s]; p = plist[s]
            sds = np.array([p["sd_" + x[2:]] for x in SHOCKS])
            T = np.zeros((nU + nL, nU + nL)); T[:nU, :nU] = P[np.ix_(U, U)]; T[nU + np.arange(nL), np.searchsorted(U, L)] = 1.0
            R = np.zeros((nU + nL, len(SHOCKS))); R[:nU] = (Q * sds)[U]
            Z = np.hstack([Zf[s][:, U], Zf[s][:, N + L]])
            T, R, Z = self.extend(T, R, Z, d, a, b)
            Ts.append(T); Rs.append(R); Zs.append(Z); cs.append(self.obs_const(d, a, b))
        return Ts, Rs, Zs, cs, Pi

    def obs_const(self, d, a, b):
        """Gözlem denklemi sabitleri: yüksek enflasyon rejiminde nominal gözlenenlerin ortalama kayması."""
        return np.array([d["off_" + o] if b == 1 and o in NOMINAL else 0.0 for o in self.obsn])

    def extend(self, T, R, Z, d, a, b): return T, R, Z   # alt sınıflar ek durum ekleyebilir (msdsge_v7.py: eğilim enflasyonu)

    def logpost(self, th):
        lp = self.logprior(th)
        if not np.isfinite(lp): return -np.inf
        ss = self.state_space(th)
        if ss is None: return -np.inf
        Ts, Rs, Zs, cs, Pi = ss
        ll, _ = kim_filter(Ts, Rs, Zs, cs, self.H, Pi, self.Y)
        return ll + lp if np.isfinite(ll) else -np.inf
