"""
v7: v6 rejim değişkenli modelin tahmin performansı için genişletilmiş biçimi.
  1) Para politikasında üç rejim: 1 sistematik, 2 gevşek, 3 sıkı. 2. ve 3. rejimlerin kural katsayıları (φπ, ρi, σm) ve faiz düzeyi
     (off_i2, off_i3: faizin eğilim enflasyonuna göre ortalama sapması) ayrı tahmin edilir. Rejimden çıkışta diğer iki rejim eşit olasılıklıdır.
  2) Yüksek enflasyon rejimindeki sabit nominal ortalamalar yerine zamanla değişen eğilim enflasyonu τ_t (Cogley-Sbordone 2008,
     Del Negro-Schorfheide 2013 çizgisinde): τ_t = ρ_τ τ_{t-1} + σ_τ(b) ε_t; π, i ve ücret gözlenenlerine 1, 12 aylık anket beklentisine 4
     katsayıyla girer. Model değişkenleri eğilimden sapmadır (nominal homojenlik). Eğilim oynaklığı fiyatlama rejimine bağlıdır.
"""
import numpy as np, json
import msdsge as MS

RHO_TAU = 0.995   # kalibre: fiilen birim köke yakın; başlangıç kovaryansı tanımlı kalsın diye 1'in altında
LOAD = {"pi": 1.0, "i": 1.0, "dw": 1.0, "exp4": 4.0}

def priors_v7(obsn=()):
    keep = {q[0]: q for q in MS.default_ms_priors(obsn)}
    new = [("A3_phi_pi", 1.3, "gamma", 1.5, 0.4), ("A3_rho_i", 0.7, "beta", 0.75, 0.1), ("A3_sd_m", 1.0, "invg", 0.5, 4.0),
           # işaretler rejimleri adlandırır (gevşek < 0 < sıkı); büyüklükler geniş ve simetriktir
           ("off_i2", -3.0, "normal", -3.0, 3.0), ("off_i3", 3.0, "normal", 3.0, 3.0), ("pA33", 0.9, "beta", 0.85, 0.1),
           ("sd_tau1", 0.1, "invg", 0.1, 4.0), ("sd_tau2", 0.7, "invg", 0.5, 4.0)]
    return [q for k, q in keep.items() if k not in ("off_pi", "off_i", "off_exp4", "off_dw")] + new

class MS7Estimator(MS.MSEstimator):
    states = [(a, b) for a in (0, 1, 2) for b in (0, 1)]
    default_priors = staticmethod(priors_v7)

    def regime_params(self, th):
        d = dict(zip(self.names, th)); plist = []
        for a, b in self.states:
            p = dict(self.p1)
            for k in ("sd_a", "sd_d", "sd_prem", "sd_oil", "sd_ystar", "sd_rstar", "sd_mu", "sd_nw"): p[k] = d[k]
            if a == 1:
                for k in MS.REG_A: p[k] = d["A2_" + k]
            if a == 2:
                for k in ("phi_pi", "rho_i", "sd_m"): p[k] = d["A3_" + k]
            if b == 1:
                for k in MS.REG_B: p[k] = d["B2_" + k]
            plist.append(p)
        s1, s2, s3 = d["pA11"], d["pA22"], d["pA33"]
        PA = np.array([[s1, (1 - s1) / 2, (1 - s1) / 2], [(1 - s2) / 2, s2, (1 - s2) / 2], [(1 - s3) / 2, (1 - s3) / 2, s3]])
        PB = np.array([[d["pB11"], 1 - d["pB11"]], [1 - d["pB22"], d["pB22"]]])
        return plist, np.kron(PA, PB), d

    def obs_const(self, d, a, b):
        c = np.zeros(len(self.obsn))
        if b == 1: c[self.obsn.index("spread")] = d["off_spread"]
        if a > 0: c[self.obsn.index("i")] = d[f"off_i{a + 1}"]
        return c

    def extend(self, T, R, Z, d, a, b):
        n, k = R.shape; T2 = np.zeros((n + 1, n + 1)); T2[:n, :n] = T; T2[n, n] = RHO_TAU
        R2 = np.zeros((n + 1, k + 1)); R2[:n, :k] = R; R2[n, k] = d["sd_tau2" if b else "sd_tau1"]
        return T2, R2, np.column_stack([Z, [LOAD.get(o, 0.0) for o in self.obsn]])

def starts(names):
    """Mod aramasının iki başlangıcı (v6 tepeleri: düşük ve orta fiyat katılığı) ve öneri kovaryansı."""
    m = json.load(open("ms_mode.json")); C6 = np.load("ms_cov.npy"); pr = {q[0]: q for q in priors_v7(("dw",))}; X = []
    for th in m["starts"][:2]:
        d6 = dict(zip(m["names"], th)); X.append(np.array([d6.get(n, pr[n][1]) for n in names]))
    sd = {"A3_phi_pi": .3, "A3_rho_i": .08, "A3_sd_m": .5, "off_i2": .8, "off_i3": .8, "pA33": .05, "sd_tau1": .03, "sd_tau2": .2}
    C = np.zeros((len(names),) * 2)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a in m["names"] and b in m["names"]: C[i, j] = C6[m["names"].index(a), m["names"].index(b)]
        if a in sd: C[i, i] = sd[a] ** 2
    return X, C
