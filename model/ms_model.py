"""
Çok sektörlü, girdi-çıktı ağlı küçük açık ekonomi Yeni Keynesyen modeli (32 sektör)
Bouakez-Cardia-Ruge-Murcia (2014) / Pasten-Schoenle-Weber (2020) çizgisinde, Türkiye'ye uyarlanmış:
 - Sektörel Calvo (tahmin edilen θ_k) + ortak endeksleme
 - Sektör k nominal marjinal maliyeti: yurt içi girdiler (TÜİK 2023 G-Ç, w_d), ithal ara girdi (kur),
   ithal enerji (kur + Brent), katma değer (ücret); hepsi yerli fiyat düzeyine göre göreli
 - Makro blok: tahmin edilen genişletilmiş DSGE (Euler, ücret katılığı, ithal fiyat NKPC, UIP+risk primi,
   NFA, Taylor kuralı) — 2006–2019 posterior ortalamaları
 - Yerli enflasyon π_H = Σ ĉ_k π_k (ĉ: G-Ç hanehalkı yurt içi tüketim payları) -> makroya tam geri besleme
 - Sektörel üretim: G-Ç talep sistemi (ara talep + tüketim + ihracat + yatırım + diğer nihai talep), göreli fiyat esnekliği ε
 - v3: makro blokta yatırım, sermaye birikimi ve finansal hızlandırıcı (tr_dsge3); sektör katma değer maliyetinde
   sermaye kirası; sektörel üretimde yatırım talebi (G-Ç gayrisafi sabit sermaye oluşumu payları)
"""
from pathlib import Path
MODEL_DIR = Path(__file__).resolve().parent  # model/ klasörü
import numpy as np, json, pandas as pd, scipy.linalg as la

io = json.load(open(f"{MODEL_DIR}/data/io/io32.json"))
SECT = io["SECTORS"]; K = len(SECT)
W_D, W_M, W_ME, W_L = (np.array(io[k]) for k in ("w_d", "w_m", "w_me", "w_l"))
D_INT, S_C, S_X, S_I, S_G, S_O = (np.array(io[k]) for k in ("d_int", "s_c", "s_x", "s_i", "s_g", "s_o"))
C_DOM = np.array(io["c_dom"]); ALPHA_C = io["alpha_c"]; VA_W = np.array(io["va_w"])
# Enerji ağırlığı düzeltmesi: temel fiyatlı G-Ç tüketim payları (vergi/marj hariç) enerjinin TÜFE'deki ağırlığını
# düşük gösteriyor. D35 payı x2, yurt içi rafine ürün payı x10 -> doğrudan enerji ~%7 (+ ithal enerji ~%1).
# Bu kalibrasyonla Brent -> TÜFE geçişi tahmin edilen toplulaştırılmış modele yaklaşır.
_C_IO = C_DOM.copy()
C_DOM = C_DOM.copy(); C_DOM[SECT.index("D35")] *= 2.0; C_DOM[SECT.index("C19")] *= 10.0; C_DOM /= C_DOM.sum()
CALVO = pd.read_csv(f"{MODEL_DIR}/data/io/calvo_sector.csv", index_col=0).loc[SECT, "theta"].values

AGG = ["y", "c", "piH", "piF", "pi", "i", "q", "s", "psi", "de", "w", "nx", "nfa", "rr",
       "inv", "k", "l", "rk", "qk", "rke", "n", "spr", "bl", "xinv", "ss", "sp", "invu", "invc", "lc",
       "a", "d", "prem", "oil", "ystar", "rstar", "m", "cp", "mu"]
import tr_dsge3 as _M3
AGG = AGG + _M3.V6_VARS   # v6 blokları (tr_dsge3 ile ortak denklemler)
VARS = AGG + [f"pi_{k}" for k in SECT] + [f"r_{k}" for k in SECT] + [f"y_{k}" for k in SECT] + [f"u_{k}" for k in SECT]
SH_AGG = ["e_a", "e_d", "e_prem", "e_oil", "e_ystar", "e_rstar", "e_m", "e_cp", "e_mu", "e_nw"] + _M3.V6_SHOCKS
SHOCKS = SH_AGG + [f"e_u_{k}" for k in SECT]
IX = {v: i for i, v in enumerate(VARS)}; SX = {s: i for i, s in enumerate(SHOCKS)}
N = len(VARS)

def base_params():
    t = pd.read_csv(f"{MODEL_DIR}/s1_posterior_table.csv", index_col=0).post_mean.to_dict()
    import tr_dsge3
    p = dict(tr_dsge3.BASE)   # sabit (kalibre) parametreler ve v6 blok anahtarları
    p.update(dict(beta=0.985, phi=2.0, alpha=0.30, chi=0.01, eps=2.0, rho_u=0.5, sd_u=1.0, phi_y=0.0, phi_dy=0.0))
    p.update(t)
    return p

def build(p, theta=None, network=True):
    theta = CALVO if theta is None else np.asarray(theta)
    A0, A1, A2 = (np.zeros((N, N)) for _ in range(3)); B = np.zeros((N, len(SHOCKS))); row = [0]
    def eq(terms, shocks=None):
        r = row[0]
        for (v, lag), c in terms.items():
            {1: A0, 0: A1, -1: A2}[lag][r, IX[v]] += c
        for s_, c in (shocks or {}).items(): B[r, SX[s_]] += c
        row[0] += 1
    b, sg, h, ph, al, et = (p[k] for k in ("beta", "sigma", "h", "phi", "alpha", "eta"))
    ac = ALPHA_C
    lamF = (1 - p["thF"]) * (1 - b * p["thF"]) / p["thF"]
    V6 = _M3.v6_terms(p); omx = V6["om"]
    # --- makro blok (v6: Euler Ricardocu hanehalkı tüketimi co ile; ücret denklemi ve melez beklentiler tr_dsge3 ile ortak)
    eq({("co", 0): 1 + h, ("co", -1): -h, ("co", 1): -1, ("i", 0): (1 - h) / sg, ("prem", 0): p["zeta"] * (1 - h) / sg,
        ("pi", 1): -(1 - h) / sg, ("d", 0): -1, ("nfa", 0): -(1 - h) / sg * p.get("chi_c", 0.0)})
    _M3.wage_eq(eq, p, omx)
    eq(_M3.nkpc_expect({("piF", 0): 1 + b * p["dF"], ("piF", -1): -p["dF"], ("psi", 0): -lamF, ("oil", 0): -lamF * p["om_e"]},
                       "piF", b, omx))
    eq({("pi", 0): 1, ("piH", 0): -(1 - ac), ("piF", 0): -ac, ("adm", 0): -1})
    eq({("s", 0): 1, ("s", -1): -1, ("piF", 0): -1, ("piH", 0): 1})
    eq({("q", 0): 1, ("psi", 0): -1, ("s", 0): -(1 - ac), ("pw", 0): 1})
    eq({("psi", 0): 1, ("psi", -1): -1, ("de", 0): -1, ("piF", 0): 1})
    omq = p.get("om_q", 1.0)   # hibrit UIP (1 = tam ileriye dönük)
    T = {("q", 0): 1, ("q", 1): -omq, ("q", -1): -(1 - omq), ("i", 0): 1, ("pi", 1): -1, ("rstar", 0): -1, ("prem", 0): -1,
         ("nfa", 0): p["chi"]}
    for k_, v_ in V6["uip"].items(): T[k_] = T.get(k_, 0.0) + v_
    eq(T)
    iy, cy, vpi = _M3.shares(p); gy = V6["gy"]
    eq({("y", 0): 1, ("c", 0): -(1 - al) * cy, ("inv", 0): -(1 - al) * iy, ("g", 0): -(1 - al) * gy, ("ss", 0): -al * et * (2 - al),
        ("sp", 0): -al * et, ("ystar", 0): -al})
    # v4: ticaret hacmi göreli fiyatlara gecikmeli uyum gösterir (tr_dsge3'teki tt = (2-α)·ss + sp ile özdeş)
    rt = p.get("rho_tt", 0.0)
    eq({("ss", 0): 1, ("ss", -1): -rt, ("s", 0): -(1 - rt)})
    eq({("sp", 0): 1, ("sp", -1): -rt, ("psi", 0): -(1 - rt)})
    eq({("i", 0): 1, ("i", -1): -p["rho_i"], ("pi", 0): -(1 - p["rho_i"]) * p["phi_pi"],
        ("y", 0): -(1 - p["rho_i"]) * (p["phi_y"] + p.get("phi_dy", 0.0)), ("y", -1): (1 - p["rho_i"]) * p.get("phi_dy", 0.0),
        ("de", 0): -(1 - p["rho_i"]) * p["phi_e"], ("m", 0): -1})
    eq({("nx", 0): 1, ("y", 0): -1, ("c", 0): cy, ("inv", 0): iy, ("g", 0): gy, ("s", 0): al, ("psi", 0): al, ("oil", 0): al * p["om_e"]})
    eq({("nfa", 0): 1, ("nfa", -1): -1 / b, ("nx", 0): -1})
    eq({("rr", 0): 1, ("i", 0): -1, ("pi", 1): 1})
    # --- yatırım, sermaye ve finansal hızlandırıcı (tr_dsge3 ile aynı; yerli mal/TÜFE dönüşümünde αc)
    kp, dk, Sk, z, ge, KN = p["kap"], p["delk"], p["Sk"], p["zeta"], p["gam_e"], p["KN"]
    eq({("y", 0): 1, ("a", 0): -1, ("k", -1): -kp, ("l", 0): -(1 - kp)})
    eq({("rk", 0): 1, ("w", 0): -1, ("s", 0): -ac, ("pw", 0): -1, ("l", 0): -1, ("k", -1): 1})
    eq({("k", 0): 1, ("k", -1): -(1 - dk), ("inv", 0): -dk, ("mu", 0): -dk * (1 + b) * Sk})
    if p.get("lag_inv", 0):   # v4: yatırım bir çeyrek önceden planlanır
        eq({("xinv", 0): 1, ("xinv", -1): -1 / (1 + b), ("xinv", 1): -b / (1 + b),
            ("qk", 1): -1 / ((1 + b) * Sk), ("s", 1): (p["aI"] - al) / ((1 + b) * Sk), ("pw", 1): -1 / ((1 + b) * Sk), ("mu", 1): -1})
        eq({("invu", 0): 1, ("xinv", -1): -1})
    else:
        eq({("invu", 0): 1, ("invu", -1): -1 / (1 + b), ("invu", 1): -b / (1 + b),
            ("qk", 0): -1 / ((1 + b) * Sk), ("s", 0): (p["aI"] - al) / ((1 + b) * Sk), ("pw", 0): -1 / ((1 + b) * Sk), ("mu", 0): -1})
        eq({("xinv", 0): 1, ("invu", 1): -1})

    # v5: kredi kısıtlı yatırım. Toplam yatırım = (1-om_c)*kısıtsız (Tobin q) + om_c*kısıtlı; kısıtlı firmaların yatırımı bir
    # çeyrek önce onaylanan krediye eşittir. Kredi limiti teminat değerine (qk + k) ve kredi standartlarına (dış finansman primi)
    # ve net servete bağlıdır, gecikmeli ayarlanır: lc = rho_L*lc(-1) + (1-rho_L)*[(1-th_n)*(qk + k) + th_n*n - kc*spr]
    om, rL = p.get("om_c", 0.0), p.get("rho_L", 0.0)
    eq({("inv", 0): 1, ("invu", 0): -(1 - om), ("invc", 0): -om})
    eq({("invc", 0): 1, ("lc", -1): -1})
    tn = p.get("th_n", 0.0)   # limitte net servetin ağırlığı (kalan: teminat değeri qk + k)
    eq({("lc", 0): 1, ("lc", -1): -rL, ("qk", 0): -(1 - rL) * (1 - tn), ("k", 0): -(1 - rL) * (1 - tn), ("n", 0): -(1 - rL) * tn,
        ("spr", 0): (1 - rL) * p.get("kc", 0.0)})
    eq({("rke", 0): 1, ("rk", 0): -vpi, ("s", 0): vpi * ac, ("pw", 0): vpi, ("qk", 0): -(1 - vpi), ("qk", -1): 1})
    eq({("rke", 1): 1, ("i", 0): -1, ("pi", 1): 1, ("prem", 0): -z, ("spr", 0): -1})
    rs, ne = p.get("rho_spr", 0.0), p.get("nu_e", 0.0)   # v4: gecikmeli, beklenen faaliyete duyarlı dış finansman primi
    kb_ = V6["kap_b"]   # v6: banka kaldıracı, kalıcı kredi arzı şoku, makroihtiyati araç
    eq({("spr", 0): 1, ("spr", -1): -rs, ("qk", 0): -(1 - rs) * p["nu"], ("k", 0): -(1 - rs) * p["nu"],
        ("n", 0): (1 - rs) * p["nu"], ("y", 1): (1 - rs) * ne, ("bl", 0): -(1 - rs) * kb_, ("kb", 0): (1 - rs) * kb_,
        ("csp", 0): -V6["csp"], ("mpp", 0): -V6["mpp"]})
    lb = p.get("lam_b", 0.0)
    if p.get("crd_flow", 0) == 2:
        # v5 (karma): toplam kredi = (1-om_c)*kısıtsız firmaların BGG borcu + om_c*kısıtlı firmaların kredisi (invc = lc(-1));
        # stok lam_b hızıyla ayarlanır
        om_ = p.get("om_c", 0.0)
        eq({("bl", 0): 1, ("bl", -1): -lb, ("qk", 0): -(1 - lb) * (1 - om_) * KN / (KN - 1),
            ("k", 0): -(1 - lb) * (1 - om_) * KN / (KN - 1), ("n", 0): (1 - lb) * (1 - om_) / (KN - 1), ("invc", 0): -(1 - lb) * om_})
    elif p.get("crd_flow", 0):
        # v5: kredi stoku yatırım akımıyla birikir; döviz cinsi kısmın (phi_fx) TL değeri reel kurla yeniden değerlenir:
        #   bl = x + phi_fx*q,  x = lam_b*x(-1) + (1-lam_b)*inv   =>   bl = lam_b*bl(-1) + (1-lam_b)*inv + phi_fx*(q - lam_b*q(-1))
        fxb = p.get("phi_fx", 0.0)
        eq({("bl", 0): 1, ("bl", -1): -lb, ("inv", 0): -(1 - lb), ("q", 0): -fxb, ("q", -1): fxb * lb})
    else:                      # v4: hedef borç b* = KN/(KN-1)*(qk+k) - n/(KN-1); stok lam_b hızıyla ayarlanır
        eq({("bl", 0): 1, ("bl", -1): -lb, ("qk", 0): -(1 - lb) * KN / (KN - 1), ("k", 0): -(1 - lb) * KN / (KN - 1),
            ("n", 0): (1 - lb) / (KN - 1)})
    fx = p.get("phi_fx", 0.0)
    eq({("n", 0): 1, ("rke", 0): -ge * KN, ("i", -1): ge * (KN - 1) * (1 - fx), ("pi", 0): -ge * (KN - 1) * (1 - fx),
        ("rstar", -1): ge * (KN - 1) * fx, ("prem", -1): ge * (KN - 1) * (z + fx), ("nfa", -1): -ge * (KN - 1) * fx * p["chi"],
        ("prx", -1): ge * (KN - 1) * fx,   # v6 kur primi terimleri (müdahale, rezerv, dolarizasyon) döviz borcunun maliyetine de girer
       
        ("q", 0): ge * (KN - 1) * fx, ("q", -1): -ge * (KN - 1) * fx,
        ("spr", -1): ge * (KN - 1), ("n", -1): -ge}, {"e_nw": -1})
    _M3.v6_equations(eq, p, cy)
    for v, s_ in zip(["a", "d", "prem", "oil", "ystar", "rstar", "m", "cp", "mu"], SH_AGG):
        eq({(v, 0): 1, (v, -1): -p["rho_" + v]}, {s_: -1})
    # --- yerli fiyat düzeyi normalizasyonu: Σ ĉ_k r_k = 0  (π_H'yi belirler)
    eq({(f"r_{k}", 0): C_DOM[j] for j, k in enumerate(SECT)})
    # --- sektör blokları
    dl = p["dH"]; g_on = 1.0 if p.get("v6_fis", 0) else 0.0
    for j, k in enumerate(SECT):
        th = theta[j]; lam = (1 - th) * (1 - b * th) / th
        # u_k: sektör k'nın marjinal maliyetinde %'lik şok (λ_k ile geçer); cp: ekonomi geneli enflasyon (maliyet) şoku
        t = _M3.nkpc_expect({(f"pi_{k}", 0): 1 + b * dl, (f"pi_{k}", -1): -dl, ("cp", 0): -1, (f"u_{k}", 0): -lam}, f"pi_{k}", b, omx)
        # reel marjinal maliyet - göreli fiyat
        if network:
            for i2, k2 in enumerate(SECT):
                t[(f"r_{k2}", 0)] = t.get((f"r_{k2}", 0), 0) - lam * W_D[i2, j]
        t[(f"r_{k}", 0)] = t.get((f"r_{k}", 0), 0) + lam
        # katma değer maliyeti: (1-kap)*(yerli mal cinsinden ücret) + kap*(sermaye kirası)
        t[("psi", 0)] = -lam * (W_M[j] + W_ME[j]); t[("s", 0)] = -lam * (W_M[j] + W_ME[j] + W_L[j] * (1 - kp) * ac)
        t[("oil", 0)] = -lam * W_ME[j]; t[("w", 0)] = -lam * W_L[j] * (1 - kp); t[("rk", 0)] = -lam * W_L[j] * kp
        t[("pw", 0)] = -lam * W_L[j] * (1 - kp)
        t[("a", 0)] = lam * W_L[j]   # verimlilik yalnızca katma değer maliyetini düşürür (toplulaştırılmış modeldeki (1-gam_m)*a karşılığı)
        eq(t)
        eq({(f"pi_{k}", 0): 1, ("piH", 0): -1, (f"r_{k}", 0): -1, (f"r_{k}", -1): 1})
        ty = {(f"y_{k}", 0): 1, ("c", 0): -S_C[j], ("ss", 0): -S_C[j] * ac * et - S_X[j] * et, ("sp", 0): -S_X[j] * et,
              ("ystar", 0): -S_X[j], ("inv", 0): -S_I[j],
              ("g", 0): -S_G[j] * g_on, ("y", 0): -S_O[j] - S_G[j] * (1 - g_on),   # maliye bloğu kapalıyken kamu talebi GSYH ile hareket eder
              (f"r_{k}", 0): p["eps"] * (S_C[j] + S_X[j])}
        for i2, k2 in enumerate(SECT):
            ty[(f"y_{k2}", 0)] = ty.get((f"y_{k2}", 0), 0) - D_INT[j, i2]
        eq(ty)
        eq({(f"u_{k}", 0): 1, (f"u_{k}", -1): -p["rho_u"]}, {f"e_u_{k}": -1})
    assert row[0] == N, (row[0], N)
    return A0, A1, A2, B

def solve(p, theta=None, network=True, method="qz", **kw):
    """Varsayılan: QZ (hızlı, doğrudan). method="ti": zaman iterasyonu (Rendahl 2017)."""
    if method == "qz":
        sol = solve_qz(p, theta, network)
        if sol["P"] is not None or sol["n_stable"] != N: return sol
    return solve_ti(p, theta, network, **kw)

def solve_ti(p, theta=None, network=True, tol=1e-11, maxit=20000, P0=None, check=True):
    A0, A1, A2, B = build(p, theta, network)
    P = np.zeros((N, N)) if P0 is None else P0.copy()   # P0: sıcak başlangıç (ör. önceki posterior çekilişinin çözümü)
    for it in range(maxit):
        Pn = -np.linalg.solve(A0 @ P + A1, A2)
        if np.max(np.abs(Pn - P)) < tol: P = Pn; break
        P = Pn
    else: raise RuntimeError("yakınsamadı")
    Q = -np.linalg.solve(A0 @ P + A1, B)
    resid = np.max(np.abs(A0 @ P @ P + A1 @ P + A2))
    I, Z = np.eye(N), np.zeros((N, N))
    if check:
        lam = la.eig(np.block([[Z, I], [-A2, -A1]]), np.block([[I, Z], [Z, A0]]), right=False)
        n_st = int(np.sum(np.abs(lam[np.isfinite(lam)]) < 1 - 1e-9))
    else:
        n_st = N if np.max(np.abs(np.linalg.eigvals(P))) < 1 else -1
    return dict(P=P, Q=Q, resid=resid, n_stable=n_st, maxeig=float(np.max(np.abs(np.linalg.eigvals(P)))))

def solve_qz(p, theta=None, network=True):
    """Genelleştirilmiş Schur (QZ) ile doğrudan çözüm: [z_{t-1}; z_t] kaleminin kararlı alt uzayından P = X2 X1^{-1}.
    Zaman iterasyonuyla aynı çözümü verir; kök 1'e yakın olduğunda çok daha hızlıdır (posterior bantları için)."""
    A0, A1, A2, B = build(p, theta, network)
    I, Z = np.eye(N), np.zeros((N, N))
    F = np.block([[Z, I], [-A2, -A1]]); G = np.block([[I, Z], [Z, A0]])
    AA, BB, alpha, beta, Qm, Zm = la.ordqz(F, G, sort="iuc", output="complex")
    with np.errstate(divide="ignore", invalid="ignore"):
        n_st = int(np.sum(np.abs(alpha) < (1 - 1e-9) * np.abs(beta)))
    if n_st != N:
        return dict(P=None, Q=None, resid=np.inf, n_stable=n_st, maxeig=np.nan)
    X1, X2 = Zm[:N, :N], Zm[N:, :N]
    P = np.real(np.linalg.solve(X1.T, X2.T).T)
    Q = -np.linalg.solve(A0 @ P + A1, B)
    resid = np.max(np.abs(A0 @ P @ P + A1 @ P + A2))
    return dict(P=P, Q=Q, resid=resid, n_stable=n_st, maxeig=float(np.max(np.abs(np.linalg.eigvals(P)))))

def irf(sol, p, shock, H=16, norm=None):
    P, Q = sol["P"], sol["Q"]
    e = np.zeros(len(SHOCKS))
    e[SX[shock]] = p.get("sd_" + shock[2:], p["sd_u"]) if shock in SH_AGG else p["sd_u"]
    z = np.zeros((H, N)); z[0] = Q @ e
    for t in range(1, H): z[t] = P @ z[t - 1]
    if norm == "i1": z *= 0.25 / z[0, IX["i"]]
    if norm == "oil10": z *= 10 / z[0, IX["oil"]]
    if norm == "q1": z *= 1 / z[0, IX["q"]]
    if norm == "ystar1": z *= 1 / z[0, IX["ystar"]]   # dış talep (AB-4 öncü gös.) etki anında +%1
    if norm == "c1": z *= 1 / z[0, IX["c"]]           # yurt içi talep: özel tüketim etki anında +%1
    if norm == "piH1": z *= 1 / z[0, IX["piH"]]       # yerli maliyet: yerli üretici fiyatları etki anında +%1
    if norm == "inv1": z *= 1 / z[1, IX["inv"]]       # yatırım etkinliği: yatırım bir çeyrek sonra +%1 (yatırım önceden planlanır)
    if norm == "spr1": z *= 0.25 / z[0, IX["spr"]]    # finansal şok: dış finansman primi etki anında +1 puan (yıllık)
    return z

def summarize(z):
    """Sektörel fiyat düzeyi (kümülatif sektör enflasyonu, %), sektör üretimi (%), makro"""
    pi_k = z[:, [IX[f"pi_{k}"] for k in SECT]]
    return dict(P_level=np.cumsum(pi_k, 0), pi_ann=4 * pi_k, y_k=z[:, [IX[f"y_{k}"] for k in SECT]],
                cpi_level=np.cumsum(z[:, IX["pi"]]), pi=4 * z[:, IX["pi"]], piH=4 * z[:, IX["piH"]], y=z[:, IX["y"]],
                i=4 * z[:, IX["i"]], q=z[:, IX["q"]], inv=z[:, IX["inv"]], spr=4 * z[:, IX["spr"]], ygap_va=z[:, [IX[f"y_{k}"] for k in SECT]] @ VA_W)

if __name__ == "__main__":
    p = base_params(); sol = solve(p)
    print("N =", N, "kararlı kök =", sol["n_stable"], "artık =", sol["resid"], "maks özdeğer =", round(sol["maxeig"], 4))
    z = summarize(irf(sol, p, "e_m", norm="i1"))
    print("Faiz +1: TÜFE yıllık h0..3", z["pi"][:4].round(2), "GSYH", z["y"][:4].round(2), "KD-ağırlıklı sektör üretimi", z["ygap_va"][:4].round(2))
    print("Sektör fiyat düzeyi h4:", dict(zip(SECT, z["P_level"][4].round(2))))
