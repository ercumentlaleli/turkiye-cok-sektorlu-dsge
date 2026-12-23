"""
Türkiye için küçük açık ekonomi Yeni Keynesyen DSGE modeli
(v3: v2'ye yatırım, sermaye birikimi ve finansal hızlandırıcı eklendi)
(Galí-Monacelli 2005 / Monacelli 2005 / Justiniano-Preston 2010 çizgisinde)

Özellikler:
  - Tüketimde alışkanlık (habit)
  - Yerli ve ithal mal fiyatlarında Calvo yapışkanlığı + endeksleme
  - Eksik kur geçişkenliği (tek fiyat yasası sapması, psi)
  - Eksik finansal piyasalar: borç-elastik risk primli UIP + NFA birikimi
  - Enerji (ithal girdi) fiyat şoku
  - Faiz düzleştirmeli, kura tepki verebilen Taylor kuralı
  - v3: sermaye birikimi, yatırım düzenleme maliyeti (Christiano-Eichenbaum-Evans 2005, Smets-Wouters 2007),
        Tobin q, yatırım malının yüksek ithal içeriği, Bernanke-Gertler-Gilchrist (1999) tipi finansal
        hızlandırıcı (girişimci net servet + kaldıraca bağlı dış finansman primi; Gertler-Gilchrist-Natalucci 2007)
Çeyreklik frekans, log-doğrusal, durağan durumdan sapmalar.

Çözüm: A0 E[z_{t+1}] + A1 z_t + A2 z_{t-1} + B e_t = 0
        z_t = P z_{t-1} + Q e_t   (Rendahl 2017 zaman iterasyonu)
Belirlilik: eşlik (companion) kalemindeki genelleştirilmiş özdeğer sayımı.
"""
from pathlib import Path
MODEL_DIR = Path(__file__).resolve().parent  # model/ klasörü
import numpy as np
import scipy.linalg as la

# v6 blokları (her biri BASE["v6"] içindeki anahtarla açılır; tümü kapalıyken model v5 ile aynıdır)
#  kb: banka sermayesi, csp: kalıcı kredi arzı (standart) şoku süreci, mpp: makroihtiyati araç,
#  co/cr: Ricardocu / elden ağza hanehalkı tüketimi, g: kamu tüketimi, tax: vergi geliri, bg: kamu borcu/GSYH, adm: yönetilen fiyat/dolaylı vergi,
#  fxi: TCMB net döviz satışı (GSYH %), res: net rezerv stoku (GSYH %), dol: hanehalkı döviz mevduatı payı,
#  prx: müdahale, rezerv ve dolarizasyonun UIP primine toplam etkisi, pw: yönetilen fiyat/dolaylı vergi kaması (düzey; pw = pw(-1) + adm),
#  pbar: algılanan uzun dönem enflasyon (öğrenme), piW: nominal ücret enflasyonu, mw: asgari ücret şoku süreci
V6_VARS = ["kb", "csp", "mpp", "co", "cr", "g", "tax", "bg", "adm", "fxi", "res", "dol", "pbar", "piW", "mw", "prx", "pw"]
V6_SHOCKS = ["e_kb", "e_csp", "e_mpp", "e_g", "e_adm", "e_fxi", "e_dol", "e_pb", "e_mw"]

VARS = ["y", "c", "piH", "piF", "pi", "i", "q", "s", "psi", "de", "mc", "w",
        "nx", "nfa", "rr",
        "inv", "k", "l", "rk", "qk", "rke", "n", "spr", "bl", "xinv", "tt", "invu", "invc", "lc",
        "a", "d", "prem", "oil", "ystar", "rstar", "m", "cp", "mu"] + V6_VARS
SHOCKS = ["e_a", "e_d", "e_prem", "e_oil", "e_ystar", "e_rstar", "e_m", "e_cp", "e_mu", "e_nw"] + V6_SHOCKS
IX = {v: k for k, v in enumerate(VARS)}
SX = {v: k for k, v in enumerate(SHOCKS)}

# ---------------- Kalibrasyon (çeyreklik) ----------------
BASE = dict(
    beta=0.985,   # yüksek reel faiz ortamı -> düşük iskonto
    sigma=2.0,    # ters zamanlar arası ikame esnekliği
    h=0.70,       # alışkanlık
    phi=2.0,      # ters Frisch esnekliği
    alpha=0.30,   # dışa açıklık (ithalat/GSYH ~ %30)
    eta=0.5,      # yerli-yabancı mal ikame esnekliği (düşük)
    thH=0.75,     # yerli fiyat Calvo
    thF=0.45,     # ithal fiyat Calvo -> hızlı geçişkenlik
    dH=0.80,      # yerli enflasyon endeksleme (atalet)
    dF=0.70,      # ithal enflasyon endeksleme
    kap_oil=0.05, # enerjinin yerli marjinal maliyete doğrudan etkisi
    rho_w=0.90,   # reel ücret katılığı (Blanchard-Galí)
    gam_m=0.25,   # üretimde ithal ara malı payı (ithal girdi bağımlılığı)
    om_e=0.20,    # enerjinin ithalat içindeki payı
    zeta=1.5,     # risk priminin yurt içi kredi faizine geçişi (finansal kanal)
    chi=0.01,     # borç-elastik risk primi (UIP)
    chi_c=0.0,    # net dış varlığın hanehalkı kredi faizine etkisi (0 = kapalı)
    om_q=1.0,     # UIP'de ileriye dönük kur beklentisi ağırlığı (1 = tam rasyonel; <1 hibrit UIP)
    rho_i=0.75, phi_pi=1.8, phi_e=0.10,  # para politikası kuralı
    phi_y=0.0,    # kuralda çıktı düzeyine tepki: kapalı (bkz. not)
    phi_dy=0.25,  # kuralda çıktı büyümesine (y - y(-1)) tepki (tahmin edilir)
    # Not: Çıktı düzeyine tepki, net dış varlıkların çok yavaş eridiği şoklarda (dış talep, Brent) GSYH'nin
    # kalıcı denge düzeyinden uzun süre sapmasını çıktı açığı sayıp enflasyonu on yıllarca sıfırdan uzak
    # tutuyordu. Büyümeye tepki veren kural veriye aynı ölçüde uyar ve bu sorunu ortadan kaldırır.
    rho_a=0.70, sd_a=0.50,   # verimlilik şoku (tahmin edilir; saat başına sanayi verimliliği gözlenir)
    rho_d=0.70, rho_prem=0.80, rho_oil=0.70,
    rho_ystar=0.80, rho_rstar=0.85, rho_m=0.50, rho_cp=0.30,
    # --- v3: yatırım ve finansal hızlandırıcı
    kap=0.40,     # katma değerde sermaye payı
    delk=0.025,   # çeyreklik amortisman (yıllık ~%10)
    aI=0.50,      # yatırım malının ithal içeriği (G-Ç: yatırım/tüketim toplam ithal içerik oranı 1,68 x alpha)
    Sk=4.0,       # yatırım düzenleme maliyeti S''(.) (tahmin edilir)
    nu=0.05,      # dış finansman priminin kaldıraca esnekliği (tahmin edilir)
    gam_e=0.97,   # girişimci hayatta kalma oranı
    KN=2.0,       # durağan durum kaldıracı K/N
    rho_mu=0.70,  # yatırım etkinliği şoku kalıcılığı
    phi_fx=0.40,  # firma borcunun döviz cinsi payı (tahmin edilir)
    # --- v4: borçlu tarafı kredi kanalı (LP-IV banka kanalı testine dayanır; 0 değerleri v3'ü verir)
    rho_spr=0.0,  # dış finansman priminin (kredi koşullarının) gecikmeli ayarlanması
    nu_e=0.0,     # primin beklenen faaliyete (E_t y_{t+1}) duyarlılığı: bankalar beklentiler kötüleşince standartları sıkılaştırır
    lam_b=0.0,    # kredi stokunun yavaş ayarlanması (çok dönemli kredi sözleşmeleri / kısmi yeniden finansman)
    lag_inv=1,    # 1: yatırım bir çeyrek önceden planlanır (Christiano-Eichenbaum-Evans 2005 zamanlaması)
    rho_tt=0.0,   # dış ticaret hacminin göreli fiyatlara gecikmeli uyumu (kısa dönem ikame esnekliği düşük)
    kb=40.0,      # kredi standartları anketi (net %) ile dış finansman primi (çeyreklik puan) arasındaki ölçek
    # --- v5: kredi kısıtlı yatırım ve akım temelli kredi stoku (0 / crd_flow=0 değerleri v4'ü verir)
    om_c=0.0,     # yatırımın kredi kısıtlı firmalarca yapılan payı (bu firmaların yatırımı onaylanan krediye eşittir)
    kc=20.0,      # kredi standartlarının (dış finansman priminin) kısıtlı firmaların kredi limitine etkisi
    th_n=0.5,     # kredi limitinde net servetin ağırlığı (kalan ağırlık teminat değeri qk + k)
    rho_L=0.5,    # kredi limitinin gecikmeli ayarlanması (Iacoviello-Guerrieri tipi borç limiti ataleti)
    crd_flow=2,   # 2: karma kredi stoku = (1-om_c)*BGG borcu (QK - N) + om_c*kısıtlı firma kredisi (mod karşılaştırmasında en iyi);
                  # 1: akım + kur değerlemesi; 0: v4 tanımı b* = QK - N
    # --- v6 blok anahtarları (0 = kapalı; tümü 0 iken model v5'tir)
    v6_bank=1, v6_mpp=1, v6_fis=1, v6_fx=1, v6_exp=1, v6_wage=1,
    # (1) banka sermayesi ve kredi arzı (Gerali-Neri-Sessa-Signoretti 2010 çizgisinde, indirgenmiş):
    #   kb = th_b*kb(-1) + (1-th_b)*bl + xi_s*spr - xi_i*(i - i(-1)) + xi_n*n + e_kb
    #   (kâr marjı sermayeyi artırır; faiz artışı vade uyumsuzluğu nedeniyle sermayeyi aşındırır; firma net servetindeki düşüş
    #   takipteki alacakları artırır). Kredi standartları (dış finansman primi) banka kaldıracına (bl - kb) ve kalıcı kredi arzı
    #   şokuna (csp) bağlıdır.
    th_b=0.90, xi_s=1.0, xi_i=2.0, xi_n=0.10, kap_b=0.05, rho_csp=0.95, sd_kb=1.0, sd_csp=0.05,
    # (2) makroihtiyati araç (zorunlu karşılık, kredi büyüme sınırı, risk ağırlıkları; kredi maliyetini artırır):
    #   mpp = rho_mp*mpp(-1) + (1-rho_mp)*phi_mc*(bl - bl(-1)) + e_mpp
    rho_mp=0.7, phi_mc=0.05, sd_mpp=0.05,
    # (3) maliye: kamu tüketimi (gy), elden ağza hanehalkları (lam_r), vergi kuralı, kamu borcu, yönetilen fiyat/dolaylı vergi şoku
    gy=0.15, ty=0.15, by=1.4, lam_r=0.3, rho_g=0.8, phi_gb=0.02, rho_tx=0.8, phi_tb=0.3, rho_adm=0.2, sd_g=1.0, sd_adm=0.3,
    kap_adm=0.01, # yönetilen fiyat kamasının uzun dönemde erimesi (kalibre; 0 = kalıcı kama, birim kök verir)
    # (4) kur müdahalesi ve dolarizasyon: kap_fx: sterilize döviz satışının risk primini düşürme etkisi; chi_res: rezerv stokunun
    #   risk primine etkisi; chi_dol: hanehalkı döviz talebinin (dolarizasyon artışı) kura baskısı
    kap_fx=0.3, chi_res=0.01, chi_dol=0.05, rho_fx=0.5, phi_fq=0.1, rho_res=0.98, rho_dol=0.8, psi_dp=0.5, psi_dq=0.0,
    s_fx=0.4, sd_fxi=0.5, sd_dol=1.0,
    # (5) beklentiler: fiyat ve ücret belirleyenlerin om_x kadarı rasyonel, kalanı algılanan uzun dönem enflasyonu (pbar) bekler;
    #   pbar geçmiş enflasyondan sabit kazançla (g_c) öğrenilir ve güvenilirlik şokuna (e_pb) maruzdur
    om_x=1.0, g_c=0.05, sd_pb=0.1,
    # (6) nominal ücret katılığı (Erceg-Henderson-Levin 2000), geçmiş enflasyona endeksleme ve asgari ücret şoku
    thW=0.6, iW=0.5, epsW=6.0, rho_mw=0.3, sd_mw=0.5,
)

def shares(p):
    """Durağan durum payları: rk = 1/beta - 1 + delta,  I/Y = delta*K/Y = delta*kap/rk"""
    rk = 1 / p["beta"] - 1 + p["delk"]
    iy = p["delk"] * p["kap"] / rk
    gy = p.get("gy", 0.0) if p.get("v6_fis", 0) else 0.0
    return iy, 1 - iy - gy, 1 - p["beta"] * (1 - p["delk"])   # iy, cy, varpi (getiride kira payı)


def v6_terms(p):
    """v6 bloklarının mevcut denklemlere eklediği terimler (tr_dsge3 ve çok sektörlü model ortak kullanır)."""
    om = p.get("om_x", 1.0) if p.get("v6_exp", 0) else 1.0
    fx = p.get("v6_fx", 0)
    gy = p.get("gy", 0.0) if p.get("v6_fis", 0) else 0.0
    return dict(
        om=om,   # beklenen enflasyonda rasyonel pay: E~ x(+1) = om*E x(+1) + (1-om)*pbar
        uip={("prx", 0): -1.0 * bool(fx)},   # q = ... + prx (prx tanımı: v6_equations)
        gy=gy,
        spr={("kb", 0): 1.0, ("bl", 0): -1.0},   # (1-rho_spr)*kap_b ile çarpılır
        kap_b=p.get("kap_b", 0.0) if p.get("v6_bank", 0) else 0.0,
        csp=1.0 if p.get("v6_bank", 0) else 0.0, mpp=1.0 if p.get("v6_mpp", 0) else 0.0)


def nkpc_expect(T, var, beta, om):
    """NKPC'deki -beta*E x(+1) terimini melez beklentiyle yazar: -beta*om*x(+1) - beta*(1-om)*pbar."""
    T[(var, 1)] = T.get((var, 1), 0.0) - beta * om
    if om < 1: T[("pbar", 0)] = T.get(("pbar", 0), 0.0) - beta * (1 - om)
    return T


def v6_equations(eq, p, cy):
    """v6 bloklarının yeni denklemleri (17 denklem: V6_VARS). Kapalı bloklarda değişkenler sıfıra sabitlenir."""
    b = p["beta"]
    # (1) banka sermayesi ve kalıcı kredi arzı şoku
    if p.get("v6_bank", 0):
        tb = p["th_b"]
        eq({("kb", 0): 1, ("kb", -1): -tb, ("bl", 0): -(1 - tb), ("spr", 0): -p["xi_s"], ("i", 0): p["xi_i"], ("i", -1): -p["xi_i"],
            ("n", 0): -p["xi_n"]}, {"e_kb": -1})
        eq({("csp", 0): 1, ("csp", -1): -p["rho_csp"]}, {"e_csp": -1})
    else:
        eq({("kb", 0): 1}); eq({("csp", 0): 1})
    # (2) makroihtiyati araç: kredi büyümesine tepki
    if p.get("v6_mpp", 0):
        rm = p["rho_mp"]
        eq({("mpp", 0): 1, ("mpp", -1): -rm, ("bl", 0): -(1 - rm) * p["phi_mc"], ("bl", -1): (1 - rm) * p["phi_mc"]}, {"e_mpp": -1})
    else:
        eq({("mpp", 0): 1})
    # (3) maliye
    if p.get("v6_fis", 0):
        lr, gy, ty, by = p["lam_r"], p["gy"], p["ty"], p["by"]
        Ot = ty / cy; Ow = 1 + Ot
        eq({("c", 0): 1, ("co", 0): -(1 - lr), ("cr", 0): -lr})                       # toplam tüketim
        eq({("cr", 0): 1, ("w", 0): -Ow, ("l", 0): -Ow, ("tax", 0): Ot})              # elden ağza: emek geliri - vergi
        eq({("g", 0): 1, ("g", -1): -p["rho_g"], ("bg", -1): (1 - p["rho_g"]) * p["phi_gb"]}, {"e_g": -1})
        rt = p["rho_tx"]                                                               # vergi: otomatik dengeleyici + borç kuralı
        eq({("tax", 0): 1, ("y", 0): -1, ("tax", -1): -rt, ("y", -1): rt, ("bg", -1): -(1 - rt) * p["phi_tb"]})
        eq({("bg", 0): 1, ("bg", -1): -1 / b, ("i", -1): -by, ("pi", 0): by, ("y", 0): by + gy - ty, ("y", -1): -by,
            ("g", 0): -gy, ("tax", 0): ty})                                            # borç/GSYH birikimi
        # yönetilen fiyat / dolaylı vergi: TÜFE'yi yerli-ithal mal sepetinden ayıran kama (pw). Enflasyon katkısı adm = pw - pw(-1);
        # böylece de = dq + pi özdeşliği tam sağlanır. kap_adm > 0 kamanın çok yavaş erimesini sağlar (durağanlık).
        eq({("adm", 0): 1, ("adm", -1): -p["rho_adm"], ("pw", -1): p.get("kap_adm", 0.01)}, {"e_adm": -1})
        eq({("pw", 0): 1, ("pw", -1): -1, ("adm", 0): -1})
    else:
        eq({("c", 0): 1, ("co", 0): -1}); eq({("cr", 0): 1}); eq({("g", 0): 1}); eq({("tax", 0): 1}); eq({("bg", 0): 1})
        eq({("adm", 0): 1}); eq({("pw", 0): 1})
    # (4) kur müdahalesi, rezervler, dolarizasyon
    if p.get("v6_fx", 0):
        rf = p["rho_fx"]
        eq({("fxi", 0): 1, ("fxi", -1): -rf, ("q", 0): -(1 - rf) * p["phi_fq"], ("q", -1): (1 - rf) * p["phi_fq"]}, {"e_fxi": -1})
        eq({("res", 0): 1, ("res", -1): -p["rho_res"], ("fxi", 0): 1})
        rd = p["rho_dol"]
        eq({("dol", 0): 1, ("dol", -1): -rd, ("pi", 1): -(1 - rd) * p["psi_dp"], ("de", 0): -(1 - rd) * p["psi_dq"]}, {"e_dol": -1})
        eq({("prx", 0): 1, ("fxi", 0): p["kap_fx"], ("res", 0): p["chi_res"], ("dol", 0): -p["chi_dol"], ("dol", -1): p["chi_dol"]})
    else:
        eq({("fxi", 0): 1}); eq({("res", 0): 1}); eq({("dol", 0): 1}); eq({("prx", 0): 1})
    # (5) algılanan uzun dönem enflasyon (sabit kazançlı öğrenme + güvenilirlik şoku)
    if p.get("v6_exp", 0):
        gc = p["g_c"]
        eq({("pbar", 0): 1, ("pbar", -1): -(1 - gc), ("pi", -1): -gc}, {"e_pb": -1})
    else:
        eq({("pbar", 0): 1})
    # (6) nominal ücret: reel ücret özdeşliği w = w(-1) + piW - pi (her zaman) ve asgari ücret şoku süreci
    eq({("piW", 0): 1, ("w", 0): -1, ("w", -1): 1, ("pi", 0): -1})
    if p.get("v6_wage", 0):
        eq({("mw", 0): 1, ("mw", -1): -p["rho_mw"]}, {"e_mw": -1})
    else:
        eq({("mw", 0): 1})


def wage_eq(eq, p, om):
    """Ücret denklemi: v6_wage=1 ise endeksli nominal ücret Phillips eğrisi, değilse reel ücret katılığı (Blanchard-Galí)."""
    b, sg, h, ph = p["beta"], p["sigma"], p["h"], p["phi"]
    if p.get("v6_wage", 0):
        tw, iw = p["thW"], p["iW"]
        lw = (1 - tw) * (1 - b * tw) / (tw * (1 + p["epsW"] * ph))
        T = {("piW", 0): 1, ("pi", -1): -iw, ("pi", 0): b * iw, ("w", 0): lw, ("l", 0): -lw * ph,
             ("c", 0): -lw * sg / (1 - h), ("c", -1): lw * sg * h / (1 - h), ("mw", 0): -1}
        eq(nkpc_expect(T, "piW", b, om))
    else:
        rw = p["rho_w"]
        eq({("w", 0): 1, ("w", -1): -rw, ("l", 0): -(1 - rw) * ph,
            ("c", 0): -(1 - rw) * sg / (1 - h), ("c", -1): (1 - rw) * sg * h / (1 - h)})


def build(p):
    n, k = len(VARS), len(SHOCKS)
    A0, A1, A2 = (np.zeros((n, n)) for _ in range(3))
    B = np.zeros((n, k))
    row = [0]

    def eq(terms, shocks=None):
        r = row[0]
        for (v, lag), c in terms.items():
            {1: A0, 0: A1, -1: A2}[lag][r, IX[v]] += c
        for s_, c in (shocks or {}).items():
            B[r, SX[s_]] += c
        row[0] += 1

    b, sg, h, ph, al, et = (p[x] for x in ["beta", "sigma", "h", "phi", "alpha", "eta"])
    lamH = (1 - p["thH"]) * (1 - b * p["thH"]) / p["thH"]
    lamF = (1 - p["thF"]) * (1 - b * p["thF"]) / p["thF"]

    V6 = v6_terms(p); omx = V6["om"]
    # 1 Euler (habit + talep şoku); v6: Ricardocu hanehalkları (co; maliye bloğu kapalıyken co = c)
    #   Hanehalkının karşılaştığı faiz = politika faizi + zeta * ülke risk primi
    eq({("co", 0): 1 + h, ("co", -1): -h, ("co", 1): -1,
        ("i", 0): (1 - h) / sg, ("prem", 0): p["zeta"] * (1 - h) / sg,
        ("pi", 1): -(1 - h) / sg, ("d", 0): -1, ("nfa", 0): -(1 - h) / sg * p.get("chi_c", 0.0)})
    # 2a Reel ücret (TÜFE cinsinden): w = rho_w*w(-1) + (1-rho_w)*MRS,
    #    MRS = phi*l + sigma/(1-h)*(c - h c(-1));  v6_wage=1: nominal ücret Phillips eğrisi
    wage_eq(eq, p, omx)
    # 2b Reel marjinal maliyet: emek (yerli mal cinsinden ücret - verimlilik)
    #    + ithal ara girdi (s+psi) + enerji
    #    katma değer maliyeti = (1-kap)*(yerli mal cinsinden ücret) + kap*(sermaye kirası) - verimlilik
    gm, kp = p["gam_m"], p["kap"]
    eq({("mc", 0): 1, ("w", 0): -(1 - gm) * (1 - kp), ("rk", 0): -(1 - gm) * kp, ("s", 0): -((1 - gm) * (1 - kp) * al + gm),
        ("pw", 0): -(1 - gm) * (1 - kp),   # yerli mal cinsinden ücret = w + alpha*s + pw
        ("a", 0): (1 - gm), ("psi", 0): -gm, ("oil", 0): -p["kap_oil"]})
    # 3 Yerli NKPC (endeksli)
    eq(nkpc_expect({("piH", 0): 1 + b * p["dH"], ("piH", -1): -p["dH"], ("mc", 0): -lamH,
        ("cp", 0): -1}, "piH", b, omx))   # yerli maliyet (cost-push) şoku; v6: melez beklenti
    # 4 İthal fiyat NKPC (eksik geçişkenlik; enerji maliyeti)
    eq(nkpc_expect({("piF", 0): 1 + b * p["dF"], ("piF", -1): -p["dF"],
        ("psi", 0): -lamF, ("oil", 0): -lamF * p["om_e"]}, "piF", b, omx))
    # 5 TÜFE (v6: yönetilen fiyat / dolaylı vergi şoku adm)
    eq({("pi", 0): 1, ("piH", 0): -(1 - al), ("piF", 0): -al, ("adm", 0): -1})
    # 6 Dış ticaret haddi
    eq({("s", 0): 1, ("s", -1): -1, ("piF", 0): -1, ("piH", 0): 1})
    # 7 Reel kur tanımı
    eq({("q", 0): 1, ("psi", 0): -1, ("s", 0): -(1 - al), ("pw", 0): 1})   # v6: TÜFE yönetilen fiyat kamasını (pw) içerir
    # 8 Tek fiyat yasası sapması
    eq({("psi", 0): 1, ("psi", -1): -1, ("de", 0): -1, ("piF", 0): 1})
    # (Nominal kur: de = dq + pi, 6-8 numaralı denklemlerden türetilir; ayrıca yazılmaz)
    # 10 UIP (reel, risk primli, borç-elastik)
    #    hibrit UIP: E_t q_{t+1} yerine om_q*E_t q_{t+1} + (1-om_q)*q_{t-1}
    omq = p.get("om_q", 1.0)
    T = {("q", 0): 1, ("q", 1): -omq, ("q", -1): -(1 - omq), ("i", 0): 1, ("pi", 1): -1,
         ("rstar", 0): -1, ("prem", 0): -1, ("nfa", 0): p["chi"]}
    for k_, v_ in V6["uip"].items(): T[k_] = T.get(k_, 0.0) + v_   # v6: döviz müdahalesi, rezervler, dolarizasyon
    eq(T)
    # 11 Mal piyasası dengesi
    #    yurt içi talep = cy*c + iy*inv + gy*g;  y = (1-alpha)*yurt içi talep + alpha*(ihracat ve göreli fiyat etkileri)
    #    (Justiniano-Preston 2010; y'nin katsayısı 1'dir: yurt içi talebin alpha kadarı ithalata sızar)
    iy, cy, vpi = shares(p)
    gy = V6["gy"]
    eq({("y", 0): 1, ("c", 0): -(1 - al) * cy, ("inv", 0): -(1 - al) * iy, ("g", 0): -(1 - al) * gy,
        ("tt", 0): -al * et, ("ystar", 0): -al})
    # ticarete yön veren göreli fiyat (v4): tt = rho_tt*tt(-1) + (1-rho_tt)*[(2-alpha)*s + psi]
    rt = p.get("rho_tt", 0.0)
    eq({("tt", 0): 1, ("tt", -1): -rt, ("s", 0): -(1 - rt) * (2 - al), ("psi", 0): -(1 - rt)})
    # 12 Taylor kuralı
    eq({("i", 0): 1, ("i", -1): -p["rho_i"], ("pi", 0): -(1 - p["rho_i"]) * p["phi_pi"],
        ("y", 0): -(1 - p["rho_i"]) * (p["phi_y"] + p.get("phi_dy", 0.0)), ("y", -1): (1 - p["rho_i"]) * p.get("phi_dy", 0.0),
        ("de", 0): -(1 - p["rho_i"]) * p["phi_e"], ("m", 0): -1})
    # 13 Net ihracat (GSYH payı)
    eq({("nx", 0): 1, ("y", 0): -1, ("c", 0): cy, ("inv", 0): iy, ("g", 0): gy, ("s", 0): al, ("psi", 0): al,
        ("oil", 0): al * p["om_e"]})   # enerji ithalat faturası
    # 14 Net dış varlık birikimi
    eq({("nfa", 0): 1, ("nfa", -1): -1 / b, ("nx", 0): -1})
    # 15 Ex-ante reel faiz
    eq({("rr", 0): 1, ("i", 0): -1, ("pi", 1): 1})
    # ---------------- v3: yatırım, sermaye ve finansal hızlandırıcı
    dk, Sk, z = p["delk"], p["Sk"], p["zeta"]
    # üretim (katma değer): y = a + kap*k(-1) + (1-kap)*l
    eq({("y", 0): 1, ("a", 0): -1, ("k", -1): -kp, ("l", 0): -(1 - kp)})
    # faktör talebi (maliyet minimizasyonu): rk = w + alpha*s + pw + l - k(-1)   (yerli mal cinsinden kira)
    eq({("rk", 0): 1, ("w", 0): -1, ("s", 0): -al, ("pw", 0): -1, ("l", 0): -1, ("k", -1): 1})
    # sermaye birikimi (mu: yatırım etkinliği şoku)
    eq({("k", 0): 1, ("k", -1): -(1 - dk), ("inv", 0): -dk, ("mu", 0): -dk * (1 + b) * Sk})
    # yatırım Euler denklemi (Tobin q; yatırım malının TÜFE'ye göre göreli fiyatı = (aI - alpha)*s - pw)
    if p.get("lag_inv", 0):
        # v4: yatırım bir çeyrek önceden planlanır. xinv_t = inv_{t+1}; Euler denklemi t+1 için t bilgisiyle yazılır.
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
    # sermayenin gerçekleşen reel getirisi (TÜFE cinsinden): rke = varpi*(rk - alpha*s - pw) + (1-varpi)*qk - qk(-1)
    eq({("rke", 0): 1, ("rk", 0): -vpi, ("s", 0): vpi * al, ("pw", 0): vpi, ("qk", 0): -(1 - vpi), ("qk", -1): 1})
    # beklenen getiri = reel borçlanma faizi (politika faizi + ülke primi geçişi) + dış finansman primi
    eq({("rke", 1): 1, ("i", 0): -1, ("pi", 1): 1, ("prem", 0): -z, ("spr", 0): -1})
    # dış finansman primi kaldıraca ve beklenen faaliyete bağlı, gecikmeli ayarlanır (v4):
    #   spr = rho_spr*spr(-1) + (1-rho_spr)*[nu*(qk + k - n) - nu_e*E_t y_{t+1}]
    rs, ne = p.get("rho_spr", 0.0), p.get("nu_e", 0.0)
    #   v6: + (1-rho_spr)*kap_b*(bl - kb) (banka kaldıracı) + csp (kalıcı kredi arzı şoku) + mpp (makroihtiyati araç)
    kb_ = V6["kap_b"]
    eq({("spr", 0): 1, ("spr", -1): -rs, ("qk", 0): -(1 - rs) * p["nu"], ("k", 0): -(1 - rs) * p["nu"],
        ("n", 0): (1 - rs) * p["nu"], ("y", 1): (1 - rs) * ne, ("bl", 0): -(1 - rs) * kb_, ("kb", 0): (1 - rs) * kb_,
        ("csp", 0): -V6["csp"], ("mpp", 0): -V6["mpp"]})
    ge, KN = p["gam_e"], p["KN"]
    # girişimci net serveti (e_nw: net servet şoku). Borcun phi_fx kadarı döviz cinsidir: döviz borcunun gerçekleşen reel
    # maliyeti dış faiz + ülke primi + gerçekleşen reel değer kaybıdır (Céspedes-Chang-Velasco 2004); UIP nedeniyle ex ante
    # TL borçla aynı, ex post kur sürprizi kadar farklıdır -> TL değer kaybı net serveti düşürür.
    fx = p.get("phi_fx", 0.0)
    eq({("n", 0): 1, ("rke", 0): -ge * KN, ("i", -1): ge * (KN - 1) * (1 - fx), ("pi", 0): -ge * (KN - 1) * (1 - fx),
        ("rstar", -1): ge * (KN - 1) * fx, ("prem", -1): ge * (KN - 1) * (z + fx), ("nfa", -1): -ge * (KN - 1) * fx * p["chi"],
        ("prx", -1): ge * (KN - 1) * fx,   # v6 kur primi terimleri (müdahale, rezerv, dolarizasyon) döviz borcunun maliyetine de girer
       
        ("q", 0): ge * (KN - 1) * fx, ("q", -1): -ge * (KN - 1) * fx,
        ("spr", -1): ge * (KN - 1), ("n", -1): -ge}, {"e_nw": -1})
    # kredi stoku (v4): hedef borç b* = KN/(KN-1)*(qk+k) - n/(KN-1); stok lam_b hızıyla ayarlanır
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
    v6_equations(eq, p, cy)
    # 16-24 Dışsal AR(1) süreçler
    for v, s_ in zip(["a", "d", "prem", "oil", "ystar", "rstar", "m", "cp", "mu"], SHOCKS):
        eq({(v, 0): 1, (v, -1): -p["rho_" + v]}, {s_: -1})
    assert row[0] == n
    return A0, A1, A2, B


def solve(p, tol=1e-12, maxit=20000):
    A0, A1, A2, B = build(p)
    n = A0.shape[0]
    P = np.zeros((n, n))
    for it in range(maxit):
        Pn = -np.linalg.solve(A0 @ P + A1, A2)
        if np.max(np.abs(Pn - P)) < tol:
            P = Pn
            break
        P = Pn
    else:
        raise RuntimeError("Zaman iterasyonu yakınsamadı")
    Q = -np.linalg.solve(A0 @ P + A1, B)
    resid = np.max(np.abs(A0 @ P @ P + A1 @ P + A2))
    # Belirlilik: companion kalemi [[0,I],[-A2,-A1]] z = lam [[I,0],[0,A0]] z
    I, Z = np.eye(n), np.zeros((n, n))
    F = np.block([[Z, I], [-A2, -A1]])
    G = np.block([[I, Z], [Z, A0]])
    lam = la.eig(F, G, right=False)
    mod = np.abs(lam[np.isfinite(lam)])
    n_stable = int(np.sum(mod < 1 - 1e-9))
    n_unit = int(np.sum(np.abs(mod - 1) < 1e-9))
    return dict(P=P, Q=Q, resid=resid, n_stable=n_stable, n_unit=n_unit,
                max_eig_P=float(np.max(np.abs(np.linalg.eigvals(P)))), iters=it)


def irf(sol, shock, size, T=20):
    P, Q = sol["P"], sol["Q"]
    z = np.zeros((T, P.shape[0]))
    e = np.zeros(len(SHOCKS)); e[SX[shock]] = size
    z[0] = Q @ e
    for t in range(1, T):
        z[t] = P @ z[t - 1]
    return z
