"""v6 için ek veriler (TCMB EVDS API; EVDS_API_KEY ortam değişkeni gerekir) -> data/v6.csv (çeyreklik)

  g_real     : devletin nihai tüketimi, reel, mevsim ve takvim etkisinden arındırılmış (TÜİK)
  g_nom, y_nom : devlet tüketimi ve GSYH, cari fiyatlarla, mevsimsellikten arındırılmış
  bank_eq, bank_loans : bankacılık sektörü özkaynakları ve kredileri (çeyrek sonu)
  res_gross  : TCMB toplam rezervler (milyon ABD doları, çeyrek sonu)
  nfa_cb     : TCMB net döviz pozisyonu = dış varlıklar - toplam döviz yükümlülükleri (bin TL, çeyrek sonu)
  usdtry     : ABD doları alış kuru, çeyrek ortalaması ve çeyrek sonu
  dep_fx, dep_tot : mevduat bankaları döviz tevdiat hesapları ve toplam mevduat (çeyrek sonu)
  wage_nom   : brüt ücret-maaş endeksi, iş ekonomisi, mevsim ve takvim etkisinden arındırılmış (TÜİK, 2009 sonrası)
"""
import os, requests, pandas as pd
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
SERIES = {  # ad: (kod, toplulaştırma)
    "g_real": ("TP.GSYIH30.HY.P32", "avg"), "g_nom": ("TP.GSYIH20.HY.P32", "last"), "y_nom": ("TP.GSYIH20.HY.B1GQ", "last"),
    "bank_eq": ("TP.TOP.V28", "last"), "bank_loans": ("TP.TOP.T18", "last"),
    "res_gross": ("TP.AB.B6", "last"), "cb_fa": ("TP.AB.A02", "last"), "cb_fl": ("TP.AB.A10", "last"),
    "usdtry": ("TP.DK.USD.A.YTL", "avg"), "usdtry_end": ("TP.DK.USD.A.YTL", "last"),
    "dep_fx": ("TP.KM.F19", "last"), "dep_tot": ("TP.KM.F35", "last"),
    "wage_nom": ("TP.ISGGRDENDMTEA.BRTUC.BN", "avg"),
}

def get(code, agg):
    url = (f"https://evds3.tcmb.gov.tr/igmevdsms-dis/series={code}&startDate=01-01-2004&endDate=31-12-2026"
           f"&type=json&frequency=6&aggregationTypes={agg}")
    r = requests.get(url, headers={"key": os.environ["EVDS_API_KEY"]}, timeout=60); r.raise_for_status()
    it = r.json()["items"]; col = code.replace(".", "_")
    s = pd.Series({x["Tarih"].replace("-", ""): x.get(col) for x in it}, dtype="object")
    return pd.to_numeric(s, errors="coerce")

if __name__ == "__main__":
    df = pd.DataFrame({k: get(c, a) for k, (c, a) in SERIES.items()})
    df.index.name = "date"
    df["nfa_cb"] = df.pop("cb_fa") - df.pop("cb_fl")
    if (D / "v6.csv").exists():   # bu betiğin indirmediği sütunlar (ör. rr_blocked) korunur
        old = pd.read_csv(D / "v6.csv", index_col=0)
        for c in old.columns.difference(df.columns): df[c] = old[c]
    df.sort_index().to_csv(D / "v6.csv")
    print(df.sort_index().dropna(how="all").tail(3).T)
