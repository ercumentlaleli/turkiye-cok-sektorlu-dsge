# Türkiye Çok Sektörlü Ağlı Genel Denge Modeli

Türkiye için küçük açık ekonomi Yeni Keynesyen DSGE modeli. Model 2006–2019 verisiyle Bayesçi yöntemle tahmin edilmiş,
yatırım, sermaye birikimi, finansal hızlandırıcı, borçlu tarafı kredi kanalı, banka sermayesi ve kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi ve dolarizasyon, kısmi güvenilirlik ve nominal ücret katılığı içerecek şekilde genişletilmiş, sektörel uydu denklemleri (Schorfheide-Sill-Kryshko, 2010) ve LP-IV ile doğrulanmış, ardından TÜİK 2023 girdi-çıktı
tablolarına dayalı 32 sektörlü bir ağ modeline genişletilmiştir (Bouakez-Cardia-Ruge-Murcia; Pasten-Schoenle-Weber çizgisi).

Depoda tüm kod, veri, sonuçlar, teknik not (Word) ve etkileşimli bir Streamlit arayüzü bulunur.

## Streamlit arayüzü

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

| Sayfa | İçerik |
|---|---|
| Şok gezgini | 8 makro ve 32 sektörel şokun sektörel fiyat/üretim ve makro tepkileri. Ağsız modelle karşılaştırma ve CSV indirme içerir. |
| Senaryo analizi | Para politikası kuralı (φπ, ρᵢ, φe, φΔy), girdi-çıktı ağı ve sektörel fiyat katılıkları değiştirilerek 181 denklemli model canlı çözülür. Sonuç temel senaryoyla karşılaştırılır. |
| Model sonuçları | Kalibrasyon, Bayesçi tahmin, dönem karşılaştırması, SSK, LP-IV ve çok sektörlü model grafik ve tabloları |
| Metodoloji | Özet ve teknik notların indirilmesi |

## Klasör yapısı

```
streamlit_app.py          Uygulama giriş noktası (sayfa menüsü)
app_utils.py              Ortak grafik ve veri fonksiyonları
pages/                    Uygulama sayfaları
model/
  tr_dsge.py, tr_dsge2.py Toplulaştırılmış DSGE'nin önceki sürümleri (v1 kalibre, v2: 23 denklem, 8 şok)
  tr_dsge3.py             Tahmin edilen model (v6: v5'e banka sermayesi/kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi/dolarizasyon, melez beklenti ve nominal ücret blokları eklenmiştir; bloklar anahtarlıdır, tümü kapalıyken model v5'tir; 53 denklem, 19 şok)
  dsge_est.py             Kalman filtresi, düzleştirici, posterior mod, RWMH, R-hat
  step1.py / s1_results.py  Genişletilmiş model tahmini (18 gözlenen, LP-IV etki-tepki hedefli) ve sonuçları
  v6_results.py           v6 bloklarının şoklarına etki-tepkiler ve güvenilirlik karşı-olgusalı
  fetch_v6.py             v6 ek verileri (EVDS API: banka özkaynak/kredi, devlet tüketimi, TCMB net döviz pozisyonu, döviz tevdiatı, ücret endeksi)
  lp_bank.py, lp_fit.py   Banka kanalı LP-IV testi (kredi, anket) ve model–LP-IV etki-tepki karşılaştırması
  step2.py / s2_results.py  2023Ç3–2026Ç2 kısmi yeniden tahmin
  ssk.py, ssk_fig.py      SSK uydu denklemleri (25 NACE-2 sektörü)
  lpiv.py, compare.py     LP-IV sağlaması ve ağ testi
  parse_io.py, io_agg.py, network.py  TÜİK girdi-çıktı tablosu işleme (64 → 32 sektör), Leontief ölçüleri
  calvo_est.py            Sektörel Calvo parametresi tahmini
  ms_model.py             32 sektörlü ağlı model (181 denklem)
  ms_experiments.py       Karşı-olgusal deneyler ve gezgin verisi (explorer_data.json)
  msdsge.py, step_ms.py, ms_results.py  Markov rejim değişkenli DSGE (2006–2026; Farmer-Waggoner-Zha çözümü, Kim filtresi)
  data/                   EVDS ve dış veriler (financial.csv: reel yatırım ve ticari kredi faizi), data/io/ altında TÜİK girdi-çıktı tabloları
docs/                     Teknik not (65 sayfa) ve şok tanımlaması eki (Word)
```

## Yeniden üretim sırası

Komutlar depo kökünden çalıştırılır; tüm yollar `model/` klasörüne göredir.

0. `python model/lp_bank.py`: kredi ve banka değişkenlerinin LP-IV tepkileri (`lp_bank.json`, tahminde LP-IV hedefi olarak kullanılır).
1. `python model/step1.py mode post` (önceki posteriordan başlatılan mod; ana mod olarak `s1_mode.json`'a kopyalanır), ardından dört zincir için `python model/step1.py chain <1-4> 80000` ve `python model/s1_results.py`: tahmin ve sonuçlar. Bu adım uzun sürer, MCMC zincirleri `.gitignore`'dadır. Depoda inceltilmiş posterior çekilişler (`s1_draws.npy`) bulunur. `python model/lp_fit.py` model ve LP-IV tepkilerini karşılaştırır; `python model/v6_results.py` v6 bloklarının şoklarını ve güvenilirlik karşı-olgusalını üretir. v6 ek verileri `python model/fetch_v6.py` ile indirilir (`EVDS_API_KEY` gerekir).
2. `python model/step2.py mode`, ardından `python model/step2.py chain 2023Q3 <1-4> 60000` ve `python model/s2_results.py`: dönem karşılaştırması. Zincirler `.gitignore`'dadır; `s2_results.py` bunları ısınma sonrası 10'da bir inceltip `s2_draws.npy`'ye yazar ve depodaki bu dosyayla da çalışır.
3. `python model/ssk.py` ve ardından `python model/ssk_fig.py`: sektörel uydu denklemleri.
4. `python model/lpiv.py` ve ardından `python model/compare.py`: LP-IV sağlaması.
5. Sırayla `python model/parse_io.py`, `io_agg.py`, `network.py`, `calvo_est.py`, `ms_experiments.py`, `ms_bands.py`: çok sektörlü model ve belirsizlik bantları.
6. `python model/step_ms.py mode post`, dört zincir için `python model/step_ms.py chain <1-4> 16000` ve ardından `python model/step_ms.py cont <1-4> 16000` (zincirleri 32.000 çekilişe uzatır), son olarak `python model/ms_results.py`: rejim değişkenli tahmin. `ms_results.py` ilk 8.000 çekilişi atar. Zincirler `.gitignore`'dadır; inceltilmiş çekilişler `ms_draws.npy`'dedir.

## Başlıca sonuçlar

- **Para politikası (+1 puan faiz):** Toplulaştırılmış v5 modelinde GSYH etki anında %0,32 düşer, etki 3. çeyrekte %0,78 ile zirve yapar ve 8. çeyrekte %0,44'tür (LP-IV %2,6). Reel kredi 3. çeyrekte %0,6 düşer (v4'te artıyordu; LP-IV 8. çeyrekte −%4,4). Çok sektörlü modelde TÜFE düzeyi 4 çeyrekte %0,93, 8 çeyrekte %1,20 düşer; 8 çeyreklik kümülatif GSYH kaybı %3,1'dir.
- **Kredi kanalı (LP-IV testi):** Faiz şokundan sonra bankalar kredi standartlarını sermaye veya fonlama kısıtı nedeniyle değil, kötüleşen beklentiler ve teminat riski nedeniyle kademeli sıkılaştırır; kredi faizi farkı ilk yıl değişmez, reel kredi 8. çeyrekte %4,4 düşer. Bu nedenle banka bilançosu yerine borçlu tarafı kredi kanalı güçlendirilmiştir: dış finansman primi gecikmeli ve beklentiye duyarlıdır (v4), yatırımın yaklaşık %26'sı (0,13–0,40) kredi kısıtlı firmalarca yapılır ve bu firmaların kredi limiti teminat değeri, net servet ve kredi standartlarına bağlıdır (v5).
- **Kredi stoku tanımı (v5):** Üç tanım mod düzeyinde karşılaştırıldı: kısıtsız firma borcu (varlık − net servet) ile kısıtlı firma kredisinin ağırlıklı toplamı (log posterior −1608,3), v4 tanımı (−1610,5) ve yatırım akımıyla biriken, döviz cinsi kısmı kurla değerlenen stok (−1628,9). Akım tanımı LP-IV tepkisinin şekline uysa da kredi/GSYH serisine belirgin biçimde kötü uyduğu için karma tanım seçildi. Miktar kanalı kredinin yönünü düzeltir, ancak gecikmeli ve büyük kredi ve üretim kayıplarını açıklamaz.
- **Şokların payı (4 çeyrek):** TÜFE dalgalanmasının %41'i kur primi, %38'i yerli maliyet, %8'i para politikası şoklarından gelir. GSYH'de yatırım etkinliği %30, yurt içi talep %21, yerli maliyet %18, net servet (finansal) %12, para politikası %7 paya sahiptir; yatırımda net servet şokunun payı %47'dir.
- **Kur primi ve döviz borcu:** Firma borcunun yaklaşık %36'sı döviz cinsidir; bu kanalla kur primi şoku daraltıcıdır (1 standart sapmalık şokta GSYH zirve etkisi −%0,79, yatırım −%4,7).
- **2023–2026 rejimi:** Yerli fiyat katılığı 0,88'den 0,57'ye düşer, yerli maliyet şoklarının oynaklığı yaklaşık 2,5 katına çıkar; faiz şokunun etki anındaki yıllık dezenflasyon etkisi yaklaşık 0,7 puandır (2006–19'da 1,4).
- **Rejim değişkenli tahmin (2006–2026, v5):** Yüksek enflasyon fiyatlama rejimi 2022Ç1–2023Ç3 dönemiyle sınırlıdır: fiyat katılığı 0,88'den 0,80'e (%90 aralık 0,63–0,89) iner, yerli maliyet şoku oynaklığı yaklaşık 4 katına çıkar, politika faizi enflasyona göre belirgin biçimde düşük kalır. 2023Ç4'ten itibaren fiyatlama normal rejime döner. Posterior bu rejimin fiyat katılığında iki tepelidir (0,84 ve 0,68; çekilişlerin yaklaşık %29'u ikinci tepede), ancak iki tepe aynı rejim kronolojisini verir; v4'teki, yüksek enflasyon rejiminin 2026'ya kadar sürdüğü alternatif mod v5'te görülmez. İkinci politika rejiminde enflasyona tepki 1,54'ten 1,02'ye düşer (Taylor ilkesinin sınırı), faiz şoku oynaklığı yaklaşık 3,5 katına çıkar. Bu rejimin olasılığı 2021Ç4–2022Ç3 ve 2023Ç3–2026Ç2 dönemlerinde 1'e yakındır; rejim politikanın yönünü değil, kurala göre davranışını ölçer. Faiz +1 puan şoku çeyreklik TÜFE enflasyonunu etki anında normal fiyatlamada 0,35–0,36 puan, yüksek enflasyon rejiminde 0,38–0,42 puan düşürür. Çeyreklik GSYH büyümesi etki anında yaklaşık 0,3 puan düşer ve bir yıl içinde sıfıra döner. Dört zincir × 32.000 çekiliş; en yüksek R-hat 1,04.
- **Fiyat katılığı heterojenliği:** Fedakârlık oranını yaklaşık %50 artırır (2,63'e karşı 1,72). Girdi-çıktı ağının makro şoklara etkisi sınırlıdır; asıl rolü girdi sağlayıcı sektörlerdeki maliyet şoklarını büyütmesidir.
- **Doğrulama:** SSK ile LP-IV, faiz şokunun 4 çeyrekteki fiyat etkisinde sıralamada ρ = 0,52, işarette %96 uyumludur; sanayi üretiminde 8 çeyrekte sıralama da örtüşür (ρ = 0,40). LP-IV'deki gecikmeli GSYH etkisinin (8 çeyrekte −%2,6) zirvede yaklaşık üçte biri, 8. çeyrekte altıda biri v5 modelinde yakalanmaktadır.

## Modelleme notları

- **Gözlenenler (13):** GSYH, tüketim, yatırım, TÜFE, politika faizi, reel kur, Brent, AB-4 öncü göstergesi, ticari kredi faizi farkı, kredi/GSYH büyümesi (BIS), 12 ay sonrası TÜFE beklentisi (2013 sonrası), sanayide çalışılan saat başına üretim (2009 sonrası) ve TCMB Banka Kredileri Eğilim Anketi'nde işletme kredisi standartları.
- **LP-IV hedefleri:** Para politikası şokunun GSYH, yatırım, kredi, kredi standartları ve kredi faizi farkı üzerindeki LP-IV tepkileri (0, 2, 4, 6, 8. çeyrekler) tahmine endojen önsel olarak girer (Christiano-Trabandt-Walentin 2011).
- **Verimlilik şoku:** Saat başına sanayi verimliliğiyle tanımlanır. İstihdam verisi işsizlik kanalı olmayan modelde GSYH dalgalanmasının %82'sini verimlilik şokuna yüklediği için kullanılmamıştır.
- **Döviz cinsi borç:** Girişimci borcunun ϕ kadarı döviz cinsidir (Céspedes-Chang-Velasco); TL'nin beklenmedik değer kaybı net serveti düşürür.
- **Posterior:** 2006–2019'da dört zincir × 60.000 çekiliş, tüm R-hat ≤ 1,03. 2023–2026'da tüm R-hat ≤ 1,02. Önceki modellerin sonuçları `*_v3` ve `*_v4` dosyalarında saklanır.
- **Belirsizlik bantları:** Şok gezgininde %68/%90 posterior bantları (`model/ms_bands.py`, 200 çekiliş). Çok sektörlü model QZ ile çözülür.
- **Para politikası kuralı:** Kural çıktı büyümesine tepki verir (φΔy).
- **Şok normalizasyonları:** Faiz +1 puan, kur primi TL reel %1 değer kaybı, Brent +%10; dış talep, yurt içi talep ve yerli maliyet şokları etki anında %1; yatırım etkinliği şoku (yatırım önceden planlandığı için) bir çeyrek sonra %1; finansal şok dış finansman priminde yıllık +1 puan.

## Sınırlar

- Modelde banka sermayesi kısıtı (LP-IV testinde veride bulunmadı), kredi miktarı kanalı (teminat kısıtı veya tayınlama), işsizlik ve maliye politikası yoktur. Modelde reel kredi faiz şokuyla düşmez; gecikmeli üretim etkisinin bir kısmı eksik kalır.
- Yabancı enflasyon sıfır varsayılmaktadır (yurt dışı fiyatlar dışsal ve sabit).
- 2023 sonrası dönem tahmini 12 gözleme dayanır; yalnızca yön bilgisi verir.
- LP-IV'de faiz şokunun etki anında zayıf bir price puzzle görülür.

## Veri kaynakları

- TCMB EVDS: GSYH, özel tüketim, TÜFE, politika faizi, reel efektif kur, sektörel Yİ-ÜFE ve sanayi üretimi, mevduat bankaları kredileri, Banka Kredileri Eğilim Anketi
- TÜİK: 2023 girdi-çıktı, ithalat kullanım ve ithalat girdi-çıktı tabloları
- OECD: AB-4 öncü göstergesi
- Brent petrol fiyatı (`model/data/foreign.csv`)

## Lisans ve atıf

Araştırma amaçlıdır. Sonuçlar resmi kurum görüşü değildir.
