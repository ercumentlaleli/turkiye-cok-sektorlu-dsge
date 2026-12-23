# Türkiye Çok Sektörlü Ağlı Genel Denge Modeli

Türkiye için küçük açık ekonomi Yeni Keynesyen DSGE modeli. Model 2006–2019 verisiyle Bayesçi yöntemle tahmin edilmiş,
yatırım, sermaye birikimi, finansal hızlandırıcı, borçlu tarafı kredi kanalı, banka sermayesi ve kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi ve dolarizasyon, kısmi güvenilirlik ve nominal ücret katılığı içerecek şekilde genişletilmiş, sektörel uydu denklemleri (Schorfheide-Sill-Kryshko, 2010) ve LP-IV ile doğrulanmış, ardından TÜİK 2023 girdi-çıktı
tablolarına dayalı 32 sektörlü bir ağ modeline genişletilmiştir (Bouakez-Cardia-Ruge-Murcia; Pasten-Schoenle-Weber çizgisi).

Depoda tüm kod, veri, sonuçlar, teknik not (Word) ve etkileşimli bir Streamlit arayüzü bulunur.

> **Uyarı: sonuçlar düzeltme öncesi denklemlere aittir.** Kodda aşağıdaki hatalar düzeltilmiş, ancak model henüz yeniden tahmin
> edilmemiştir. Bu dosyadaki sayılar, `model/` altındaki posterior tabloları, grafikler, `explorer_data.json` ve teknik not eski
> denklemlerle üretilmiştir. Canlı senaryo sayfası düzeltilmiş denklemleri eski posterior ortalamalarıyla çözer; bu nedenle şok
> gezgininden farklı sonuç verir. Kamu çarpanı, GSYH tepkileri, fedakârlık oranı ve yönetilen fiyat sonuçları yeniden tahminden önce kullanılmamalıdır.

## Denklem düzeltmeleri (yeniden tahmin bekliyor)

- **Mal piyasası dengesi:** y'nin katsayısı (1−α) yerine 1'dir: y = (1−α)·(cy·c + iy·inv + gy·g) + α·η·tt + α·y*. Yurt içi talebin α kadarı ithalata sızar (teknik not denklem 2). Yalnızca `tr_dsge3.py` ve `ms_model.py` düzeltilmiştir; arşiv niteliğindeki `tr_dsge.py` ve `tr_dsge2.py` aynı hatayı taşır.
- **Yönetilen fiyat / dolaylı vergi:** TÜFE ile yerli-ithal mal sepeti arasındaki düzey farkı yeni `pw` değişkeniyle izlenir (pw = pw(−1) + adm) ve reel kur, marjinal maliyet, sermaye kirası, sermaye getirisi ve yatırım malı göreli fiyatına girer. Kama çok yavaş erir (`kap_adm` = 0,01, kalibre).
- **Döviz borcu maliyeti:** Müdahale, rezerv ve dolarizasyonun kur primine etkisi (`prx`) firmaların döviz borcu maliyetine de girer.
- **Çok sektörlü model:** Verimlilik şoku sektörün katma değer payıyla çarpılır; kamu tüketimi (`g`) sektörlere girdi-çıktı tablosundaki devlet tüketimi paylarıyla dağılır.
- **Gözlem denklemleri:** Kredi/GSYH'ye göreli fiyat terimi (α·s + pw) eklenmiştir. Rejim değişkenli modelde anket beklentisi rejim geçiş olasılıklarıyla hesaplanır.

## Streamlit arayüzü

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

| Sayfa | İçerik |
|---|---|
| Şok gezgini | 8 makro ve 32 sektörel şokun sektörel fiyat/üretim ve makro tepkileri. Ağsız modelle karşılaştırma ve CSV indirme içerir. |
| Senaryo analizi | Para politikası kuralı (φπ, ρᵢ, φe, φΔy), girdi-çıktı ağı ve sektörel fiyat katılıkları değiştirilerek 183 denklemli model canlı çözülür. Sonuç temel senaryoyla karşılaştırılır. |
| Model sonuçları | Kalibrasyon, Bayesçi tahmin, dönem karşılaştırması, SSK, LP-IV ve çok sektörlü model grafik ve tabloları |
| Metodoloji | Özet ve teknik notların indirilmesi |

## Klasör yapısı

```
streamlit_app.py          Uygulama giriş noktası (sayfa menüsü)
app_utils.py              Ortak grafik ve veri fonksiyonları
pages/                    Uygulama sayfaları
model/
  tr_dsge.py, tr_dsge2.py Toplulaştırılmış DSGE'nin önceki sürümleri (v1 kalibre, v2: 23 denklem, 8 şok)
  tr_dsge3.py             Tahmin edilen model (v6: v5'e banka sermayesi/kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi/dolarizasyon, melez beklenti ve nominal ücret blokları eklenmiştir; bloklar anahtarlıdır, tümü kapalıyken model v5'tir (mal piyasası düzeltmesi hariç); 55 denklem, 19 şok)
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
  ms_model.py             32 sektörlü ağlı model (183 denklem)
  ms_experiments.py       Karşı-olgusal deneyler ve gezgin verisi (explorer_data.json)
  msdsge.py, step_ms.py, ms_results.py  Markov rejim değişkenli DSGE (2006–2026; Farmer-Waggoner-Zha çözümü, Kim filtresi)
  data/                   EVDS ve dış veriler (financial.csv: reel yatırım ve ticari kredi faizi), data/io/ altında TÜİK girdi-çıktı tabloları
docs/                     Teknik not (71 sayfa) ve şok tanımlaması eki (Word)
```

## Yeniden üretim sırası

Komutlar depo kökünden çalıştırılır; betikler çalışma klasörünü `model/` olarak ayarlar, dosya bağımsız değişkenleri bu klasöre göredir.

0. `python model/lp_bank.py`: kredi ve banka değişkenlerinin LP-IV tepkileri (`lp_bank.json`, tahminde LP-IV hedefi olarak kullanılır).
1. `python model/step1.py mode post` (önceki posteriordan başlatılan mod; ana mod olarak `s1_mode.json`'a kopyalanır), ardından dört zincir için `python model/step1.py chain <1-4> 68000` (kesinti olursa `python model/step1.py cont <tohum> <toplam>` ile sürdürülür) ve `python model/s1_results.py`: tahmin ve sonuçlar. Bu adım uzun sürer, MCMC zincirleri `.gitignore`'dadır. Depoda inceltilmiş posterior çekilişler (`s1_draws.npy`) bulunur. `python model/lp_fit.py` model ve LP-IV tepkilerini karşılaştırır; `python model/v6_results.py` v6 bloklarının şoklarını ve güvenilirlik karşı-olgusalını üretir. v6 ek verileri `python model/fetch_v6.py` ile indirilir (`EVDS_API_KEY` gerekir).
2. `python model/step2.py mode`, ardından `python model/step2.py chain 2023Q3 <1-3> 60000` ve `python model/s2_results.py`: dönem karşılaştırması. Zincirler `.gitignore`'dadır; `s2_results.py` bunları ısınma sonrası 10'da bir inceltip `s2_draws.npy`'ye yazar ve depodaki bu dosyayla da çalışır.
3. `python model/ssk.py` ve ardından `python model/ssk_fig.py`: sektörel uydu denklemleri.
4. `python model/lpiv.py` ve ardından `python model/compare.py`: LP-IV sağlaması.
5. Sırayla `python model/parse_io.py`, `io_agg.py`, `network.py`, `calvo_est.py`, `ms_experiments.py`, `ms_bands.py`: çok sektörlü model ve belirsizlik bantları.
6. `python model/step_ms.py mode post ms_mode_v5.json` (v5 rejim değişkenli modundan başlar), dört zincir için `python model/step_ms.py chain <1-4> 20000` (kesinti olursa `python model/step_ms.py cont <tohum> <ek çekiliş>` ile sürdürülür), son olarak `python model/ms_results.py`: rejim değişkenli tahmin. `ms_results.py` ilk 8.000 çekilişi atar. Zincirler `.gitignore`'dadır; inceltilmiş çekilişler `ms_draws.npy`'dedir.

## Başlıca sonuçlar (model v6)

- **Para politikası (+1 puan faiz):** GSYH etki anında %0,29 düşer, etki 3. çeyrekte %0,79 ile zirve yapar ve 8. çeyrekte %0,37'dir (LP-IV %2,6). Yıllık TÜFE enflasyonu etki anında 0,9 puan düşer. Çok sektörlü modelde TÜFE düzeyi 4 çeyrekte %0,44, 8 çeyrekte %0,72 düşer; 8 çeyreklik kümülatif GSYH kaybı %7,3'tür. v6'da beklentilerin büyük kısmı geriye dönük olduğundan dezenflasyon v5'e göre daha yavaş ve daha maliyetlidir.
- **Güvenilirlik (v6):** Beklentilerin yalnızca yaklaşık üçte biri rasyoneldir (ω ≈ 0,33; %90 aralık 0,19–0,49); kalanı geçmiş enflasyondan öğrenilen algılanan enflasyona bağlıdır (kazanç ≈ 0,13). Blok tek başına log posterioru yaklaşık 19 puan artırır. Tam güvenilirlik karşı-olgusalında faiz şokunun fedakârlık oranı 4,7'den 2,3'e iner. 2023Ç3–2026Ç2 tahmininde güvenilir pay 0,83'e (0,66–0,96) yükselir ve faiz şokunun 8 çeyreklik GSYH maliyeti 5,1'den 1,3 yüzde-çeyreğe iner.
- **Banka sermayesi ve kredi arzı (v6):** Kalıcı kredi arzı (standart) şoku (ρ ≈ 0,89) 1 standart sapmada ankette standartları 4. çeyrekte net 9 puan sıkılaştırır, reel krediyi 8. çeyrekte %1,1, GSYH'yi %0,6 düşürür. Banka sermayesi şokunun etkisi küçüktür; bankaların sermaye kısıtı bağlayıcı görünmez (LP-IV testiyle uyumlu). Faiz şokunun kendisi ankette görülen kalıcı sıkılaşmayı tetiklemez; LP-IV'deki gecikmeli büyük kredi ve üretim kayıpları yakalanamamaktadır.
- **Makroihtiyati araç (v6):** Gözlenemeyen tek araç olarak modellenmiştir; kredi büyümesine sistematik tepkisi zayıftır (φ ≈ 0,035), etkisi kredi arzı şokuna benzer ancak daha geçicidir.
- **Maliye (v6):** Hanehalklarının yaklaşık %19'u elden ağza tüketir; kamu tüketimi çarpanı etki anında yaklaşık 1,2'dir. Yönetilen fiyat ve dolaylı vergi şoku 4 çeyrek ufkunda TÜFE dalgalanmasının %38'ini açıklar; geçici fiyat şoklarını yerli maliyet şoku yerine bu şok üstlenir ve yerli fiyat katılığı 0,88'den 0,66'ya iner.
- **Döviz müdahalesi ve dolarizasyon (v6):** 1 standart sapmalık sterilize satış (çeyreklik GSYH'nin %1,4'ü) TL'yi etki anında yalnızca %0,08 değerlendirir; rezerv kaybı risk primini artırdığından reel kur 4. çeyrekte temelin %0,19 üzerine çıkar. Dolarizasyon beklenen enflasyona tepki verir; makro etkisi küçüktür.
- **Nominal ücretler (v6):** Ücret katılığı θW ≈ 0,62, geçmiş enflasyona endeksleme ιW ≈ 0,36 (2023–26'da 0,64). 1 standart sapmalık asgari ücret şoku yıllık enflasyonu etki anında 0,38 puan artırır, GSYH'yi 8. çeyrekte %0,9 düşürür.
- **Şokların payı (4 çeyrek):** TÜFE dalgalanmasının %38'i yönetilen fiyat ve dolaylı vergi, %34'ü kur primi, %8'i para politikası, %6'sı Brent şoklarından gelir. GSYH'de yatırım etkinliği %31, net servet (finansal) %23, yurt içi talep %13, para politikası %8 paya sahiptir.
- **Kur primi ve döviz borcu:** Firma borcunun yaklaşık %33'ü döviz cinsidir; 1 standart sapmalık kur primi şokunda GSYH zirve etkisi −%0,61, yatırım −%4,4'tür.
- **2023–2026 rejimi:** Yerli fiyat katılığı 0,66'dan 0,51'e düşer, faiz düzleştirmesi 0,81'den 0,60'a iner, faiz şokunun oynaklığı yaklaşık 7 katına çıkar; faiz şokunun etki anındaki yıllık dezenflasyon etkisi 0,7 puandır (2006–19'da 0,9).
- **Rejim değişkenli tahmin (2006–2026, v6):** Yüksek enflasyon fiyatlama rejimi 2022Ç1'de başlar ve örneklemin sonuna (2026Ç2) kadar olasılık 1 ile sürer: bu rejimde yerli fiyat katılığı 0,66'dan 0,54'e (%90 aralık 0,40–0,65) iner, yerli maliyet şoku oynaklığı belirgin biçimde artar, politika faizi enflasyona göre düşük kalır. v5'te bu rejim 2023Ç4'te sona eriyordu; v6'da beklentilerin bir kısmı geriye dönük olduğundan sıkılaştırma sonrası süren yüksek enflasyon ve ücret artışları bu rejimde sınıflanır (2023–26 alt dönem tahminindeki θH ≈ 0,51 ile tutarlı). Posterior tek tepelidir. İkinci politika rejiminde enflasyona tepki 1,45'ten 0,83'e düşer (Taylor ilkesinin sınırında veya altında), faiz şoku oynaklığı yaklaşık 6 katına çıkar; bu rejimin olasılığı 2021 sonu–2022 başında ve 2023Ç3 sonrasında 1'e yakındır. Dört zincir × 20.000 çekiliş (ilk 8.000 atılır); en yüksek R-hat 1,03. Kim filtresinde durum vektörü gözlem denklemlerinde kullanılan gecikmelerle sınırlandırılmıştır (olabilirlik aynı, yaklaşık 2,5 kat hız).
- **Fiyat katılığı heterojenliği:** Fedakârlık oranını yaklaşık %21 artırır. Girdi-çıktı ağının makro şoklara etkisi sınırlıdır; asıl rolü girdi sağlayıcı sektörlerdeki maliyet şoklarını büyütmesidir.
- **Doğrulama:** SSK ile LP-IV, faiz şokunun 4 çeyrekteki fiyat etkisinde sıralamada ρ = 0,52, işarette %96 uyumludur. LP-IV'deki gecikmeli GSYH etkisinin (8 çeyrekte −%2,6) zirvede yaklaşık üçte biri, 8. çeyrekte yedide biri v6 modelinde yakalanmaktadır.

## Modelleme notları

- **Gözlenenler (18):** GSYH, tüketim, yatırım, TÜFE, politika faizi, reel kur, Brent, AB-4 öncü göstergesi, ticari kredi faizi farkı, kredi/GSYH büyümesi (BIS), 12 ay sonrası TÜFE beklentisi (2013 sonrası), sanayide çalışılan saat başına üretim (2009 sonrası), işletme kredisi standartları (TCMB Banka Kredileri Eğilim Anketi); v6'da banka özkaynak/kredi oranı, reel devlet tüketimi, TCMB net döviz pozisyonu (çeyreklik GSYH'ye oranla değişim), döviz tevdiatı payı ve brüt ücret-maaş endeksi (2009 sonrası).
- **Bloklar ve anahtarlar:** `tr_dsge3.BASE` içindeki `v6_bank`, `v6_mpp`, `v6_fis`, `v6_fx`, `v6_exp`, `v6_wage` anahtarları blokları açıp kapatır; tümü 0 iken model, mal piyasası dengesi ve kredi gözlem denklemi düzeltmeleri dışında v5'tir. Bloklar önce ayrı ayrı, sonra birlikte tahmin edilmiştir.
- **LP-IV hedefleri:** Para politikası şokunun GSYH, yatırım, kredi, kredi standartları ve kredi faizi farkı üzerindeki LP-IV tepkileri (0, 2, 4, 6, 8. çeyrekler) tahmine endojen önsel olarak girer (Christiano-Trabandt-Walentin 2011).
- **Mod ve posterior:** 77 parametreli modelde posterior modu (log posterior −2187,2) yüksek fiyat katılığı ve küçük yönetilen fiyat şoku bölgesinde dar bir tepedir; zincirler bu tepeye dönmez, posterior kütlesi yönetilen fiyat şokunun büyük olduğu bölgededir. Raporlanan sonuçlar posterior çekilişlerine dayanır.
- **Döviz cinsi borç:** Girişimci borcunun ϕ kadarı döviz cinsidir (Céspedes-Chang-Velasco); TL'nin beklenmedik değer kaybı net serveti düşürür.
- **Posterior:** 2006–2019'da dört zincir × 68.000 çekiliş (ilk 10.000 atılır), en yüksek R-hat 1,035. 2023–2026'da üç zincir × 60.000 çekiliş; en yüksek R-hat 1,13 (yerli maliyet, yönetilen fiyat ve ücret şokları arasındaki ödünleşim). Önceki modellerin sonuçları `*_v3`, `*_v4` ve `*_v5` dosyalarında saklanır.
- **Belirsizlik bantları:** Şok gezgininde %68/%90 posterior bantları (`model/ms_bands.py`, 200 çekiliş). Çok sektörlü model QZ ile çözülür.
- **Para politikası kuralı:** Kural çıktı büyümesine tepki verir (φΔy).
- **Şok normalizasyonları:** Faiz +1 puan, kur primi TL reel %1 değer kaybı, Brent +%10; dış talep, yurt içi talep ve yerli maliyet şokları etki anında %1; yatırım etkinliği şoku bir çeyrek sonra %1; finansal şok dış finansman priminde yıllık +1 puan. v6 şokları 1 standart sapma olarak raporlanır.

## Sınırlar

- Model düşük trend enflasyon etrafında doğrusaldır. %50–85 enflasyonda fiyat değiştirme sıklığı ve Phillips eğrisinin eğimi değişir (Ascari 2004); doğrusal model bu dönemlerde kur geçişkenliğini ve dezenflasyon maliyetini yanlış ölçebilir. Trend enflasyonlu veya durum-bağımlı fiyatlamalı doğrusal olmayan çözüm önerilen sonraki adımdır.
- İşsizlik ve emek piyasası friksiyonları yoktur. Makroihtiyati araç gözlenmemekte, müdahale verisi swapları tam yansıtmamaktadır.
- LP-IV'deki gecikmeli büyük kredi ve üretim kayıpları v6'da da yakalanamamaktadır.
- Yabancı enflasyon sıfır varsayılmaktadır (yurt dışı fiyatlar dışsal ve sabit).
- 2023 sonrası dönem tahmini 12 gözleme dayanır; yalnızca yön bilgisi verir.
- LP-IV'de faiz şokunun etki anında zayıf bir price puzzle görülür.

## Veri kaynakları

- TCMB EVDS: GSYH, özel tüketim, devlet tüketimi, TÜFE, politika faizi, reel efektif kur, sektörel Yİ-ÜFE ve sanayi üretimi, mevduat bankaları kredileri ve mevduatları, bankacılık sektörü özkaynakları, TCMB analitik bilançosu, brüt ücret-maaş endeksi, Banka Kredileri Eğilim Anketi
- TÜİK: 2023 girdi-çıktı, ithalat kullanım ve ithalat girdi-çıktı tabloları
- OECD: AB-4 öncü göstergesi
- Brent petrol fiyatı (`model/data/foreign.csv`)

## Lisans ve atıf

Araştırma amaçlıdır. Sonuçlar resmi kurum görüşü değildir.
