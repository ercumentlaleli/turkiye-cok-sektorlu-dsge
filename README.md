# Türkiye Çok Sektörlü Ağlı Genel Denge Modeli

Türkiye için küçük açık ekonomi Yeni Keynesyen DSGE modeli. Model 2006–2019 verisiyle Bayesçi yöntemle tahmin edilmiş,
yatırım, sermaye birikimi, finansal hızlandırıcı, borçlu tarafı kredi kanalı, banka sermayesi ve kredi arzı, makroihtiyati araç, maliye, döviz müdahalesi ve dolarizasyon, kısmi güvenilirlik ve nominal ücret katılığı içerecek şekilde genişletilmiş, sektörel uydu denklemleri (Schorfheide-Sill-Kryshko, 2010) ve LP-IV ile doğrulanmış, ardından TÜİK 2023 girdi-çıktı
tablolarına dayalı 32 sektörlü bir ağ modeline genişletilmiştir (Bouakez-Cardia-Ruge-Murcia; Pasten-Schoenle-Weber çizgisi).

Depoda tüm kod, veri, sonuçlar, teknik not (Word) ve etkileşimli bir Streamlit arayüzü bulunur.

> Aşağıdaki denklem düzeltmelerinden sonra tüm tahminler, sonuçlar ve teknik not (Bölüm 1.4) yenilendi. Düzeltme öncesi özetler
> `*_v6a` dosyalarındadır.

## Denklem düzeltmeleri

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
1. `python model/step1.py mode` (çok başlangıçlı BFGS), `python model/step1.py pilot <1-4> 20000`, `python model/step1.py cov` (öneri kovaryansı), ardından dört zincir için `python model/step1.py chain <1-4> 150000` (kesinti olursa `python model/step1.py cont <tohum> <toplam>` ile sürdürülür) ve `python model/s1_results.py`: tahmin ve sonuçlar. Dört çekirdekte zincirler yaklaşık 1 saat sürer (`OPENBLAS_NUM_THREADS=1` önerilir); zincirler `.gitignore`'dadır, depoda inceltilmiş posterior çekilişler (`s1_draws.npy`) bulunur. `python model/lp_fit.py` model ve LP-IV tepkilerini karşılaştırır; `python model/v6_results.py` v6 bloklarının şoklarını ve güvenilirlik karşı-olgusalını üretir. v6 ek verileri `python model/fetch_v6.py` ile indirilir (`EVDS_API_KEY` gerekir).
2. `python model/step2.py mode`, `python model/step2.py pilot 2023Q3 <1-4> 40000`, `python model/step2.py cov`, `python model/step2.py chain 2023Q3 <1-4> 250000 0.40` ve `python model/s2_results.py`: dönem karşılaştırması.
3. `python model/ssk.py full` ve ardından `python model/ssk_fig.py`: sektörel uydu denklemleri.
4. `python model/lpiv.py` ve ardından `python model/compare.py`: LP-IV sağlaması.
5. Sırayla `python model/parse_io.py`, `io_agg.py`, `network.py`, `calvo_est.py`, `ms_experiments.py`, `ms_bands.py`: çok sektörlü model ve belirsizlik bantları.
6. `python model/step_ms.py mode` (çok başlangıçlı BFGS), `python model/step_ms.py pilot <1-4> <çekiliş>`, `python model/step_ms.py cov`, dört zincir için `python model/step_ms.py chain <1-4> 38000 0.33` (dört çekirdekte yaklaşık 2 saat; `python model/step_ms.py cont <tohum> <ek çekiliş> 0.33` ile uzatılır), son olarak `python model/ms_results.py`: rejim değişkenli tahmin. `ms_results.py` ilk 8.000 çekilişi atar. Zincirler `.gitignore`'dadır; inceltilmiş çekilişler `ms_draws.npy`'dedir.
7. Her başlangıç çeyreği için `python model/forecast_eval.py mode <T> <0|1>` (ör. `mode 2023Q4 0`; 20 arama, dört çekirdekte yaklaşık 40 dakika), ardından `python model/forecast_eval.py run`: 2024–2026 örneklem dışı tahmin performansı (`run 600 dusuk`: ikinci tepeyle duyarlılık). Komutların sonuna `v7` eklenirse deneysel v7 modeli çalışır; `forecast_eval.py compare` iki modeli karşılaştırır.

## Başlıca sonuçlar (model v6)

- **Para politikası (+1 puan faiz):** GSYH etki anında %0,18 düşer, etki 3–4. çeyrekte %0,58 ile zirve yapar ve 8. çeyrekte %0,34'tür (LP-IV %2,6). Yıllık TÜFE enflasyonu etki anında yaklaşık 1,5 puan düşer. Çok sektörlü modelde TÜFE düzeyi 4 çeyrekte %0,56, 8 çeyrekte %0,83 düşer; 8 çeyreklik kümülatif GSYH kaybı %5,6'dır.
- **Güvenilirlik:** Beklentilerin yaklaşık üçte biri rasyoneldir (ω ≈ 0,31); kalanı geçmiş enflasyondan öğrenilen algılanan enflasyona bağlıdır (kazanç ≈ 0,17). Tam güvenilirlik karşı-olgusalında faiz şokunun fedakârlık oranı (8 çeyreklik birikimli GSYH kaybı / fiyat düzeyi düşüşü) 2,9'dan 1,7'ye iner. 2023Ç3–2026Ç2 tahmininde ω 0,91'e (0,80–0,98) yükselir, 8 çeyreklik GSYH maliyeti 3,7'den 0,9 yüzde-çeyreğe iner.
- **Banka sermayesi ve kredi arzı:** Kalıcı kredi arzı (standart) şoku (ρ ≈ 0,88) 1 standart sapmada ankette standartları 4. çeyrekte net 10 puan sıkılaştırır, reel krediyi 8. çeyrekte %1,1, GSYH'yi 4. çeyrekte %0,4 düşürür. Faiz şokunun kendisi ankette görülen kalıcı sıkılaşmayı tetiklemez; LP-IV'deki gecikmeli büyük kredi ve üretim kayıpları yakalanamamaktadır.
- **Makroihtiyati araç:** Gözlenemeyen tek araç olarak modellenmiştir; kredi büyümesine sistematik tepkisi zayıftır (φ ≈ 0,03).
- **Maliye:** Hanehalklarının yaklaşık %22'si elden ağza tüketir; kamu tüketimi çarpanı etki anında 0,81'dir (%90 aralık 0,74–0,89). Yönetilen fiyat ve dolaylı vergi şoku 4 çeyrek ufkunda TÜFE dalgalanmasının %21'ini açıklar. Yerli fiyat katılığı θH ≈ 0,70'tir (v5'te 0,88).
- **Döviz müdahalesi ve dolarizasyon:** 1 standart sapmalık sterilize satış (çeyreklik GSYH'nin %1,5'i) TL'yi etki anında yalnızca %0,08 değerlendirir; rezerv kaybı risk primini artırdığından reel kur 4. çeyrekte temelin %0,17 üzerine çıkar.
- **Nominal ücretler:** Ücret katılığı θW ≈ 0,69, geçmiş enflasyona endeksleme ιW ≈ 0,32'dir (2023–26'da 0,61). 1 standart sapmalık asgari ücret şoku yıllık enflasyonu 4. çeyrekte 0,24 puan artırır. Etki anında enflasyon 0,14 puan düşer: yerli fiyatlar artar, ancak model TL'yi anında değerlendirdiğinden ithal fiyatlar daha çok düşer. Bu işaret η ve θF'ye duyarlıdır, güvenilir sayılmamalıdır.
- **Şokların payı (4 çeyrek):** TÜFE dalgalanmasının %40'ı kur primi, %21'i yönetilen fiyat ve dolaylı vergi, %15'i para politikası, %8'i Brent, %7'si yerli maliyet şoklarından gelir. GSYH'de yatırım etkinliği %27, yurt içi talep %21, net servet (finansal) %15, kur primi %9, para politikası %7 paya sahiptir.
- **Kur primi ve döviz borcu:** Firma borcunun yaklaşık %35'i döviz cinsidir; 1 standart sapmalık kur primi şokunda GSYH zirve etkisi −%0,66, yatırım −%4,7'dir.
- **2023–2026 dönemi:** Yerli fiyat katılığı 0,70'ten 0,41'e (0,24–0,58) düşer, faiz düzleştirmesi 0,80'den 0,58'e iner, faiz şokunun oynaklığı yaklaşık 7 katına çıkar; faiz şokunun etki anındaki yıllık dezenflasyon etkisi 1,0 puandır (2006–19'da 1,6).
- **Rejim değişkenli tahmin (2006–2026, v6):** Yüksek enflasyon fiyatlama rejimi 2022Ç1'de başlar ve örneklemin sonuna (2026Ç2) kadar olasılık 1 ile sürer. Bu rejimde yerli fiyat katılığı 0,70'ten 0,20'ye iner (posterior ortalaması; medyan 0,14, %90 aralık 0,07–0,51); düzeltme öncesi denklemlerde 0,54'tü. Düzey belirsizdir, çünkü posterior iki tepelidir: kütlenin yaklaşık %84'ü çok düşük katılık ve daha küçük maliyet şokları (θH ≈ 0,15; oynaklık ≈ 2,4), %16'sı orta düzey katılık ve büyük maliyet şokları (θH ≈ 0,47; oynaklık ≈ 6,4) bölgesindedir. 2023–26 alt dönem tahmini de θH ≈ 0,41 verir; katılığın düştüğü sonucu ortaktır, ne kadar düştüğü değildir. İkinci politika rejiminde enflasyona tepki 1,45'ten 0,84'e düşer (1'in altında olma olasılığı %91), faiz şoku oynaklığı yaklaşık 6 katına çıkar; bu rejimin olasılığı 2021Ç4–2022Ç1'de ve 2023Ç3 sonrasında 1'e yakındır, 2018Ç3–2020'de belirsizdir (0,5–0,9). Faiz +1 puan çeyreklik TÜFE enflasyonunu etki anında normal fiyatlama rejiminde 0,37, yüksek enflasyon rejiminde 0,73 puan düşürür (sistematik politika). Normal rejimin parametreleri 2006–2019 tahmininden sabit alınır.
- **Fiyat katılığı heterojenliği:** Fedakârlık oranını yalnızca yaklaşık %3 artırır (düzeltme öncesi denklemlerde %21). Girdi-çıktı ağının makro şoklara etkisi sınırlıdır; asıl rolü girdi sağlayıcı sektörlerdeki maliyet şoklarını büyütmesidir. "Ağsız" karşı-olgusal ara girdiyi kaldırmaz, ortalama yerli fiyata bağlar.
- **Doğrulama:** SSK ile LP-IV, faiz şokunun 4 çeyrekteki fiyat etkisinde sıralamada ρ = 0,57, işarette %96 uyumludur. LP-IV'deki gecikmeli GSYH etkisinin (8 çeyrekte −%2,6) zirvede yaklaşık beşte biri, 8. çeyrekte sekizde biri modelde yakalanmaktadır. LP-IV bağımsız bir sınama değildir: araç aynı veriden üretilen regresyon artığıdır ve aynı tepkiler 2006–2019 tahminine hedef olarak girer.
- **Tahmin performansı (2024Ç1–2026Ç2, örneklem dışı):** Rejim değişkenli model her çeyrek yalnızca o güne kadarki veriyle yeniden tahmin edilmiştir. Bir yıl sonrasının yıllık enflasyonunda hata (KOKH) seçilen posterior tepesine göre 12–22 puandır; AR(1) 4,9, piyasa katılımcıları anketi 4,4 puanla belirgin biçimde daha iyidir. Dış dünyayı (Brent, AB-4 göstergesi) bilmek hatayı neredeyse değiştirmez. Temel neden, yüksek enflasyon rejiminin sabit ortalamalarıdır (yıllık enflasyon yaklaşık %41–48, faiz yaklaşık %10–14): model 2023 sonrasının yüksek faizini ve dezenflasyonunu kalıcı görmez. Bu haliyle model şok karşılaştırması için uygundur, düzey tahmini için uygun değildir. Çıktılar: `forecast_paths.csv`, `forecast_metrics.csv`, `forecast_metrics_ikinci_tepe.csv`, `fc_1–3_*.png`.
- **v7 denemesi (`msdsge_v7.py`; üç politika rejimi, zamanla değişen eğilim enflasyonu):** Faiz patikası bilindiğinde bir yıl sonrasının enflasyon hatası 25–39 puandan 8–9 puana iner. Koşulsuz ve yalnız dış dünyanın bilindiği tahminlerde kazanç sağlam değildir (v6 12–22, v7 15–19 puan; hata yönü yukarıdan aşağıya döner), büyüme tahmini kötüleşir ve log olabilirlik v6'nın yaklaşık 45–56 puan altındadır. Bu nedenle ana model v6 olarak kalır; v7 yalnızca faiz patikası verilen senaryolar için deneyseldir. Tasarım 2024–2026 hataları görüldükten sonra yapıldığından sınama tam bağımsız değildir. Çıktılar: `forecast_compare.csv`, `forecast_*_v7*`, `fc_4_eski_yeni.png`.

## Modelleme notları

- **Gözlenenler (18):** GSYH, tüketim, yatırım, TÜFE, politika faizi, reel kur, Brent, AB-4 öncü göstergesi, ticari kredi faizi farkı, kredi/GSYH büyümesi (BIS), 12 ay sonrası TÜFE beklentisi (2013 sonrası), sanayide çalışılan saat başına üretim (2009 sonrası), işletme kredisi standartları (TCMB Banka Kredileri Eğilim Anketi); v6'da banka özkaynak/kredi oranı, reel devlet tüketimi, TCMB net döviz pozisyonu (çeyreklik GSYH'ye oranla değişim), döviz tevdiatı payı ve brüt ücret-maaş endeksi (2009 sonrası).
- **Bloklar ve anahtarlar:** `tr_dsge3.BASE` içindeki `v6_bank`, `v6_mpp`, `v6_fis`, `v6_fx`, `v6_exp`, `v6_wage` anahtarları blokları açıp kapatır; tümü 0 iken model, mal piyasası dengesi ve kredi gözlem denklemi düzeltmeleri dışında v5'tir. Bloklar önce ayrı ayrı, sonra birlikte tahmin edilmiştir.
- **LP-IV hedefleri:** Para politikası şokunun GSYH, yatırım, kredi, kredi standartları ve kredi faizi farkı üzerindeki LP-IV tepkileri (0, 2, 4, 6, 8. çeyrekler) tahmine endojen önsel olarak girer (Christiano-Trabandt-Walentin 2011).
- **Mod ve posterior:** 77 parametreli modelin modunda log posterior −2178,6'dır. İkinci bir tepe (−2180,2) geçici fiyat şoklarını yönetilen fiyat yerine yerli maliyet şokuna yükler; posterior kütlesinin yaklaşık %8'i bu bölgededir, yani veri iki şoku net ayırt edemez. Raporlanan sonuçlar posterior çekilişlerine dayanır.
- **Döviz cinsi borç:** Girişimci borcunun ϕ kadarı döviz cinsidir (Céspedes-Chang-Velasco); TL'nin beklenmedik değer kaybı net serveti düşürür.
- **Posterior:** 2006–2019'da dört zincir × 150.000 çekiliş (ilk 30.000 atılır), iki tepeden başlatılır; en yüksek bölünmüş R-hat 1,027, en düşük etkin örneklem yaklaşık 90 (`sd_cp`, `sd_adm`). 2023–2026'da dört zincir × 250.000 çekiliş (ilk 50.000 atılır); en yüksek bölünmüş R-hat 1,022. Rejim değişkenli modelde dört zincir × 38.000 çekiliş (ilk 8.000 atılır), iki tepeden başlatılır; en yüksek bölünmüş R-hat 1,027, en düşük etkin örneklem yaklaşık 90 (`B2_thH`), dolayısıyla iki tepenin ağırlıkları yaklaşıktır. Önceki modellerin sonuçları `*_v3`, `*_v4`, `*_v5` ve (denklem düzeltmesi öncesi) `*_v6a` dosyalarında saklanır.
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
