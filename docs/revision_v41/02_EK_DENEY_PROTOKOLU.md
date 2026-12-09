# WP5 — Hakem isteğiyle eklenen deneyler: protokol (DONDURULDU, 7 Aralık 2026)

- **Tarih:** 7 Aralık 2026. Kapsam: yazarın 7 Aralık'ta onayladığı "Temel paket" (Hakem 1 maddeleri #2, #3, #7, #9, #10, #11).
- **Durum: DONDURULDU (7 Aralık 2026).** Yazar onayı: "Senin uygun bulduklarını onaylıyorum" (7 Aralık 2026). SHA-256 değeri `02_EK_DENEY_PROTOKOLU.sha256` dosyasında. Bundan sonra ızgaralar, seçim kuralları ve kontrastlar değiştirilmez; zorunlu bir değişiklik `03_SAPMALAR.md` dosyasına sapma olarak kaydedilir.

## 0. Bilimsel konum
- Dış test katları WP3'te görüldü. Bu yüzden buradaki tüm analizler **hakem isteğiyle, sonuçlar görüldükten sonra tanımlanmış, keşifsel** analizlerdir; makalede de böyle etiketlenir.
- Hiçbir sonuç ayıklanmaz: tanımlanan her kol ve kontrast raporlanır.
- Dış test yalnızca son tahmini puanlamak için kullanılır. Bütün seçimler öğrenci-doğrulama setinde, WP3 kuralıyla yapılır: en yüksek doğrulama Macro F1; eşitlikte düşük doğrulama NLL, sonra ızgara sırası.
- Veri kümesi, kohortlar ve bölümlemeler WP3 ile aynıdır:
  - beş kohort;
  - bölümleme tohumları 42–46 (5.000 hastalık kohortlar) ve 42 (eligible kohortlar);
  - aynı dış katlar, aynı öğrenci-eğitim ve öğrenci-doğrulama ayrımı, aynı iç 3 katlı OOF ayrımı (`seed*_teacher.npz` içinden okunur);
  - scaler yalnızca öğrenci-eğitim setinde uydurulur.
- Çıktılar `revizyon_v22/results/wp5_revision/<kohort>/` klasörüne yazılır. WP3 çıktılarına dokunulmaz.
- Her betik bir run manifest'i yazar: sürümler, betik SHA-256, girdi SHA-256.
- Doğrulama-seti tahminleri de saklanır (WP3'te saklanmamıştı).

## 1. Ön kontrol (deterministiklik)
- WP3 MLP kodu aynı tohumlarla, yalnızca H kolu için PTB-XL quota-5000'in tohum 42'sinde yeniden çalıştırılır. Saklanan `mlp_H` olasılıklarıyla karşılaştırılır.
- **Kabul ölçütü:** en büyük mutlak fark ≤ 1e-5 ve argmax'lar aynı.
- **Ölçüt sağlanmazsa:** WP5'teki eski-yeni karşılaştırmalar yalnızca yeniden çalıştırılmış kollar arasında yapılır. WP3 sayılarıyla doğrudan fark alınmaz ve bu durum raporlanır.

## 2. Deneyler

### E1. TabPFN dışı öğretmen (#2)
- **Öğretmen:** sert etiketli XGBoost, WP3 sabit ayarlarıyla (derinlik 4, öğrenme oranı 0,05, alt örnekleme 0,8/0,8, hist).
- Hedefler aynı iç 3 katlı OOF düzeniyle üretilir. Erken durdurma öğrenci-doğrulama setindeki log-loss'a göre yapılır, en fazla 2.000 tur. İç dışarıda kalan üçte birlik kısım erken durdurmada kullanılmaz.
- **Öğrenci:** WP3 MLP'si (aynı başlangıç ağırlıkları ve minibatch sırası).
- **Kollar:**
  - D_xgbT(α, T) ve EM_xgbT(α, T);
  - α ∈ {0,25; 0,50; 0,75; 1,00}, T ∈ {1, 2, 4};
  - toplam 24 kol.
- **Ön tanımlı kontrastlar** (ayarlı = katta doğrulamada seçilmiş):
  - D_xgbT − S;
  - D_xgbT − EM_xgbT;
  - D_TabPFN − D_xgbT.

  S ve D_TabPFN için WP3 kolları kullanılır. Ön kontrol başarısızsa bunlar da yeniden çalıştırılır.
- Hedefleri **üreten** XGBoost öğretmeninin iç OOF Macro F1 değeri de raporlanır.

### E2. Öğretmen yapısı kontrolleri (#9)
Öğretmen TabPFN'dir ve saklanan iç OOF olasılıkları kullanılır. Hedef formülü D ile aynıdır: (1 − α) y + α q_T. Değişen yalnızca q'dur:
- **D_shuf:** Öğretmen vektörleri, öğrenci-eğitim setinde **aynı etiketli örnekler arasında** rastgele karıştırılır (tohum = 100.000 + 1.000 × bölümleme tohumu + kat). Bu, sınıf düzeyindeki dağılımı ve öğretmenin yanlış sınıfı tercih ettiği vektörlerin oranını korur, örnek-öğretmen eşleşmesini bozar.
- **D_cmean:** Her örneğin vektörü, öğrenci-eğitim setinde kendi sınıfındaki öğretmen vektörlerinin ortalamasıyla değiştirilir.
- **Izgara:** D ile aynı, 12 + 12 = 24 kol. Öğrenci WP3 MLP'sidir.
- **Kontrastlar:** D − D_shuf, D − D_cmean (ayarlı) ve aynı (α, T) çiftleri için betimsel ızgara.

### E3. Ayarlanmış ve çok tohumlu MLP (#3)
- **Mimari ve optimizasyon ızgarası (72 aday):**
  - genişlik {(64, 32), (128, 64), (256, 128)};
  - öğrenme oranı {3e-4, 1e-3, 3e-3};
  - weight decay {0, 1e-4, 1e-3, 1e-2};
  - dropout {0; 0,2} (her gizli katmandan sonra; yazar kararı, 7 Aralık 2026).
- **Başlatma tohumları:** r ∈ {0, 1, 2}. Başlangıç ağırlık tohumu = 1000 × bölümleme tohumu + kat + 100.000 × r.
- **Adım 1:** Her kat ve her r için, H hedefleriyle en iyi aday doğrulamada seçilir.
- **Adım 2:** Seçilen hiperparametrelerle, aynı r için S (6), D (12) ve EM (12) ızgaraları eğitilir. Aile seçimi WP3 kuralıyla yapılır.
- **Raporlanan:** r başına ve r ortalaması olarak, ayarlı-MLP için H, S, D ve EM; ana kontrastlar D − S, D − EM ve D − H(ayarlı).
- Adım 1, hedef ailelerinden önce yalnızca H ile seçildiği için mimari, distilasyon lehine seçilmiş olmaz.

### E4. Sınıf dengesizliği taban çizgileri (#7)
- **H_w:** Ters sınıf frekansı ağırlıklı sert etiket. Ağırlıklar öğrenci-eğitim setinden hesaplanır. Uygulama:
  - MLP: ağırlıklı çapraz entropi;
  - XGBoost: sample_weight.
- **Önsel (logit) düzeltme:**
  - p_adj ∝ p / π^τ; π öğrenci-eğitim sınıf oranlarıdır;
  - τ ∈ {0; 0,25; 0,5; 0,75; 1,0; 1,25; 1,5} doğrulamada seçilir;
  - şu modellere uygulanır: H (MLP, XGBoost), H_w ve ayarlı D (MLP).
- **Kontrastlar:**
  - D(ayarlı) − H+önsel;
  - D(ayarlı) − H_w;
  - D+önsel − H+önsel.
- **MLP kolları:** WP3 MLP'si, aynı başlangıç ağırlıkları ve minibatch sırası.

### E5. XGBoost ayarlama ve boyut eşleştirmesi (#10)
- **Ayarlı XGBoost (sert etiket):**
  - derinlik {2, 4, 6} × öğrenme oranı {0,05; 0,1; 0,3} = 9 aday;
  - diğer ayarlar WP3 ile aynı;
  - doğrulama Macro F1'ine göre seçilir.
- **Boyut eşleştirilmiş XGBoost:**
  - derinlik 3, öğrenme oranı 0,3, en fazla 135 tur;
  - sınıf başına tur başına en çok 7 bölme × 2 değer + 8 yaprak = 22 değer; 5 sınıf × 135 tur × 22 = 14.850 değer ≤ MLP'nin 15.109 değeri;
  - erken durdurma WP3 ile aynı;
  - H, S(0,15) ve D(0,5, 1) hedefleriyle eğitilir.
- Depolanan değerler ve serileştirilmiş boyut referans katında ölçülür (Tablo 5 yöntemiyle).

### E6. Basit taban çizgileri (#11)
- **L2 lojistik regresyon (çok terimli):** C ∈ {0,01; 0,1; 1; 10; 100}, doğrulamada seçilir.
- **Random forest:** 500 ağaç, max_features = sqrt, min_samples_leaf ∈ {1, 5, 20}, doğrulamada seçilir.
- Her ikisi de sert etiketle eğitilir.
- Küçük boosting modeli E5'te.
- **1D CNN: yapılmıyor** (gerekçe Response'ta).

## 3. Değerlendirme ve istatistik (WP3 ile aynı)
- **Metrikler:**
  - birincil: Macro F1 (argmax);
  - ikincil: AUROC, AUPRC, NLL, Brier, ECE (15 bin).
- **5 bölümlemeli kohortlar:** ortalama ± SD; ardından (pozitif farklı bölümleme sayısı, aralığı sıfırın üstünde kalan, aralığı sıfırın altında kalan) üçlüsü. Bölümleme başına hasta-bloklu bootstrap, B = 2.000, iki model için aynı yeniden örnekleme.
- **Tek bölümlemeli kohortlar:** aynı aralık.
- **Çoklu karşılaştırma:** düzeltme yok. Kontrast sayısı açıkça raporlanır.
- **Bağımsızlık:** Bağımsız birim iki veritabanıdır. "15 bölümleme" bağımsız kanıt olarak sunulmaz.
- **Bağımsız denetim:** Ana kontrastlar ikinci bir betikle kayıtlı tahminlerden yeniden hesaplanır. Ayrıca yazarın elle denetlediği yeniden üretim yapılır (#16).

## 4. Hesaplama tahmini (WP3 süre kayıtlarından kaba tahmin)
- WP3'te 31 kollu MLP katı yaklaşık 60 s (5.000 kohort) ve yaklaşık 200 s (15.160 kohort, TabPFN dahil) sürdü.
- E1, E2 ve E4 toplam yaklaşık 60 yeni MLP kolu getiriyor. TabPFN yeniden çalışmıyor.
- E3, 3 tohum × (72 + 30) kol ile en pahalısı.
- **Toplam: tek makinede tahminen 2–3 gün.** Kesin süre ön kontrolden sonra ölçülecek.

## 5. Sınırlılıklar (önceden kabul edilenler)
- Sonuçlar distilasyon kazancını küçültebilir ya da ortadan kaldırabilir. Makalenin ana mesajı sonuçlara göre yeniden yazılır.
