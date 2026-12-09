# WP5 protokol sapmaları

Açık sapma yok (S1 kapatıldı).

## S1 (7 Aralık 2026): E3 r-ortalaması için aralık hesaplanmadı
- Protokol, ayarlı-MLP kontrastlarının "r başına ve r ortalaması olarak" raporlanmasını istiyor.
- r başına kontrastlar bootstrap aralıklarıyla hesaplandı.
- r-ortalaması şimdilik yalnızca nokta tahmini olarak var (bölümleme başına üç r farkının ortalaması); aralığı hesaplanmadı.
- Gerekirse aynı bootstrap indeksleriyle r-ortalamalı fark için aralık eklenebilir. Bu bir analiz eklemesi olur; yeni model eğitimi gerektirmez.
- **Kapatıldı (7 Aralık 2026):** `revizyon_v22/wp5/wp5_ravg_ci.py` r-ortalamalı farkın aralığını, `wp5_analyze.py` ile aynı B = 2000 hasta-bloklu indeks vektörleriyle (tohum 2026 + bölümleme tohumu; her vektör üç r'ye birlikte uygulanır) hesaplıyor. Model yeniden eğitilmedi; seçim değişmedi. Çıktı: `results/wp5_revision/summary_ravg/` (betik SHA-256 9059c1dc…). r başına farklar kayıtlı WP5 kontrastlarını 2.2e-16 içinde yeniden üretiyor. MATLAB ikinci yazılım çapraz kontrolü (`wp5_xcheck.m`): noktalar ≤ 7.5e-15 puan, sınırlar ≤ 0.057 puan (farklı RNG), sıfırı dışlama kararı 50/51 aynı. Sonuçlar 05_WP5_SONUCLAR_OZET.md E3 bölümünde.

## Not (sapma değil): E5/E6 karşılaştırmaları
- Protokol, E5/E6 için önceden tanımlı kontrast belirtmiyor; modeller mutlak metriklerle raporlanıyor.
- MLP ile XGBoost arasındaki farklar betimseldir.
- Boyut eşleştirilmiş XGBoost'un depolanan değer sayısı ve serileştirilmiş boyutu, referans katta henüz ölçülmedi (protokol E5 bunu istiyor).
  - **Kapatıldı (7 Aralık 2026):** Ölçüm protokoldeki yöntemle yapıldı (`wp5/wp5_cost_xgbsmall.py`, `results/wp5_revision/cost/`). Sonuçlar 05_WP5_SONUCLAR_OZET.md, E5.

## Not (ek analiz, sapma değil): Chapman yinelenen kayıtları (7 Aralık 2026)
- MATLAB bölümleme denetimi, Chapman'da bayt düzeyinde aynı 7 ham EKG çifti buldu. `patient_id` kayıt kimliğinden türetildiği için bu çiftler eğitim ile test arasında bölünebilmiş.
- Protokolde olmayan, post hoc bir duyarlılık analizi yapıldı: çiftler test puanlamasından çıkarıldı, yeniden eğitim yok (`wp5/wp5_chapman_dup_sensitivity.py`). Sonuçlar 05_WP5_SONUCLAR_OZET.md'de.
- Asıl WP5 sonuçları ve dondurulmuş analiz değiştirilmedi.
- Aynı duyarlılık analizi WP3 için de yapıldı (`wp3/wp3_chapman_dup_sensitivity.py`; dondurulmuş WP3 betikleri ve çıktıları değiştirilmedi). Sonuçlar 05_WP5_SONUCLAR_OZET.md, "WP3 duyarlılık analizi".

## Not (ek analiz, sapma değil): Sıcaklık ölçekleme (8 Aralık 2026)
- Hakem R1-21/22 sıcaklık ölçekleme istedi; dondurulmuş protokolde yok. Yazar 8 Aralık 2026'da post hoc analizi onayladı.
- Protokol analizden önce yazıldı: `09_SICAKLIK_OLCEKLEME_PROTOKOLU.md` (SHA-256 2658510d…). Dış test ECE/NLL/Brier değerleri (Tablo 3) bu protokol yazılmadan önce görülmüştü; bu nedenle analiz keşif amaçlıdır.
- Model yeniden eğitilmez; yalnızca kayıtlı WP5 iç doğrulama olasılıkları kullanılır. Asıl WP3/WP5 sonuçları ve seçimler değiştirilmez.

## Post hoc ek analiz: kat içi macro AUROC (8 Ara 2026)
Tablo 3(a)'daki havuzlanmış OOF macro AUROC, ayarlı modellerde katlar arası olasılık ölçeği farkını içeriyordu (yazarın yüklediği yapay zekâ denetimi, PAPER-002; ikinci hesapla doğrulandı). Protokol `10_KAT_ICI_AUROC_PROTOKOLU.md` çalıştırmadan önce yazıldı. Ana metinde ayırt edicilik kat içi AUROC ile raporlanır; önceki "tuned distillation did not improve discrimination" yorumu geri çekildi. Bu bir sapma değil, sonuçlar görüldükten sonra eklenen post hoc düzeltme analizidir.
