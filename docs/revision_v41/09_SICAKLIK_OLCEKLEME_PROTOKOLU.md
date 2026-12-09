# Sıcaklık ölçekleme: post hoc analiz protokolü (R1-21, R1-22)

**Durum:** Analiz çalıştırılmadan önce yazıldı (8 Aralık 2026). Yazar onayı: 8 Aralık 2026, sohbette "B" (seçenek b: kayıtlı WP5 doğrulama tahminlerinden post hoc analiz).

**Niteliği:** Post hoc ve keşif amaçlı. Dondurulmuş protokolde (`02_EK_DENEY_PROTOKOLU.md`) yok. Dış test ECE, NLL ve Brier değerleri (Tablo 3) bu analiz tasarlanmadan önce görülmüştü. Hiçbir model, konfigürasyon seçimi, eşik ya da birincil sonuç bu analize göre değiştirilmez.

## Veri

- **Doğrulama olasılıkları:** `results/wp5_revision/<kohort>/seed<k>_mlp.npz`, anahtar `val_f<kat>_mlp_<kol>`. Bunlar iç doğrulama kümesinin (`s_val`) olasılıkları; aynı küme erken durdurma ve konfigürasyon seçimi için de kullanıldı.
- **Dış test olasılıkları:** aynı dosyada `test_mlp_<kol>`. Ön denetim bu dosyaların WP3 test çıktısını bit düzeyinde yeniden ürettiğini göstermişti; burada her kullanılan kol için yeniden doğrulanır (`results/wp3/<kohort>/seed<k>_mlp.npz` ile birebir eşitlik).
- **Etiketler ve indeksler:** `s_val` ve `te`, `results/wp3/<kohort>/seed<k>_teacher.npz` içindeki `f<kat>_s_val`, `f<kat>_te` anahtarlarından okunur. Doğrulama Macro F1'i `seed<k>_mlp_meta.json` ile karşılaştırılır.
- **Kapsam:** 5 kohort, 17 bölümleme (3 × 5 tohum + 2 × 1), her biri 5 dış kat.

## Modeller

Yalnızca MLP öğrenciler (öğretmen ve XGBoost için iç doğrulama olasılıkları bu düzende kayıtlı değil; kapsam dışı):
H, S_fixed (ε = 0.15), D_fixed (α = 0.5, T = 1), S_tuned, EM_tuned, D_tuned. Ayarlı modellerde her kat için seçilen kol, WP3 seçim kuralıyla (`wp3_analyze.select`, öğrenci doğrulama Macro F1'i) belirlenir; sıcaklık o katta seçilen kolun doğrulama olasılıklarına uydurulur.

## Yöntem

- Her (kohort, bölümleme, dış kat, model) için tek bir skaler sıcaklık τ > 0.
- z = log(max(p, 1e−12)); p_τ = softmax(z / τ). (softmax çıktısından logit, satır başına bir sabit dışında aynıdır; bu nedenle sonuç logitten hesaplanana eşittir.)
- τ*, doğrulama kümesinde NLL'yi en küçükleyen değer: log τ üzerinde sınırlı Brent araması, τ ∈ [0.05, 20] (`scipy.optimize.minimize_scalar`, method="bounded", xatol = 1e−6). Sınıra değen τ* değerleri işaretlenir.
- Aynı τ* o katın dış test kayıtlarına uygulanır. Dış test verisi τ seçiminde kullanılmaz.

## Sonuçlar (dış test, bölümleme başına birleştirilmiş out-of-fold, Tablo 3 ile aynı)

- Top-label ECE (%, 15 eşit genişlikte bin), NLL, Brier (WP4 tanımları), macro AUROC (yalnızca nokta tahmini).
- Macro F1 sıcaklıkla değişmez (argmax korunur); bu bir denetim olarak doğrulanır.
- Karşılaştırmalar (ECE, NLL, Brier):
  1. Her model için ölçekleme sonrası − öncesi.
  2. Ölçekleme sonrası: D_tuned − H, D_fixed − H, D_tuned − S_tuned, D_tuned − EM_tuned.
- Aralıklar: hasta bloklu yüzdelik bootstrap, B = 2000, WP3 ile aynı tohum (2026 + bölümleme tohumu) ve aynı indeksler. τ bootstrap içinde yeniden uydurulmaz; aralıklar uydurulmuş modellere ve sıcaklıklara koşulludur.
- Özet: beş bölümlemeli kohortlarda ortalama ± SD ve aralığı sıfırın üstünde/altında olan bölümleme sayıları; tek bölümlemeli kohortlarda nokta tahmini [aralık]. Bölümleme ortalamalı (B = 10,000) aralık hesaplanmaz.
- Çoklu karşılaştırma düzeltmesi yok.

## Çıktılar

- Betik: `revizyon_v22/wp5/wp5_temperature_scaling.py`
- Klasör: `revizyon_v22/results/wp5_revision/temperature_scaling/`
  - `ts_temperatures.csv` (kat başına τ*, doğrulama NLL öncesi/sonrası, sınır bayrağı)
  - `ts_metrics_per_seed.csv` (model × ölçekleme öncesi/sonrası metrikler ve aralıklar)
  - `ts_contrasts_per_seed.csv`, `ts_contrasts_summary.csv`
  - `run_info.json` (girdi ve betik SHA-256, sürümler, denetim sonuçları)
- MATLAB çapraz kontrolü: τ* ve ölçekleme sonrası ECE/NLL/Brier, dışa aktarılmış CSV'lerden bağımsız yeniden hesap (salt okunur; dosya yazmaz).
