# 10 — Kat içi (fold-averaged) macro AUROC: post hoc düzeltme analizi

**Tarih:** 8 Aralık 2026 (çalıştırmadan önce yazıldı)
**Tetikleyen:** Yazarın yüklediği yapay zekâ denetim raporu (PAPER-002 / CODE-001). Bulgu, kayıtlı tahminlerden ikinci bir hesapla doğrulandı (scratchpad `withinfold_auc.py`). Yazar onayı: "Hepsini düzelt" (8 Ara 2026).
**Durum:** Post hoc, keşifsel. Dış test sonuçları görüldükten sonra eklendi. Hiçbir model yeniden eğitilmez, hiçbir seçim değişmez.

## Sorun
Tablo 3(a)'daki macro AUROC, her bölümlemenin beş dış katındaki tahminler tek bir OOF dizisinde birleştirilerek hesaplandı. Ayarlı (tuned) modellerde katlar farklı hedefler seçtiği için (ör. T = 1, 2 veya 4) olasılık ölçekleri katlar arasında farklıdır; havuzlanmış sıralama bu ölçek farkını cezalandırır. Bu, tek bir modelin ayırt ediciliğini değil, katlar arası ölçek uyumsuzluğunu da ölçer.

## Analiz
- **Ölçüt:** Kat içi macro AUROC = beş dış katın her birinde ayrı hesaplanan macro one-versus-rest AUROC'un (sklearn `roc_auc_score`, `multi_class="ovr"`, `average="macro"`, etiketler 0–4) ortalaması. Her bölümleme için bir değer; 5.000 hastalık kohortlarda beş bölümlemenin ortalaması ± SD.
- **Modeller:** TabPFN öğretmen; MLP ve XGBoost için H, S_fixed, D_fixed, S_tuned, EM_tuned, D_tuned (WP3 seçimi, `wp3_analyze.select`). Ayrıca MLP modellerinin sıcaklık ölçeklenmiş tahminleri (kayıtlı `ts_temperatures.csv` τ değerleri, yeniden uydurma yok).
- **Karşıtlıklar:** WP3 karşıtlıkları (D_tuned − S_tuned, D_tuned − EM_tuned, D_tuned − H, S_tuned − H, EM_tuned − H, D_fixed − S_fixed, D_fixed − H), MLP ve XGBoost; ölçeklenmiş MLP için D_tuned − H.
- **Aralıklar:** WP3 hasta-bloklu bootstrap indeksleri (B = 2.000, tohum 2026 + bölümleme tohumu). Her çekilişte kat içi AUROC, çekilişin o kata düşen kayıtlarında hesaplanır ve beş katın ortalaması alınır.
- **Kontroller:** (i) havuzlanmış AUROC, kayıtlı `wp3_metrics_per_seed.csv` değerlerini yeniden üretmeli (≤ 1e-9); (ii) hızlı AUROC fonksiyonu nokta tahminlerde sklearn ile eşleşmeli (≤ 1e-9); (iii) Macro F1 değişmez (bu analizde hesaplanmaz).
- **Raporlama:** Ana metinde ayırt edicilik kat içi AUROC ile raporlanır; havuzlanmış değerler S1'de kalır ve neden farklı oldukları açıklanır. Bu değişiklik `03_SAPMALAR.md`'ye post hoc ek analiz olarak kaydedilir.
- **MATLAB:** Kat içi AUROC değerleri için ikinci yazılım çapraz kontrolü (`perfcurve`), yalnızca okuma; çıktılar scratchpad'e.
