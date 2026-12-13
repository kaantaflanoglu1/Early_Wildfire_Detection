# Plan B deney rehberi

**Hedef** — Yeni kameralarda yanlış alarmları azaltırken ilk beş dakikada yakalanan yangınların oranını korumak. [Referans deneyde](SMOKEYNET_SONUCLARI.md) doğrulama F1’ine göre seçilen eşik, testte dumansız karelerin %66’sında alarm üretti. Doğrulamada %5 FPR sınırı uygulandığında testte yakalanan olay sayısı düştü.

## İlk çalıştırma

`experiment/smokeynet` üzerinden kendi dalını aç. Proje kökünde Python 3.11 ve uv ile ortamı kur. Aşağıdaki kontrol, arşivdeki tahminleri kullanır ve JPEG gerektirmez.

```bash
uv sync --locked
source .venv/bin/activate
python scripts/02_manifest.py
python -m unittest discover -s tests -v
python scripts/06_evaluate.py --predictions-dir experiments/smokeynet_v1 --metrics-only
```

Üretilen `results/results_per_seed.csv` ile [referans tablosunu](experiments/smokeynet_v1/results_per_seed.csv) karşılaştır. Ekipteki ortak değerlendirme için [preds_smokeynet.csv](experiments/smokeynet_v1/share/runs/preds_smokeynet.csv) dosyasını kullan. Bu dosya ve `preds_smokeynet_24.csv` aynı tahminleri içeriyor. İkisini aynı anda `runs/` içine koyma.

## Geliştirme

1. [README’deki veri ve özellik hazırlığını](README.md#reproduce-the-team-split) tamamla. Plan B için `03_cache_features.py --batch 4 --workers 3 --no-save-resized` komutunu Python ile çalıştır. Aynı ön işlemle oluşturulmuş özellikleri ekipten aldıysan `data/features/` ve eşleşen `runs/feature_extraction.json` dosyasını kullanabilirsin.
2. [Model](src/early_wildfire_detection/smokeynet.py) iki karenin her birinden 24 × 512 özellik alır. Aynı konumdaki iki parçayı LSTM işler. İki katmanlı ViT konumlar arasındaki bilgiyi birleştirir. Girdi sırası önceki kare, ardından güncel karedir. Hedef güncel kareye aittir.
3. [Eğitim betiğinde](scripts/09_train_smokeynet.py) `CONFIG` ve model ayarlarını kaydet. Önce `python scripts/09_train_smokeynet.py check`, sonra `python scripts/09_train_smokeynet.py train` çalıştır. Her koşu öncesinde bir önceki `runs/smokeynet_24/` klasörünü ayrı bir konuma arşivle. Betik aynı isimli dosyaları yeniler.
4. `team_v1` manifesti, 90 saniye sınırı, 4.079 eğitim ve 779 doğrulama çifti sabit kalsın. Seed 17, 42 ve 73 için doğrulama AP’sinin ortalamasını ve standart sapmasını karşılaştır. Eşik seçiminde doğrulama verisini kullan. Test sonuçlarına göre ayar seçme.
5. Ayarlar kesinleştiğinde `python scripts/09_train_smokeynet.py test` ile 829 test çiftini puanla. Ardından `python scripts/06_evaluate.py` çalıştır. Sonuçları yöntem ve seed bazında sakla. Referans deneyin test sonuçları daha önce incelendiği için sonraki karşılaştırmalarda bu durumu belirt.

## Önerilen deney sırası

Her satırda yalnızca belirtilen değişkeni referansa göre değiştir. Birleşik bir ayarı ancak tekil deneyleri değerlendirdikten sonra dene.

| Deney | Değişiklik | Doğrulama AP, ort. ± ss | Gözlem |
|---|---|---|---|
| Referans | Batch 64, AdamW, öğrenme oranı 0,0003, ağırlık azalması 0,0001 | 0,721 ± 0,033 | Eğitim kaybı düşerken doğrulama AP’si geriliyor |
| Düzenlileştirme | ViT dropout oranını 0’dan 0,1’e çıkar | | |
| Ağırlık azalması | AdamW weight decay değerini 0,001 yap | | |
| Zamansal fark | Güncel ve önceki parça özelliklerinin farkını ek girdi olarak dene | | |
| Öğrenme oranı | 0,0001 ve 0,0005 değerlerini ayrı ayrı dene | | |
| Kapasite | Önce LSTM genişliğini, ayrı bir koşuda ViT katman sayısını azalt | | |
