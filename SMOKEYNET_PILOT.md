# SmokeyNet pilotu · 13 Aralık 2026

## Yeniden çalıştırma

Proje kökünde, veri indirildikten sonra aşağıdaki komutları sırayla çalıştırın. İlk çalıştırma ResNet-34 ImageNet ağırlıklarını ve etiket dosyasını indirir. M5 üzerinde hız ölçmek için her iki kayıtta da `device` alanının `mps` olduğunu doğrulayın.

```bash
uv sync --locked
source .venv/bin/activate
python scripts/02_manifest.py
python scripts/07_smokeynet_pilot.py A
python scripts/07_smokeynet_pilot.py B
python scripts/08_pilot_report.py --epochs 25
python -m unittest discover -s tests -v
```

Her koşu kendi `runs/pilot/A/` veya `runs/pilot/B/` dizinindeki `pairs.csv`, `timings.json`, `val_<epoch>.csv` ve `best.pt` dosyalarını yeniler. Rapor komutu saniye cinsinden `runs/pilot/projection_25.csv` üretir. Bu komutlardaki `--epochs` yalnızca süre tahmininin eğitim bütçesini değiştirir. İki pilot üçer epoch çalışır.

## Örnekler ve yöntem

- `team_v1` manifesti ve 90 saniye sınırı korunur. Eğitimde bölgesel etiket bulunan 17 diziden zamana göre sıralı 8 dizi eşit aralıklarla seçilir. Dizi başına her sınıftan 4 hedef alınır. Doğrulamada geçerli çift içeren 10 diziden her sınıf için 3 hedef alınır. Her grupta zaman sırasına göre ilk ve son örnekler de seçilir. Önceki kare yalnızca girdi olarak kullanılır. Test görüntüsü okunmaz.
- İki model de seed 17 ile aynı sırada 64 çifti görür. Her 8 örnekte bir AdamW güncellemesi yapılır. Her epoch için ağırlıksız görüntü BCE değeri eğitim sırasında, ortalama kesinlik (AP) ise 60 doğrulama örneğinde hesaplanır. En yüksek doğrulama AP’sine sahip ağırlıklar saklanır. Her iki sınıfın eşit sayıda olduğu bu küçük örneklem, tam veri üzerindeki model sıralamasını belirlemeye yetmez.
- **A** iki karede 45’er örtüşen 224 × 224 parça kullanır. 1856 × 1392 görüntünün üst 352 satırı çıkarılır. ResNet-34, iki katmanlı LSTM ve altı katmanlı ViT birlikte eğitilir. Tek çiftten gelen gradyanlar 8 kez biriktirilir. CNN öğrenme oranı 0,00001, diğer katmanların 0,0001’dir. Görüntünün pozitif ağırlığı 5, parçanın 40’tır. Kutu ve konturlar aynı dönüşümle taşınır. 250 pikselden fazla duman içeren parçalar pozitif sayılır. Bölgesel etiketi olmayan pozitif karelerde üç yardımcı kayıp maskelenir. Negatif karelerin tüm parçaları negatiftir.
- **B** iki karede 24’er örtüşmeyen parçayı, ekibin 1344 × 896 ön işlemesini ve donmuş ResNet-34 özelliklerini kullanır. Özellikler her benzersiz kare için bir kez çıkarılır ve RAM’de FP16 tutulur. Öğrenilen kısım 128 boyutlu izdüşüm, tek katmanlı LSTM, iki katmanlı küçük ViT ve görüntü sınıflandırıcısıdır. Batch 8, öğrenme oranı 0,001. Sadece görüntü BCE kaybı kullanılır.
- [SmokeyNet makalesi](https://www.mdpi.com/2072-4292/14/4/1007) ve [yazarların model tanımları](https://gitlab.nrp-nautilus.io/anshumand/pytorch-lightning-smoke-detection/-/blob/master/src/model_components.py) mimari referanslardır. A yerel bir uyarlamadır. Veri bölünmesi, eksik etiket maskelemesi, yardımcı kayıpların ortalaması, optimizer ve eğitim bütçesi makaleden farklıdır. Pilotta artırma uygulanmaz. Bölgesel etiketler [Multimodal SmokeyNet veri dosyasından](https://gitlab.nrp-nautilus.io/mhnguyen/smoke-detection-multimodal-smokeynet/-/blob/master/data/metadata.pkl) gelir. Kaynaklar HPWREN / UC San Diego ve Argonne National Laboratory.

## Süreyi yorumlama

Eğitimde ilk 3 adım, özellik çıkarırken ilk 3 görüntü, doğrulamada ilk epoch hız tahmininin dışındadır. Pilot toplamına ısınma dahildir. Zamanlayıcı veri hazırlama ile model işlemlerini ve MPS senkronizasyonunu kapsar. İlk indirme, Python başlatma, metrik hesabı, ağırlık kaydı ve grafik üretimi hariçtir. MPS sürücü bellek örnekleri adım sonunda alınır, anlık en yüksek bellek kullanımını göstermez.

Bir epoch için 4.079 eğitim ve 779 doğrulama çiftinin adım sayıları ilgili ortalama süreyle çarpılır. Her seed’in sonuna 829 test çiftinin tahmini çıkarım süresi eklenir. B’de 5.866 karenin özelliklerini çıkarma süresi toplamda bir kez sayılır. Tahminler kesintisiz çalışma ve aynı hız varsayar. Dizüstünde uzun süreli ısınma, başka uygulamalar, veri yükleme ve erken durdurma gerçek süreyi etkiler.

## M5 üzerinde ölçülen sonuçlar

Apple M5, 24 GB birleşik bellek, PyTorch 2.15.0, MPS. Her iki model için aynı 124 satır kullanıldı. Doğrulama skorları kayıtlı CSV dosyalarından tekrar hesaplandı ve iki ağırlık dosyası başarıyla yüklendi.

| Ölçüm | Plan A | Plan B |
|---|---:|---:|
| Eğitilen parametre | 54.654.136 | 582.657 |
| Pilot işlem süresi | 299,72 sn | 21,86 sn |
| Isınma sonrası eğitim adımı | 189 | 21 |
| Adım başına süre | 1,292 sn (1 çift) | 5,96 ms (8 çift) |
| Eğitim hedef fonksiyonu, ilk → son | 2,721 → 2,457 | 0,709 → 0,700 |
| Ağırlıksız kare BCE, ilk → son | 0,881 → 1,002 | 0,709 → 0,700 |
| Doğrulama AP, epoch 1 / 2 / 3 | 0,524 / 0,523 / 0,545 | 0,486 / 0,584 / 0,531 |
| En iyi AP’li epoch’ta 0,5 eşiğinde alarm | 60/60 | 0/60 |
| Örneklenen en yüksek MPS sürücü belleği | 6,04 GB | 1,29 GB |

Plan A’da 2.095 geçerli pozitif eğitim hedefinin 594’ü bölgesel etiketle eşleşti. Pilotta bu oran 27/32. Plan B’de 231 benzersiz JPEG için 19,60 saniye özellik çıkarma süresi pilot toplamına dahil. A’da en iyi epoch’un skorları 0,86111–0,86129, B’de 0,47156–0,47481 aralığında. Skorlar birbirine çok yakın. Tam eğitim öncesi küçük bir eğitim alt kümesinde sınıflar arası ayrışmayı kontrol edin. AP sıralama ölçütüdür, 0,5 eşiği yalnızca teşhis için kullanıldı.

| Tahmini süre | Plan A | Plan B |
|---|---:|---:|
| Özellik hazırlığı, bir kez | Eğitim içinde | 8 dk 12 sn |
| Tam veriyle bir epoch, doğrulama dahil | 91,6 dk | 3,20 sn |
| 25 epoch × 1 seed | 38,2 saat | 9,5 dk |
| 25 epoch × 3 seed | 114,7 saat | 12,2 dk |
| 40 epoch × 3 seed | 183,4 saat | 14,6 dk |

Hesaplanan süreler pilot hızlarının doğrusal uzantısıdır. Bu sürelerde tam eğitim yapılmadı. B’de özellik önbelleği aynı oturumda üç seed arasında paylaşılıyor. Bu tahminler ekipteki başka bir indirme veya önbellek betiğinin çalışma süresini ölçmez.
