# Ekip kodunu birleştirme ve SmokeyNet deneyi

13 Aralık 2026 · [İlk proje planına](PROJE_PLANI.md) ek · İlk plan ve uygulama notları

**Uygulama notu** — Ekip paketinin ilk hali `777fe0d` commit’inde saklanıyor. Aşağıdaki eski yollar ve komutlar bu pakete aittir. Güncel çalıştırma sırası için [README](README.md) dosyasını kullanın. [Ortak manifest](data/splits/team_v1/manifest.csv) artık tüm betiklerde sabit. `02_manifest.py --verify` yalnızca okuma yapıyor.

**Öneri** — Önce arkadaşımızın üç yöntemini ve veri bölünmesini tek Git deposunda koruyalım. SmokeyNet’i ayrı bir dalda dördüncü yöntem olarak ekleyelim. Böylece deney yetişmese bile ekip mevcut sonuçlarla raporu tamamlayabilir.

## 1. Hangi veri sabit kalacak?

Kaynak dosya `smokeynet_setup/data/manifest.csv`. 13 Aralık’ta satırlar doğrudan sayıldı. Aşağıdaki sayılar toplam karelerle modelin puanlayacağı hedef kareleri ayırıyor.

| Bölüm | Dizi | Kamera | Olay | JPEG | Geçerli çift | Pozitif hedef |
|---|---:|---:|---:|---:|---:|---:|
| Eğitim | 52 | 51 | 44 | 4.163 | 4.079 | 2.095 |
| Doğrulama | 11 | 10 | 10 | 839 | 779 | 404 |
| Test | 11 | 11 | 9 | 864 | 829 | 426 |
| Toplam | 74 | 72 | 63 | 5.866 | 5.687 | 2.925 |

Manifestin SHA-256 değeri

```text
08699bf8323cd5e7cb7ee7d0d38fa58e01e2d207fbfdee19324ce96e6b46fa6f
```

- 5.866 yol benzersiz. Bölümler arasında ortak `camera_id` veya `event_id` yok. Geçerli her çiftte `prev_path` aynı dizinin bir önceki karesi ve zaman farkı 1–90 saniye. Hedef, güncel karenin etiketi.
- Doğrulamadaki `20160619_FIRE_lp-e-iqeye` dizisinde aralık 120 saniye. Diziyi manifestte tutuyoruz. Geçerli çifti olmadığı için doğrulamada 10 dizi ve 9 olay puanlanıyor.
- Eğitimdeki `20250823_Clubfire_starr-n-mobo-c` dizisinde iki farklı başlangıç zamanı var. Aralarında 360 saniye fark var ve etiket kısa süreliğine 1’den 0’a dönüyor. Ekibe bildirip kaynağı inceleyelim. Mevcut kıyas için etiketi koruyalım. Düzeltme gerekirse tüm yöntemlerle ayrı bir veri sürümünde deneyelim.

## 2. Önce ekip kodunu birleştirelim

1. **Kaynağı kaydet.** Yerel `main` şu anda `102e755` üzerinde. Uzak dalın güncelliğini kontrol et. `integration/team-setup` dalındaki ilk commit’e açılmış `smokeynet_setup/` klasörünün 14 dosyasını değişiklik yapmadan al. Teslimi ve katkıyı commit mesajında belirt. ZIP’i yeniden açmaya gerek yok.
2. **Dosyaları taşı.** İkinci commit’te `git mv` kullan. Birleştirme sonunda yalnızca bir çalışma dizini, bir manifest ve bir Python ortamı kalsın. İlk commit özgün paketi saklayacak.

   | Paketteki dosyalar | Hedef |
   |---|---|
   | `01_download.py` … `06_evaluate.py` | `scripts/` |
   | `src/common.py`, `src/metrics.py` | `src/early_wildfire_detection/` |
   | `manifest.csv`, `split_summary.csv`, `leakage_checks.csv`, `excluded.csv` | `data/splits/team_v1/` |
   | `README.md`, `requirements.txt` | Çalıştırma adımlarını kök README’ye aktar. Bağımlılıkları mevcut `pyproject.toml` ve `uv.lock` ile karşılaştır. |

   Pilot notebook ve `data/processed/pilot_manifest.csv` yerinde kalsın. Pilotun `unassigned` satırları ortak veriye eklenmesin. Notebook araştırma geçmişini, betikler tekrarlanabilir eğitimi ve değerlendirmeyi taşısın.

3. **Yolları düzelt.** Paket taşınınca `common.py` içindeki kök hesabı değişecek. `src.common` ve `sys.path` müdahalelerini paket importlarıyla değiştir. Tüm betikler aynı manifest okuyucusunu kullansın. CSV’deki `raw/…` yollarını kökteki `data/` altından çöz. `uv sync --locked` ile temiz kurulumda betiklerin açıldığını doğrula.
4. **Yanlışlıkla yazmayı önle.** `02_manifest.py --verify` dosyaları kontrol ettikten sonra split’i yeniden hesaplayıp yazıyor. Ortak çalıştırma akışından çıkar. Yeni split üretimi açıkça seçilen başka bir klasöre yazabilsin. `team_v1` üzerine yazmayı reddetsin. Salt okuma yapan kontrol, yukarıdaki özeti, satır ilişkilerini ve dosya özet değerini sınasın.
5. **Git kapsamını dar tut.** Ham JPEG, yeniden boyutlandırılmış görsel, özellik önbelleği, geçici indirme, ağırlık ve yerel koşu klasörlerini dışarıda tut. Dört CSV’yi, kontrol kodunu, seçilen sonuç tablolarını ve çalıştırma ayarlarını sürümle. Bu aşamada mevcut üç modelin hesaplarını değiştirme.

**Birleştirme ölçütü** — Manifestin özeti aynı, veri kontrolleri geçiyor ve arkadaşımızın tahminlerinden aynı metrikler üretilebiliyor. Tahminler henüz gelmediyse bu son kontrolü bekleyen iş olarak kaydet. Model dalını entegrasyon dalından açarak pilotu bekletme.

## 3. Görselleri manifestten tamamlayalım

Paketteki README 100 dizi, ekip mesajı 80 dizi öneriyor. `excluded.csv` içindeki altı diziyle birlikte 80 aday açıklanabiliyor. Ancak `01_download.py --n 80` güncel çevrim içi listeden yeniden seçim yapıyor ve içinde tek dosya olan dizini bile atlıyor. Komutun kendisi manifesti değiştirmiyor, fakat tüm gerekli JPEG’leri getireceğini garanti etmiyor.

- İndiriciye manifestten okuma seçeneği ekle. Yalnızca listede yer alan eksik veya okunamayan dosyaları tamamla. Fazladan bulunan Cranston görüntüleri diskte kalabilir.
- Kök `data/raw/` altında Whittier ve 9 Kasım 2026 dizilerinden 162 eşleşen JPEG açılabildi. İkisi de eğitimde. Kalan **5.704** dosyayı indirirken bu iki dizinin **160 çiftiyle** pilot yapılabilir.
- Tam koşudan önce 5.866 dosyanın açıldığını doğrula. Eksikleri raporlayıp dur. Satır düşürme, yeni dizi seçme veya eşik aralığını genişletme.
- Arkadaşımızdan varsa 24 parçalı ResNet özelliklerini ve üretim ayarlarını iste. Aynı manifest, kare sırası, ön işleme ve ağırlıklar doğrulanırsa kullan. Aksi halde `03_cache_features.py` ile temiz bir önbellek oluştur. Pilot ve tam koşu çıktılarını ayır.

## 4. SmokeyNet’in yetişip yetişmeyeceğini ölçelim

**13–14 Aralık · `experiment/smokeynet`** — `05_train.py` içindeki `SmokeNet` iki modeli de LSTM ile çalıştırıyor. Tek kareli sürüm bir, zamansal sürüm iki adım kullanıyor. İkisi de parçaları dikkat ağırlıklarıyla birleştiriyor. Mevcut kodda `--models smokeynet` verilirse isim `lstm` ile bitmediğinden tek kareli model çalışır. Yeni modeli açıkça kaydet ve tanımsız adları reddet.

1. **Özgün mimariyi dene.** Eğitim dizilerinde resmi maske ve kutu etiketlerinin kapsamını say. Pakette bu etiketler yok. [Dewangan ve arkadaşları, bölümler 4.1–4.3](https://www.mdpi.com/2072-4292/14/4/1007) uyarınca iki karede 45’er örtüşen parça, paylaşılan ResNet-34, aynı konumda LSTM, konumlar arasında ViT ve kare sınıflandırıcısını dene. Parça hedeflerini bölgesel etiketlerden üret. Kare etiketini bütün parçalara kopyalama.
2. **Süreyi ölç.** Yalnızca eğitim çiftlerinde küçük bir grubun kaybının düştüğünü doğrula. Batch 1 ile başla. Isınma sonrası veri yükleme dahil en az 20 ileri ve geri adım ölç. MPS’de zaman ölçmeden önce işlemleri senkronize et. Cihazı, belleği ve süreyi kaydet. Üç eğitim için ortalama adım süresini epoch başına adım, epoch sayısı ve üç ile çarp. Doğrulama, kayıt ve rapor için zaman ayır.
3. **14 Aralık akşamı karar ver.** Etiketler, bellek ve süre uygunsa özgün mimariyle devam et. Eğitimde kapsam değişirse kullanılan çift sayısını ayrıca yaz. Test ve doğrulamayı sabit tut. Süre veya etiketler yetersizse ekipteki donmuş 24 × 512 ResNet özelliklerine konum bazlı LSTM, konum bilgisi ve küçük bir ViT ekle. Yalnız kare etiketiyle eğitilen bu sürümü **SmokeyNet uyarlaması (24 parça)** olarak raporla. İki sürüm de yetişmezse pilotu ayrı sun.

## 5. Aynı kareler üzerinde sonuç alalım

**15–16 Aralık** — Arkadaşımızdan kullandığı manifestin SHA-256 değerini, çalıştırma ayarlarını, `preds_opencv.csv`, `preds_resnet34_single.csv`, `preds_resnet34_lstm.csv` ve varsa `train_log.json` dosyalarını al. Pakette tahminler ve ağırlıklar bulunmuyor. Aynı protokolle üretilmiş tahminler varsa diğer üç yöntemi yeniden eğitmek gerekmiyor.

- Yeni modelin her satırına manifest alanlarıyla birlikte `method`, `seed`, `score` yaz. OpenCV için seed 0, derin modeller için 17, 42, 73 kullan. Pilotları nihai değerlendirme klasörüne koyma.
- `06_evaluate.py` şu anda tüm dosyaların ortak yollarını alıyor. Bunun yerine her yöntem ve seed için beklenen **779 doğrulama + 829 test** yolunu manifestle birebir karşılaştır. Eksik, fazladan veya yinelenen yol, farklı etiket ya da geçersiz skor varsa dur. Bir tahmin satırını çıkartan test bu hatayı yakalamalı. Yeni yöntemi grafiklerdeki ad ve renk listelerine ekle.
- Ağırlığı doğrulama AP’siyle seç. Eşikleri ekipteki ortak kodla yalnız doğrulamada belirle. En iyi F1 için eşitlikte düşük FPR’yi seç. Ayrıca doğrulama FPR’si en fazla %5 olan çalışma noktasını raporla. Seçimleri sabitledikten sonra testi puanla.
- Precision, recall, F1, FPR, yakalanan olaylarda ortalama ve medyan gecikme, 9 test olayında ilk 5 dakikada yakalananların oranı ve kaçırılan olay sayısını ver. Derin modellerde üç koşunun ortalamasını ve standart sapmasını göster. Önceki karenin katkısını bir ve iki adımlı ekip modelleriyle yorumla. SmokeyNet karşılaştırmasında mimari de değişiyor.

**17–18 Aralık** — Dört yöntemin ortak zaman grafiğini, hata örneklerini ve sonuç tablosunu kayıtlı tahminlerden yeniden üret. README’ye komut sırasını, kullanılan veri sürümünü, cihazı, süreleri ve makaleden sapmaları yaz. Entegrasyon ve model değişikliklerini ayrı GitHub pull request’leriyle incele. Sonraki ekip katkılarını aynı depo üzerinden al.
