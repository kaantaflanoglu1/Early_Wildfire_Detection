# SmokeyNet uyarlaması · 24 parça

13 Aralık 2026 · Apple M5, 24 GB · MPS · PyTorch 2.15.0 · `team_v1`

**Sonuç.** Üç eğitim koşusunda da doğrulama F1’ine göre seçilen eşik, dokuz test yangınının sekizinde ilk görünür dumandan önce en az bir yanlış alarm üretti. Duman başladıktan hemen sonra gelen alarmın tek başına erken tespit başarısı sayılması yanıltıcı olur.

## Test sonuçları

Ağırlıklar ve eşikler 779 doğrulama çiftiyle seçildi. Testte her koşu için 829 hedef kare, 11 dizi ve 9 olay kullanıldı. Karelerin 426’sı dumanlı, 403’ü dumansızdı. Her satırda eşikler ilgili seed’in doğrulama sonuçlarına dayanır.

| Eşik seçimi | Seed | Test F1 | Precision | Recall | FPR | İlk 5 dk | Kaçan | Yakalananlarda ort. gecikme |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| En iyi F1 | 17 | %57,2 | %50,6 | %65,7 | %67,7 | 7/9 | 0/9 | 2,33 dk |
| En iyi F1 | 42 | %56,4 | %50,3 | %64,3 | %67,2 | 7/9 | 1/9 | 1,25 dk |
| En iyi F1 | 73 | %59,6 | %53,2 | %67,8 | %63,0 | 6/9 | 0/9 | 4,89 dk |
| FPR ≤ %5 | 17 | %9,8 | %100 | %5,2 | %0 | 1/9 | 5/9 | 19,25 dk |
| FPR ≤ %5 | 42 | %31,1 | %55,8 | %21,6 | %18,1 | 3/9 | 4/9 | 4,41 dk |
| FPR ≤ %5 | 73 | %0 | — | %0 | %0 | 0/9 | 9/9 | — |

En iyi F1 ayarında üç seed ortalaması ve örnek standart sapması F1 için %57,8 ± 1,7 puan, FPR için %66,0 ± 2,6 puan, ilk beş dakikada tespit için %74,1 ± 6,4 puandır. Her kareye alarm veren bir kuralın bu testteki F1’i %67,9, FPR’si %100 olur. Bu karşılaştırma F1’in tek başına yetersizliğini gösterir.

%5 sınırı doğrulama kümesine aittir. Seed 42 testte bu sınırı aştı. Seed 73 bu ayarda hiç alarm vermediği için precision ve gecikme tanımsızdır. Ortak betik bu durumda precision yerine 0 yazar. FPR, dumansız kareler içindeki yanlış alarm oranıdır. Bu kısa kliplerden günlük yanlış alarm sayısı hesaplanamaz.

## Eğitim ve seçim

| Seed | Seçilen / çalışılan epoch | Doğrulama AP | Test AP | F1 eşiği | Düşük FPR eşiği |
|---|---:|---:|---:|---:|---:|
| 17 | 8 / 14 | %74,6 | %63,8 | 0,048001 | 0,997524 |
| 42 | 10 / 16 | %68,3 | %56,3 | 0,030462 | 0,995292 |
| 73 | 11 / 17 | %73,4 | %60,2 | 0,232440 | 0,998457 |

- 5.866 kare için donmuş ResNet-34 özelliklerini çıkarmak 435 saniye sürdü. Üç eğitimin doğrulama ve kayıt dahil toplam süresi 31,5 saniyeydi. Test ve grafikler bu sürelere dahil değil.
- Eğitim 4.079 çiftle yapıldı. Pilot ağırlıkları kullanılmadı. İki karede aynı konumdaki parçalar LSTM’ye girer, iki katmanlı ViT parçalar arası bilgiyi birleştirir. 582.657 parametre eğitildi. Eğitim ayarları [README](README.md) içinde.
- Dört eğitim dizisinden 32 çiftle yapılan ayrı kontrol 40 adımda tam doğruluğa ulaştı. Tam eğitimde kayıp azalmaya devam ederken doğrulama AP’si geriledi. Yeni kameralara genelleme zayıf. Gelecek deneylerde eşik ve model değişikliklerini yalnızca eğitim ve doğrulama üzerinden seçin.
- Her seed için kayıtlı doğrulama skorları seçilen ağırlıklar yeniden yüklenerek kontrol edildi. Ortak değerlendirme betiğinin hesapladığı altı eşik kayıtlı eşiklerle aynı. Modeli diğer üç yöntemle karşılaştırmak için ekibin tahmin dosyaları gerekiyor.

## Referans dosyaları

- [Ekip formatındaki tahmin CSV’si](experiments/smokeynet_v1/share/runs/preds_smokeynet.csv) · [Yerel model adıyla aynı tahminler](experiments/smokeynet_v1/preds_smokeynet_24.csv)
- [Eğitim ve doğrulama eğrileri](experiments/smokeynet_v1/training.png) · [Ayarlar ve eşikler](experiments/smokeynet_v1/selection.json) · [Her koşunun sonuçları](experiments/smokeynet_v1/results_per_seed.csv)

[Deney planındaki](SMOKEYNET_DENEY_PLANI.md) komutla olay gecikmelerini `results/event_delays.csv` dosyasında yeniden üretebilirsiniz. Görselleri indirdikten sonra `--metrics-only` seçeneğini kaldırırsanız zaman çizelgesi, tespit eğrisi ve hata örnekleri de üretilir.

Görüntü kaynağı HPWREN / University of California San Diego. Bu çıktılar ders projesi kapsamında elde edildi.
