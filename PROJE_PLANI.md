# Erken orman yangını dumanı tespiti

**CS 423 · Uygulama planı · 7 Aralık 2026**

**Araştırma sorusu.** Daha önce görmediğimiz bir kamerada, bir önceki görüntüyü de kullanan model, tek kareye bakan ResNet-34’e göre dumanı kaç dakika erken yakalıyor? Bu kazanç varsa kaç yanlış alarm karşılığında geliyor?

**Başarı ölçütü.** Aynı yangınlar üzerinde üç yöntemi karşılaştırabilmek, ilk alarmı görüntü üzerinde göstermek ve sonuçları tekrar üretebilmek. Zamansal modelin kazanması projenin önkoşulu değil. Dumanın görünür olduğu anı kamera kayıtlarından ölçebiliriz, gerçek tutuşma anını bilemeyiz.

## 1. İlk oturum · 60–90 dakikalık hedef

1. VS Code’da mevcut proje klasörünü aç. Python 3.11, `uv.lock`, PyTorch, torchvision, OpenCV ve notebook çekirdeği projede mevcut. Yeni bilgisayardan veya ekip arkadaşının klonundan başlarken proje kökünde `uv sync --locked` çalıştır. VS Code’da notebook çekirdeği olarak projenin `.venv/bin/python` ortamını seç.
2. İlk notebook hücresinde aşağıdaki kontrolü çalıştır. Bu plan hazırlanırken cihazda **M5 ve 24 GB birleşik bellek** görüldü. Proje ortamında CPU üzerinde ResNet-34 ileri geçişi çalıştı. PyTorch MPS desteğiyle derlenmişti, ancak çalışma oturumunda MPS kullanılabilirliği `False` döndü. VS Code sonucunu notebook’a kaydet. GPU hızını kısa eğitim denemesiyle ölç.

   ```python
   import sys
   import torch

   device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
   print(sys.executable, torch.__version__, device)
   print(torch.ones(1, device=device) + 1)
   ```

3. HPWREN dizininden renkli, gündüz çekilmiş tek bir standart yangın dizisi seç. O diziye ait JPEG’leri veya tek dizi arşivini indir. Veri klasörünü ve sonradan üretilecek büyük model ağırlıklarını ilk indirmeden önce Git dışında bırak. İndirme adresini ve dizi adını kaydet. [FIgLib veri dizini](https://www.hpwren.ucsd.edu/FIgLib/)
4. Aynı kameradan ilk dumana yaklaşık **−2, 0 ve +3 dakika** uzaklıktaki görüntüleri yan yana aç. Başlıklarına dosyadan okuduğun gerçek saniye farkını yaz. İlk dumanı tam çözünürlükte büyüt, ardından modelin göreceği boyutta yeniden göster. Küçültünce duman siliniyorsa model girdisini seçmeden bunu görün.

**Oturumun sonunda** ekipten biri bu üç fotoğraf üzerinden dumanın nerede başladığını, hangi karenin pozitif sayıldığını ve gecikmeyi nereden ölçeceğinizi anlatabilmeli.

## 2. Beş notebook ve her birinin bitiş koşulu

Notebook’ları `notebooks/` altında tut. Her biri bir soruyla açılsın, girdisini diskten okusun, bir sonucu kaydetsin ve gözleme dayalı kısa bir yorumla bitsin. Bir önceki notebook’un bellekte açık olmasına bağımlı hücre yazma. İlk sürümde ortak eğitim altyapısı kurmaya gerek yok. İki modelde birebir tekrarlanan eğitim veya tahmin kodu oluştuğunda mevcut Python paketine küçük bir ortak fonksiyon taşı.

### 01_veri_ve_bolme.ipynb · Hangi görüntüleri karşılaştırıyoruz?

1. Özgün çalışmanın 315 dizisinden uygun bulunan 270 dizinin listesini başlangıç noktası al. Yazarlar gece, monokrom ve duman varlığı şüpheli dizileri çıkardı. Güncel arşiv büyüdü. Dizileri adlarıyla eşleştir, eksik veya elenenleri gerekçesiyle kaydet. Önce birkaç farklı kamera ve olay üzerinde kodu dene, ardından sabit çalışma listesine uygula. [Makalenin veri hazırlığı, bölüm 3.2](https://www.mdpi.com/2072-4292/14/4/1007) · [Yazarların veri hazırlık dosyaları](https://gitlab.nrp-nautilus.io/-/snippets/63)
2. Her JPEG için bir satır üret. Gerekli alanlar `path, sequence_id, camera_id, event_id, timestamp, offset_s, label, split`. Standart FIgLib dosyasında ilk sayı çekim zamanı, ikinci sayı o kamerada ilk görünür dumana göre saniye farkıdır. Örneğin `1720455951_+00000.jpg` referans anıdır. Başlangıç etiketi olarak negatif farkı 0, sıfır ve sonrasını 1 al. Varsa yayımlanmış kare etiketleriyle uyuşmazlıkları incele. Dosya adı ve zaman farkı modellerin girdisine girmesin. [Dosya adı tanımı](https://www.hpwren.ucsd.edu/FIgLib/)
3. Fiziksel yangını `event_id`, kamera bakışını `camera_id`, o kameranın o yangına ait kaydını `sequence_id` ile tanımla. Aynı yangın birden çok kameradan görünüyorsa ad ve tarih varyasyonlarını incele. Aynı bakışın farklı yazımlarını tekilleştir. Eksik kareleri, bozuk dosyaları, tekrarlanan zamanları ve sıfır referansını kontrol et.
4. Kamera veya yangın paylaşan dizileri birbirine bağla. Doğrudan veya dolaylı bağlanan diziler birlikte kalır. Örneğin A ve B kameraları X yangınını gördüyse A’nın Y yangını da aynı gruptadır. Bu grupları bölmeden dizi sayılarını yaklaşık %70 eğitim, %15 doğrulama, %15 test olacak şekilde dağıt. Gerçek kamera, olay, dizi, pozitif ve negatif kare sayılarını her bölüm için yaz. Büyük bir grup hedef oranı engelliyorsa gerçekleşen oranı veya gerekçeli daha küçük bir alt kümeyi raporla.
5. Eğitim–doğrulama, eğitim–test ve doğrulama–test çiftlerinin her birinde hem kamera hem olay kesişimini kontrol et. Altı sonucun da sıfır olduğunu göster. Deneyler boyunca aynı `manifest.csv` dosyasını kullan. Pilot modelin eğitiminde yalnızca nihai eğitim bölümünden örnek kullan.
6. İki kare kullanan yöntemler için aynı dizinin önceki ve şimdiki karesini zamana göre eşleştir. Pilot başlangıç kuralı olarak aralık 90 saniyeyi aşıyorsa çifti atla. İlk kareyi, eksik geçmişi ve bu kural yüzünden elenen sayıları kaydet. Üç yöntemi aynı değerlendirilebilir hedef karelerde puanla. Gecikmenin sıfır noktasını, bir çift elendiğinde ileri kaydırma.

**Hazır olduğunun kanıtı:** Üç örnek görüntü, bölümler için bir sayım tablosu, sıfır çakışma ve kaydedilmiş veri listesi. Önce bu aşamayı bitir. Yanlış bölünmüş veride yapılan tüm eğitimler tekrarlanır.

### 02_opencv.ipynb · Öğrenilmiş ağırlıklar olmadan dumanı bulabilir miyiz?

1. Aynı kameradan ardışık iki kare al. `cv2.absdiff` ile değişen bölgeleri çıkar.
2. Güncel kareyi HSV renk uzayına çevir. Düşük doygunluk ve uygun parlaklık aralığındaki gri/beyaz adayları seç. Hareket ve renk maskelerinin kesişimini al.
3. Morfolojik açma ile küçük gürültüyü temizle, kapama ile yakın parçaları birleştir. En büyük aday bölgenin alanını kare alanına bölerek bir skor üret. Başlangıç için tek ve açıklanabilir bir alarm kuralı yeterli.
4. Bir gerçek duman ve bir bulut örneğinde orijinal kare, fark, maske ve son kararı yan yana göster. Birkaç eşik seçeneğini yalnızca doğrulama bölümünde dene. Gelecek karelerden hesaplanan bir arka plan kullanma. [OpenCV morfolojik işlemler](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html)

**Çıktı:** Kare başına skor ve örnek maske görseli. Klasik yöntemin yanlış alarmına hangi kuralın yol açtığını gösterebilmelisin.

### 03_resnet34.ipynb · Tek fotoğraf ne kadar bilgi veriyor?

1. Torchvision’daki ImageNet ağırlıklı ResNet-34’ü yükle, çıkış katmanını tek duman skoru verecek şekilde değiştir. Tek kare kullanan bu modelin girdisi yalnızca o andaki RGB görüntüdür. [ResNet-34 ve ağırlıklar](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet34.html)
2. En-boy oranını koru. Pilot için uzun kenarı 640 piksel dene, orijinal görüntüyle karşılaştır. Ufku veya kenardaki dumanı kesen merkez kırpmasından kaçın. Görsel incelemeyi eğitim örneklerinde yap. Ağırlıklara uygun kanal normalizasyonunu uygula.
3. Önce omurgayı dondurup son katmanı eğit. Eğitim etiketleri, kayıp ve tahminler makul görünüyorsa son ResNet bloğunu açıp düşük öğrenme oranıyla ince ayar yap. Başlangıç denemesi için batch 2–4, tam hassasiyet ve notebook’ta `num_workers=0` kullan. Bellek ve süreye göre artır. [Transfer öğrenme uygulaması](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
4. İlk olarak küçük bir eğitim grubunda kaybın düşebildiğini doğrula. Sonra her epoch sonunda doğrulama skorunu kaydet, önceden seçilen doğrulama ölçütüne göre en iyi ağırlığı sakla. Sabit bütçe ve erken durdurma kullan. Aynı split üzerinde üç eğitim başlangıcı çalıştır, örneğin 17, 42, 73.

**Çıktı:** Eğitim/doğrulama eğrisi, ağırlıklar, her kare için skor. Sunumda tek bir girdiyi yükleyip skorunu gösterebilmelisin.

### 04_zamansal_model.ipynb · Önceki kare kararı iyileştiriyor mu?

1. Bir çiftte önceki kareyi sola, güncel kareyi sağa koy. Hedef etiket sağdaki kareye aittir. Eğitimde kırpma veya çevirme uygularsan iki kareye aynı geometrik dönüşümü uygula.
2. **Asıl hedef SmokeyNet.** Makalenin Şekil 2’sini takip et. İki görüntü aynı konumlardan küçük parçalara ayrılır. Paylaşılan ResNet-34 her parçayı özellik vektörüne çevirir. LSTM aynı konumun geçmiş ve güncel vektörlerini işler. Vision Transformer (ViT) farklı konumları bir araya getirip kare kararına katkı sağlar. Orijinal ayarda bir karede 45 parça vardır. Tek çift böylece CNN’den 90 parça geçirebilir. [Makale, bölümler 4.1–4.2](https://www.mdpi.com/2072-4292/14/4/1007) · [Yazarların uygulaması](https://gitlab.nrp-nautilus.io/anshumand/pytorch-lightning-smoke-detection)
3. Önce eğitim bölümüne düşen resmi kutu/maske etiketlerinin kapsamını say. Orijinal eğitimde bunlardan parça düzeyinde hedef üretilir. Dumanlı görüntünün her parçasını pozitif saymak hatalıdır. Eksik bölgesel etiketi olan görüntülerde parça kaybını maskele veya orijinal çalışmadaki dışlama kuralını açıkça uygula. Kullanılan eğitim kareleri farklıysa yöntem tablosunda belirt.
4. Mac’te batch 1, iki kare ve küçük bir eğitim örneğiyle tam bir ileri/geri geçiş dene. Veri yükleme dahil birkaç ısınma adımından sonra en az 20 adım ölç. MPS kullanılıyorsa süreyi okurken `torch.mps.synchronize()` ile işlemlerin bitmesini bekle. Tam eğitim bütçesini ortalama adım süresi × epoch başına adım × planlanan epoch × üç seed üzerinden tahmin et. Doğrulama ve dosya yazımı için ayrıca süre bırak.
5. **Karar noktası 8 Aralık akşamı.** Gerekli etiketler, bellek ve süre uygunsa tam SmokeyNet ile devam et. Uygun bir uzak GPU zaten erişilebiliyorsa aynı notebook, split ve ayarlarla oraya taşı. Aksi halde öneride izin verilen **ResNet-34 + LSTM** yedeğine geç. Bu sürümde önceki ve güncel tam karenin 512 boyutlu ResNet vektörleri LSTM’ye girer, son çıktı duman skorunu verir. Donmuş omurga kullanıyorsan kare özelliklerini bir kez kaydetmek eğitimi kısaltır. Kaydedilmiş özellikler kullanıldığı sürece omurga sabit kalır. Yöntemin adını sonuçlara aynen yaz.
6. Yedek modeli kullanırsan tek kareli modelle aynı girdi boyutunu, mümkünse aynı omurga ağırlıklarını ve dondurma düzenini kullan. Tam SmokeyNet kıyası parçalara bölme ve ViT etkisini de içerir. Yalnız önceki karenin katkısını iddia etmek istersen aynı mimari ve eğitim düzeninin tek zaman adımlı sürümüyle ayrı bir kontrollü deney gerekir. Bu ek deneyi ancak ana kıyas bittiyse yap.

**Çıktı:** Hangi mimarinin gerçekten çalıştığı, cihaz ve adım süresi, bir çift için doğru boyutta model çıktısı ve üç seed’in tahminleri.

### 05_sonuclar.ipynb · Daha erken alarmın bedeli ne?

1. Üç yöntemin tahminlerini aynı biçime getir. Her satırda yöntem, seed, dizi/kare kimliği, zaman, gerçek etiket ve ham skor olsun. Her model için doğrulamada F1’i en yüksek yapan alarm eşiğini seç. Eşitlikte daha düşük FPR seç. Eşiği ve ağırlıkları kilitledikten sonra test bölümünü değerlendir.
2. Kare düzeyinde **precision** (alarmların kaçı doğru?), **recall** (dumanlı karelerin kaçı bulundu?), **F1** (precision ve recall’un harmonik ortalaması) ve **FPR** (dumansız karelerin kaçı alarm üretti?) raporla. FPR’nin paydası tüm dumansız karelerdir.
3. Her kamera dizisinde o kamerada görünür duman başladıktan sonraki ilk doğru alarm zamanını bul. Gecikmeyi zaman damgalarının farkından dakika olarak hesapla. Önceki alarmları yanlış pozitif say. **Örnek:** Duman 14.03’te görünür, model 14.01 ve 14.05’te alarm verirse sonuç bir erken yanlış alarm ve iki dakika gecikmedir.
4. Aynı yangının birden fazla kamera kaydı varsa fiziksel olay tablosunda tek satır tut. Başlangıç olarak herhangi bir kameradaki en erken görünür dumanı, alarm olarak kendi kamerasındaki başlangıçtan sonra gelen en erken doğru alarmı al. Tek kameralı olayda bu hesap dizi gecikmesine eşittir. Hiç doğru alarm yoksa olayı “kaçırıldı” olarak işaretle. Ortalama ve medyan gecikmeyi yakalanan olaylar üzerinde, **5 dakika içinde yakalananların oranını tüm test olayları üzerinde** hesapla. Kaçırılan olay sayısı ve toplam olay sayısını yan yana yaz.
5. Derin modellerin her birini üç eğitim seed’i için ayrı değerlendir, sonra ortalama ± standart sapma ver. Aynı manifesti kullanan deterministik OpenCV için tek satır yeterli. Bir tabloya F1, precision, recall, FPR, ortalama/medyan gecikme, ≤5 dk oranı ve kaçırılan olayları koy.
6. Aynı test yangınında üç yöntemin skorunu zamana karşı çiz, ilk dumanı ve ilk alarmları işaretle. Ardından bir erken başarı, bir bulut/sis/parlama yanlış alarmı ve mümkünse bir kaçırılmış ince duman göster. Gözlemlediğin nedene dair belirsizlik varsa bunu yorum olarak belirt.

**Çıktı:** Bir kıyas tablosu, bir zaman grafiği, açıklamalı hata örnekleri. FIgLib’de yangın çevresindeki kısa pencereler ölçülür. Bu FPR’den gün boyu çalışan bir sistem için günlük yanlış alarm sayısı çıkarılamaz.

## 3. Uygulanabilir takvim

7 Aralık başlangıcına göre önerilen iş paylaşımı aşağıda. Öneride deney analizi 10 Aralık, rapor ve kod 18 Aralık, sunum 18–25 Aralık. 10 Aralık hedefinin uygulanabilirliği cihazda ölçülen eğitim süresine bağlı.

| Tarih | Ekipteki iş | Gün sonunda kontrol |
|---|---|---|
| 7 Aralık | Caner veri listesini başlatır. Eylül bir görüntü çiftinde OpenCV maskesini kurar. Kaan çekirdeği ve iki kareli model girdisini kontrol eder. | Tek olay görünür, etiket ve saat doğru okunur. |
| 8 Aralık | Caner bölmeleri ve etiket kapsamını sabitler. Eylül tek kare modelini dener. Kaan zamansal modelin süre ve bellek ölçümünü yapar. | Sıfır çakışma, ilk doğrulama skorları ve yazılı mimari kararı. |
| 9–10 Aralık | Eylül ve Kaan derin modellerin seed koşularını yürütür. Caner ortak metrikleri önce oyuncak bir zaman çizelgesinde kontrol eder. | Hedef üç yöntem ve altı derin eğitim koşusudur. Yetişmeyen koşular varsa 10 Aralık çıktısı pilot olarak adlandırılır, tamamlanan koşular ayrı belirtilir. |
| 11–14 Aralık | Gerekirse kalan koşuları tamamlayın. Ayarlar kilitliyken testi puanlayın. Gecikme grafiğini ve hata örneklerini çıkarın. | Her rapor sayısı belirli bir tahmin dosyasından yeniden üretilebilir. |
| 15–18 Aralık | Eylül 6–10 sayfalık IEEE raporunu birleştirir. Caner README ve kod ZIP’ini hazırlar. Kaan mimariyi, deney ayarlarını ve şekilleri doğrular. | Temiz bir çekirdekten notebook’lar sırayla çalışır. README verinin adresini, çalıştırma sırasını, süreyi, donanımı ve kaynakları içerir. |
| 18–25 Aralık | 10–15 slaytla 10–15 dakikalık sunumu prova edin. | Her ekip üyesi bir yöntemi, bir metriği ve bir hatayı kendi cümlesiyle açıklayabilir. |

**Projeyi küçük tutma kuralı.** Sürüm kontrolünde notebook’lar, kilit dosyası, göreli yollar kullanan veri listesi, küçük sonuç tabloları ve README yeterli. Ham JPEG’leri, geçici önbelleği ve büyük ağırlıkları ayrı tut. Sonuç notebook’u kayıtlı tahminleri okumalı ki sunum provasında altı eğitimi baştan çalıştırmak gerekmesin.

## 4. Önce ne öğrenmeli?

| Sıra ve önerilen süre | Konu | Öğrendiğini gösteren küçük görev |
|---|---|---|
| 1 · 30 dk | FIgLib etiketi, görünür duman ve kamera/olay ayrımı | Bir dosya adından etiketi çıkar. Aynı yangına ait iki kameranın neden bir arada kalacağını anlat. [FIgLib](https://www.hpwren.ucsd.edu/FIgLib/) |
| 2 · 40 dk | Kare farkı, HSV ve morfoloji | Bir bulutun neden iki kuralı da geçebildiğini maske üstünde göster. [OpenCV](https://docs.opencv.org/4.x/d9/d61/tutorial_py_morphological_ops.html) |
| 3 · 60 dk | PyTorch görüntü boyutları, transfer öğrenme, dondurma ve fine-tuning | Bir batch’in boyutunu yazdır. Omurgayı dondurunca hangi ağırlıkların güncellendiğini göster. [PyTorch dersi](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) |
| 4 · 45 dk | ResNet özelliği, LSTM’de zaman, ViT’de bölgeler | Şekil 2’ye bakıp iki karede aynı konumdaki duman parçasının izlediği yolu anlat. Önce makalenin 3.2, 4.1 ve 4.2 bölümlerini oku. [SmokeyNet](https://www.mdpi.com/2072-4292/14/4/1007) |
| 5 · 30 dk | FPR, eşik seçimi, gecikme ve kaçırılan yangın | Eşiği düşürünce alarmların ve gecikmenin nasıl değişebileceğini beş karelik bir örnekte hesapla. [Makalenin metrikleri, bölüm 5.3](https://www.mdpi.com/2072-4292/14/4/1007) |
| Gerektiğinde · 10 dk | Mac GPU’sunda tensör ve model çalıştırma | Bir model ve girdisini aynı cihaza taşı, ileri/geri geçiş yap, süreyi kaydet. [PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html) |

## 5. Sunumun omurgası ve prova soruları

**Önerilen akış, 10 slayt:** (1) İlk dumanı izleyiciye buldurun. (2) Araştırma sorusunu koyun. (3) Bir FIgLib dizisinin zaman çizelgesini gösterin. (4) Kamera ve olay ayrımını bir örnekle açıklayın. (5) OpenCV maskesini gösterin. (6) ResNet’in gördüğü tek kareyi gösterin. (7) Zamansal modelin gördüğü çifti ve kullandığınız mimariyi açıklayın. (8) Üç yöntemin sonuçlarını aynı tabloda kıyaslayın. (9) Bir yangının gecikme grafiğiyle bir başarısızlığı yan yana koyun. (10) Araştırma sorusuna kendi sayılarınızla cevap verin ve ölçümün sınırını belirtin.

| Gelebilecek soru | Cevabın dayanağı |
|---|---|
| Kareleri rastgele bölseydiniz ne olurdu? | Komşu dakikalar neredeyse aynı manzarayı gösterir. Bölüm tablosunda eğitimin ve testin farklı kamera ve yangınlardan geldiğini göster. |
| F1 yüksekse model dumanı erken bulmuş mudur? | Geç evrede yoğun dumanı çok iyi sınıflandırıp ilk birkaç dakikayı kaçırabilir. F1 ile ≤5 dk oranını birlikte göster. |
| Çok erken alarm veren model neden kazanmadı? | Duman başlamadan gelen alarm yanlış pozitiftir. Zaman çizelgesinde bir örneği ve modelin FPR’sini göster. |
| Zamansal model neden daha iyi veya kötü çıktı? | Aynı olay için görsel ve skor eğrisini aç. Tam SmokeyNet kullanıldıysa zaman, parça çözünürlüğü ve ViT etkilerinin birlikte değiştiğini açıkla. |
| Makaledeki sayılardan neden farklısınız? | Kullanılan diziler, kamera/olay bölmesi, çözünürlük, etiket kapsamı, eşik ve gerçekten eğitilen model üzerinden yanıtla. |
| Bu model başka bir yerde çalışır mı? | Test görülmemiş FIgLib kameralarını kapsar. Başka bir ülke, gece görüntüsü ve kesintisiz gün boyu izleme ayrı doğrulama gerektirir. |

Rapor ve slaytlarda kullanılan görüntüleri HPWREN / UC San Diego’ya atfet, Dewangan ve arkadaşlarının makalesini kaynakçaya ekle. Yayımlanan sonuçlar için HPWREN sayfasındaki güncel atıf satırını ve kullanım beyanını kontrol et. [Veri kullanım ve yayın koşulları](https://www.hpwren.ucsd.edu/cc.html)
