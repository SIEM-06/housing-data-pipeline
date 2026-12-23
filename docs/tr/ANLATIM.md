# housing-data-pipeline: Anlatım Rehberi

Bu dosya senin için, Arda. Projeyi mülakatta kendi cümlelerinle anlatabilmen için yazıldı. Rakamların hepsi `reports/` klasöründeki dosyalardan geliyor; ezberlemeden önce bir kez `make pipeline` çalıştır ve aynı rakamları kendi ekranında gör.

## 1. Üç uzunlukta anlatım

### 30 saniye

> "Seattle çevresinden 21 bin ev satışı var. Okulda bunu tek bir notebook'ta yapmıştık. Ben aynı fikri gerçek bir ürün olarak kurdum: haritada bir noktaya tıklıyorsun, evi tarif ediyorsun, fiyatı, fiyat aralığını ve bu tahminin dayandığı beş eski satışı görüyorsun. Arkasında tek komutla çalışan bir veri hattı var. En önem verdiğim şey dürüst ölçüm: modeli hep gelecekteki satışlarda test ettim. Emlakçıların yaptığı gibi yakındaki benzer satışlara bakmayı ekleyince ortalama hata 73 bin dolardan 67 bine, sistemli düşük tahmin yüzde 5,4'ten 2,8'e indi."

### 2 dakika

> "Veri katman katman ilerliyor. Raw'da kaynak olduğu gibi duruyor. Clean'de temizlik var: 21.613 satırdan 21.419 kalıyor ve çıkan 194 satırın her birinin nedeni yazılı. Marts'ta DuckDB ile dört SQL tablosu üretiliyor. Features katmanında her ev için, ondan önce satılmış en benzer on ev bulunuyor. Her sınırda pandera ile şema kontrolü var; geçmezse hat duruyor.
>
> Kritik kural şu: bir evin emsalleri sadece o evden en az bir gün önce satılmış evler olabilir. Yoksa model geleceği görmüş olur. Bunu kanıtlayan bir testim var: sonraki bütün fiyatları 100'le çarpıyorum, hiçbir özellik değişmiyor.
>
> Model LightGBM ile XGBoost'un ortalaması. 10 Mart 2015'ten önceki satışlarla eğittim, sonraki 4.329 satışta test ettim: ortalama hata 67.384 dolar, yani yüzde 12. Emsaller olmadan aynı model 72.694 dolar hata yapıyor.
>
> Bir de geriye dönük bir oynatma yaptım: Aralık'ta dondurulan model Mayıs'ta yüzde 6,7 düşük tahmin ediyor, her ay yeniden eğitilen yüzde 2'de kalıyor. Yani bu modeli ayakta tutan şey düzenli eğitim.
>
> Son olarak FastAPI ile servis ediliyor: anahtar ortam değişkeninden, hatalı girdi 422, yanlış anahtar 401. Docker ile tek komutta kalkıyor ve GitHub Actions her push'ta bütün hattı baştan çalıştırıyor."

### 5 dakika

2 dakikalık anlatımın üzerine şunları ekle:

> "**Birincisi, aykırı değerleri silmedim, işaretledim.** 3 çarpı IQR kuralı 1,6 milyon doların üstündeki 422 evi buluyor. Bunlar hata değil, gerçek ve pahalı evler. Silersem metrikler güzelleşir ama model sessizce 'sadece ucuz evlerde çalışırım' demiş olur.
>
> **İkincisi, modeli test verisine bakmadan seçtim.** Eğitim döneminin son yüzde 20'sini doğrulama için ayırdım; tarif de ayarlar da orada seçildi. Örneğin takvim özelliği denedim. Doğrulamada işe yaramadı, o yüzden koymadım. Sonradan baktım, testte daha iyi sonuç verecekmiş. Yine de değiştirmedim, çünkü test sonucuna göre seçim yaparsan test artık test olmaz.
>
> **Üçüncüsü, fiyat aralığı ölçülü.** İki kantil modeli her evin belirsizliğini öğreniyor, sonra daha yeni bir satış bloğuyla genişlik düzeltiliyor. Hedef yüzde 80'di, görülmemiş satışlarda yüzde 78 tuttu. Kaçırdıklarında genelde ev aralığın üstüne satılmış, çünkü piyasa yükseliyordu.
>
> **Dördüncüsü, emsaller rastgele bölmede hiç işe yaramıyor.** Rastgele bölmede 63.291'e karşı 63.696 dolar, yani biraz daha kötü. Çünkü emsalin değeri piyasadan haber getirmesi, rastgele bölme ise o haberi zaten sızdırıyor. Zaman bölmesi yapmasaydım bu fikri çöpe atardım.
>
> **Beşincisi, doğru boyutta araç.** 21 bin satır için Spark gereksiz. DuckDB dört tabloyu saniyenin beşte birinden kısa sürede üretiyor. Aynı hesabı PySpark ile de yazdım: sonuç aynı, 15 ila 34 saniye.
>
> Zayıf yanları: ucuz evleri yüksek, pahalı evleri düşük tahmin ediyor. 300 bin doların altında ilk sürümden de kötü. Tek bölge ve 13 ay veri var, buluta kurulmadı, aylık eğitimi başlatan bir zamanlayıcı yok."

## 2. Parçalar: ne yapıyor, neden öyle

| Parça | Ne yapıyor | Neden böyle |
|---|---|---|
| `scripts/download_data.py` | CSV'yi GitHub'daki sabit bir commit'ten indirir; SHA-256, sütun adları ve satır sayısını kontrol eder | Veri değişirse ya da yarım inerse hat en başta dursun. Veri dosyasını repoya koymuyoruz |
| `config/pipeline.yaml` | Bütün dosya yolları, temizlik eşikleri, model ayarları | Kodun içinde sabit sayı olmasın. Yanlış yazılmış bir ayar adı program açılırken hata verir |
| `ingest` aşaması | CSV'yi tipleri belli bir Parquet dosyasına çevirir (`lake/raw`) | Ham veriyi hiç değiştirmeden saklarız; temizlik kuralı değişirse yeniden indirmeden baştan oynatırız |
| `clean` aşaması | Tarihi çevirir, çift kayıtları ve geçersiz oda sayılarını atar, metrekareye çevirir, yeni sütunlar ekler (`lake/clean`) | Analiz de model de sadece bu katmanı okur; herkes aynı "satış" tanımını kullanır |
| `transforms.py` | Her temizlik adımı ayrı, saf bir fonksiyon | Tek tek test edilebilsin. Her fonksiyon kaç satırı neden attığını da döndürür |
| `schemas.py` | pandera şemaları: raw, clean ve her mart için | Katmanlar arası sözleşme. Örnek: clean katmanında aynı ev iki kez olamaz |
| `manifest.py` | Her adım için giren satır, çıkan satır, atılma nedeni, süre | "Bu 194 satır nereye gitti?" sorusunun cevabı dosyada yazılı |
| `sql/*.sql` + `analytics.py` | DuckDB, clean Parquet'i okuyup dört SQL dosyasını çalıştırır, sonuçları `lake/marts` altına yazar | SQL ayrı dosyada durur, gözden geçirilebilir. DuckDB sunucu istemez |
| `comps.py` | Her ev için, en az bir gün önce satılmış en benzer on satışı bulur | Emlakçı yöntemi. Benzerlik: uzaklık, büyüklük, yapı notu, yaş, arsa. Geleceğe bakması kodla engelli |
| `backtest.py` | Aralık-Mayıs arasını ay ay yeniden oynatır: her ay eğit, o ayı tahmin et | "Gerçekte kullansaydık ne olurdu" sorusunun cevabı |
| `intervals.py` | Fiyat aralığını öğrenir ve daha yeni satışlarla düzeltir | Aralığın gerçekten kaç kez tuttuğu ölçülmeli |
| `features.py` | Modelin kullandığı 24 özellik (19 ev bilgisi, 5 emsal bilgisi), model tarifleri, posta kodu kodlaması | Fiyattan türetilen sütunlar (metrekare fiyatı gibi) özellik olamaz; bunu kod da test de engeller |
| `splits.py` | Zamana göre ve rastgele bölme | İkisini yan yana koyunca rastgele bölmenin ne kadar iyimser olduğu görünür |
| `evaluation.py` | MAE, MAPE, R², bootstrap güven aralığı, fiyat bandına göre hata | Tek bir rakam yerine "bu rakam ne kadar oynar" ve "nerede kötü" sorularını cevaplar |
| `modelling.py` | Bütün modelleri iki bölmede eğitir, MLflow'a yazar, şampiyonu seçer, raporları ve grafikleri üretir, modeli kaydeder | Deney takibi olmadan "hangi ayarla hangi sonucu almıştım" unutulur |
| `serving.py` + `app/main.py` | İsteği doğrular, tahmin + aralık + emsaller + sürüm döner; harita sayfasını sunar | Model bir dosya olarak kalmasın, başka bir programın çağırabileceği bir servis olsun |
| `spark/` | Aynı posta kodu hesabının PySpark hali | Mantığın motora bağlı olmadığını gösterir; büyük veride yol haritası |
| `tests/` | 101 test, sahte (sentetik) veriyle, internet gerektirmez | Her dönüşümün, sözleşmenin, API'nin hem doğru hem hatalı durumları sınanır |

### Küçük örnek: sızıntı neden tehlikeli

Diyelim posta kodu 98039'da ortalama fiyat 1,9 milyon dolar. Bu ortalamayı bütün veriden hesaplarsan, test evinin kendi fiyatı da ortalamanın içindedir. Model test sırasında cevabın bir kısmını görmüş olur. Sonuç kâğıt üzerinde iyi, gerçekte kötü çıkar. Doğrusu: ortalamayı sadece eğitim satırlarından hesapla.

### Küçük örnek: zaman bölmesi neden farklı

Veri Mayıs 2014 ile Mayıs 2015 arası. Fiyatlar 2015 baharında yükseliyor. Rastgele bölmede model Nisan 2015 satışlarının bir kısmını eğitimde görüyor, yani yeni fiyat seviyesini biliyor. Zaman bölmesinde 10 Mart 2015 öncesiyle eğitiliyor, sonrasında test ediliyor; yükselişi bilmiyor. Emsaller olmadan ortalama yüzde 5,4, emsallerle yüzde 2,8 düşük tahmin ediyor. Gerçek kullanımda model her zaman bu ikinci durumdadır.

## 3. Kavramlar sözlüğü

- **Veri hattı (pipeline):** Verinin kaynaktan sonuca kadar geçtiği, sırayla ve otomatik çalışan adımlar.
- **Katmanlı veri gölü (raw / clean / marts):** Veriyi olgunluk seviyesine göre ayrı klasörlerde tutma düzeni. Ham, temiz ve özet tablolar.
- **Parquet:** Sütun bazlı, sıkıştırılmış, tipleri içinde saklayan dosya formatı. CSV'den küçük ve analizde çok daha hızlı.
- **DuckDB:** Sunucu gerektirmeyen, programın içinde çalışan analitik SQL veritabanı. "Analitiğin SQLite'ı" diye düşünebilirsin.
- **Mart:** Belli bir soruya cevap veren küçük özet tablo. Örnek: posta koduna göre metrekare fiyatı.
- **Pencere fonksiyonu (window function):** Satırları gruplamadan, her satırın yanına grubuna ait bir hesap koyan SQL özelliği. Örnek: her evin yanına kendi posta kodunun medyan fiyatı. `LAG` bir önceki ayın değerini getirir.
- **Şema doğrulama / veri sözleşmesi:** Bir tablonun hangi sütunları, tipleri ve değer aralıklarını taşıması gerektiğini kodla tanımlamak ve her çalıştırmada kontrol etmek.
- **pandera:** pandas tabloları için şema doğrulama kütüphanesi.
- **Manifest:** Bir çalıştırmanın kaydı: hangi adım kaç satır okudu, kaç satır yazdı, neden attı, kaç saniye sürdü.
- **Idempotent:** Aynı işlemi iki kez çalıştırınca sonucun değişmemesi. Burada her aşama çıktısının üzerine yazar, eklemez.
- **Atomik yazma:** Önce geçici dosyaya yaz, sonra adını değiştir. Yarım kalmış dosya asla görünmez.
- **IQR (çeyrekler arası aralık):** Verinin ortadaki yüzde 50'sinin genişliği. Q3 + 3 x IQR üstü "aykırı" sayılır.
- **Hedef sızıntısı (data leakage):** Modelin, tahmin anında bilemeyeceği bir bilgiyi eğitimde görmesi. Sonuçları sahte biçimde iyi gösterir.
- **Hedef kodlama (target encoding):** Bir kategoriyi (posta kodu) o kategorideki ortalama hedef değerle (fiyat) sayıya çevirmek.
- **Zamana göre bölme (time-based split):** Eski verilerle eğitip yeni verilerde test etmek.
- **Doğrulama kümesi (validation):** Model seçmek için kullanılan, test verisinden ayrı parça.
- **Baseline:** Karşılaştırma için en basit yöntem (herkese ortalama fiyatı söylemek gibi). Model bunu açık farkla geçemiyorsa model yoktur.
- **Ridge regresyon:** Katsayıları küçük tutmaya zorlayan doğrusal regresyon.
- **Gradient boosting:** Her biri öncekinin hatasını düzelten çok sayıda küçük karar ağacı. XGBoost, LightGBM ve scikit-learn'ün HistGradientBoosting'i bunun üç ayrı uygulaması.
- **Log hedef:** Fiyatın kendisi yerine logaritmasını tahmin etmek. Çok pahalı evlerin modeli tek başına sürüklemesini engeller.
- **MAE:** Ortalama mutlak hata. "Tahminim ortalama kaç dolar şaşıyor."
- **MAPE:** Ortalama mutlak yüzde hata. "Ortalama yüzde kaç şaşıyor."
- **R²:** Modelin fiyat farklılıklarının ne kadarını açıkladığı. 1 mükemmel, 0 ortalamayı söylemekle aynı.
- **Bias (yanlılık):** Hatanın işaretli ortalaması. Eksi ise model genelde düşük tahmin ediyor.
- **Bootstrap güven aralığı:** Test satırlarını tekrar tekrar rastgele seçip metriği yeniden hesaplayarak "bu rakam ne kadar oynar" sorusuna cevap bulmak.
- **Eşli karşılaştırma (paired bootstrap):** İki modeli aynı evler üzerinde kıyaslamak; fark sıfırı içeriyorsa "berabere".
- **Permütasyon önemi:** Bir sütunu karıştırınca hatanın ne kadar arttığı. Modelin neye yaslandığını gösterir.
- **Emsal satış (comparable sale):** Fiyatı belirlemek için bakılan, yakında ve kısa süre önce satılmış benzer ev.
- **Geriye dönük test (walk-forward backtest):** Geçmişi sırayla oynatmak: her ay sadece o güne kadar bilinenle eğit, o ayı tahmin et.
- **Harman (blend):** Birden fazla modelin tahmininin ortalaması. Hataları farklı yerlerde olduğu için ortalama biraz daha iyi çıkar.
- **Kantil regresyon:** Ortalama yerine "yüzde 10'luk alt sınır" gibi bir sınırı tahmin eden model.
- **Konformal düzeltme:** Aralığı, görülmemiş satışlarda hedef oranı tutacak kadar genişletip daraltmak.
- **MLflow:** Deney takip aracı. Her eğitimin ayarlarını ve sonuçlarını kaydeder.
- **FastAPI:** Python ile web API yazma çatısı. **pydantic** gelen veriyi doğrular.
- **API anahtarı / X-API-Key:** İstekle birlikte gönderilen gizli değer. Burada ortam değişkeninden okunur, koda yazılmaz.
- **HTTP 401 / 422 / 503:** Yetkisiz / geçersiz girdi / servis hazır değil.
- **Docker / docker-compose:** Uygulamayı bağımlılıklarıyla paketleyen kap; compose birden fazla kabı birlikte tanımlar (burada: hat işi + API).
- **CI (sürekli entegrasyon):** Her push'ta lint ve testleri otomatik çalıştıran iş akışı.
- **PySpark:** Apache Spark'ın Python arayüzü; birçok makineye dağıtık veri işleme.
- **Doğru boyutlandırma (right-sizing):** Problemin büyüklüğüne uygun araç seçmek.

## 4. Olası mülakat soruları ve iyi cevaplar

**1. Bu projeyi yapay zekâya mı yaptırdın?**
"Tasarımı ve yönlendirmeyi ben yaptım, kodu yapay zekâ kodlama ajanlarıyla (Claude Code) yazdım; bunu README'de de açıkça yazıyorum. Ajanları kendi yazdığım beceri kütüphanesiyle yönettim. Benim işim neyin yapılacağına karar vermek, sonucu sorgulamak ve doğrulamaktı. Her rakamı kendi makinemde yeniden üretebilirim ve her tasarım kararının nedenini anlatabilirim. İsterseniz herhangi bir dosyayı açıp üzerinden geçelim." (Bu cevabı verebilmek için kodu gerçekten oku: özellikle `transforms.py`, `splits.py`, `features.py`, `app/main.py`.)

**2. Projenin en zayıf yanı ne?**
"Üç şey. Bir: veri tek bölge ve 13 ay; model bugünkü piyasayı bilmiyor. İki: uçlarda yanlı; 300 bin doların altını ortalama yüzde 7,3 yüksek, 1 milyonun üstünü yüzde 9,3 düşük tahmin ediyor. Üç: kendi haline bırakılırsa piyasanın gerisinde kalıyor, aylık yeniden eğitim şart ve bunu başlatan bir zamanlayıcı kurmadım."

**3. Gerçek ortamda neyi değiştirirdin?**
"Aylık eğitimi bir zamanlayıcıya bağlar, emsal listesini her gün güncellerdim. Alarm olarak yeni satışlardaki işaretli hatayı izlerdim; geriye dönük test bunun en erken uyarı olduğunu gösteriyor. Veriyi nesne depolamaya, SQL'i bir veri ambarına taşırdım; API anahtarını bir gizli anahtar yöneticisinden alırdım; CI'da derlenen imajı güvenlik taramasından geçirirdim. Bunların eşlemesi `docs/scaling.md` içinde, ama hiçbirini kurmadım."

**4. Neden rastgele bölme yerine zaman bölmesi?**
"Çünkü model gerçek hayatta hep gelecekteki satışları tahmin eder. Rastgele bölmede model test döneminden örnekler görüyor ve fiyat seviyesini öğreniyor. Fark burada ölçülü: MAE 63.696'dan 67.384 dolara, yanlılık artı 1,6'dan eksi 2,8'e. Dahası, rastgele bölme emsal özelliğinin işe yaramadığını söylüyordu; zaman bölmesi 5 bin dolar kazandırdığını gösterdi."

**5. Aykırı değerleri neden silmedin?**
"Çünkü hata değiller, pahalı evler. Silmek metrikleri güzelleştirir ama modelin kapsamını sessizce daraltır. İşaretledim, veride bıraktım ve o evlerdeki hatayı ayrıca raporladım. Gerçekten hatalı olanları (0 oda, 33 oda) ise sildim ve saydım."

**6. Veri sızıntısını nasıl önledin, nasıl emin oldun?**
"Posta kodu kodlaması pipeline'ın içinde, sadece eğitim satırlarından öğreniyor ve eğitim içinde de çapraz hesaplanıyor. Fiyattan türeyen sütunlar özellik listesinde yok. Emin olmak için test yazdım: test fiyatlarını 100'le çarpınca tahminler değişmiyor. Emsaller için ikinci bir test var: sonraki bütün satışların fiyatını 100'le çarpınca hiçbir özellik değişmiyor. İki kez satılan evleri de teke indirdim ki aynı ev hem eğitimde hem testte olmasın."

**7. Neden DuckDB, neden Spark değil?**
"21 bin satır belleğe binlerce kez sığar. DuckDB dört tabloyu saniyenin beşte birinden kısa sürede üretiyor ve işletilecek bir sunucu yok. Aynı işi PySpark'ta da yazıp çalıştırdım: aynı sonuç, 15 ila 34 saniye. Veri tek makineye sığmadığında ya da çok kişi aynı anda sorguladığında tercih değişir."

**8. Neden iki modelin ortalaması?**
"Doğrulamada en düşük hatayı o verdi: 61.742 dolar; LightGBM 61.957, XGBoost 62.128. Farklar küçük, testte de LightGBM ile istatistiksel olarak berabere. Asıl kazanç modelden değil emsal özelliğinden geliyor: düz ridge regresyon bile emsallerle 89.726'dan 72.396 dolara indi."

**9. Bu rakama ne kadar güveniyorsun?**
"MAE için yüzde 95 bootstrap aralığı 64.610 ile 70.302 dolar. Bu tek bir test penceresi olduğu için altı aylık geriye dönük test de yaptım: her ay yeniden eğitince hata 62.905, dondurulunca 66.762 dolar. Ayarları bu dönemin ilk aylarıyla örtüşen veride seçtim, o yüzden geriye dönük testi kesin başarı ölçüsü değil, yöntem karşılaştırması olarak okuyorum."

**10. Hat yarıda kalırsa ya da iki kez çalışırsa ne olur?**
"Her aşama çıktısını geçici dosyaya yazıp sonra adını değiştiriyor, yani yarım dosya kalmıyor. İki kez çalışınca aynı dosya çıkıyor; bunun testi var. Hata olursa manifest yine yazılıyor, son tamamlanan adım görülüyor."

**11. API'yi nasıl güvenli hale getirdin?**
"Anahtar ortam değişkeninden geliyor, repoda yok. Karşılaştırma sabit zamanlı. Anahtar kontrolü gövde doğrulamasından önce yapılıyor, yani yetkisiz biri şema hakkında bilgi alamıyor. Sunucuda anahtar tanımlı değilse servis tahmin vermiyor, 503 dönüyor. Girdiler pydantic ile aralık kontrolünden geçiyor. Eksikler: hız sınırı yok, HTTPS'i önüne konacak bir katman sağlamalı, anahtar tek ve paylaşımlı."

**12. Veri kalitesini nasıl ölçtün?**
"Yedi veri kümesinde toplam 145 kontrol çalışıyor: tipler, aralıklar, tekillik, alan tutarlılığı. Rapor `reports/data_quality.md` içinde; hangi adımda kaç satır neden gitti, tablo halinde."

**13. Model en çok neye bakıyor?**
"Permütasyon önemine göre açık farkla emsallerden gelen tahmine, sonra enleme, yapı notuna ve posta koduna. Yani model 'benzer evler kaça gitti' ile başlıyor, sonra bu evin farklarını düzeltiyor."

**14. Bu model birine zarar verebilir mi?**
"Evet, yanlış kullanılırsa. Konum, gelir ve mahalle yapısıyla ilişkili. Kredi, sigorta ya da kişi hakkında herhangi bir kararda kullanılmamalı. Model kartında bunu 'amaç dışı kullanım' olarak yazdım."

**15. Proje sırasında çıkan bir sorunu ve nasıl çözüldüğünü anlat.** (davranışsal soru)
"Kurulum sırasında eğitim bir dakikadan on dakikanın üstüne çıktı. Tahmin yürütmek yerine çalışan sürecin nerede beklediğine bakıldı: scikit-learn'ün boosting'i bütün çekirdekleri almaya çalışıyordu ve makine o sırada başka işlerle doluydu. İş parçacığı sayısı ayar dosyasından sınırlandı, süre normale döndü. Bir de MLflow'un yeni sürümü eski dosya deposunu reddediyordu; SQLite'a geçildi. İkisinde de yol aynıydı: önce hatayı oku, sonra en küçük değişikliği yap." (Dürüst ol: bu sorunları kodu yazan ajan yakaladı ve çözdü, sen yönlendirdin. Kendi yaşadığın bir hata ayıklama anın varsa onu anlat; yoksa bunu "projede şöyle bir sorun çıktı, şöyle çözüldü, ben de şunu öğrendim" diye anlat. `config/pipeline.yaml` içindeki `n_threads` satırını ve `tracking.py` dosyasını göster.)

**16. Bu projede en çok ne öğrendin?**
"İyi görünen bir rakamın en şüphe edilmesi gereken rakam olduğunu. Rastgele bölme ve aykırı değer silme ikisi de sonucu güzelleştiriyor; ikisini de yapmamak daha kötü ama daha doğru bir rakam veriyor."

## 5. Canlı demo adımları

Önce evde bir kez prova et. Toplam 4-5 dakika.

| # | Komut | Ne göster | Ne söyle |
|---|---|---|---|
| 1 | `make pipeline` | Akan log satırları; sonunda "29 steps" | "Tek komut: indir, doğrula, dört katman, dokuz tarif, geriye dönük test." (3-5 dakika sürer; demodan önce çalıştır, burada sadece sonucu göster.) |
| 2 | `cat reports/data_quality.md` | Adım tablosu: 21.613 → 21.419 | "Atılan her satırın nedeni burada. 422 pahalı ev silinmedi, işaretlendi." |
| 3 | `cat src/housing_pipeline/sql/03_bargain_listings.sql` | Pencere fonksiyonu ve JOIN | "SQL ayrı dosyalarda. Her evi kendi posta kodunun medyanıyla kıyaslıyorum." |
| 4 | `reports/figures/model_split_comparison.png` dosyasını aç | İki çubuk grafiği | "Aynı model, iki test şekli. Rastgele bölme piyasanın hareket ettiğini gizliyor." |
| 5 | `export HOUSING_API_KEY=demo-anahtar` sonra `make api` | Sunucu açılıyor | "Anahtar ortam değişkeninden geliyor." |
| 6 | Tarayıcıda `http://127.0.0.1:8000` | Haritada Seattle'a tıkla, anahtarı gir, "Estimate price"; sonra evi güneye taşı ve tekrar iste | "Fiyat, aralık ve dayandığı beş satış. Aynı ev güneyde çok daha ucuz." |
| 7 | Formda yatak odası sayısını 33 yap | Kırmızı hata mesajı | "Geçersiz girdi 422 dönüyor, hangi alan olduğunu söylüyor." |
| 8 | Anahtarı yanlış gir | "Missing or invalid API key" | "Yanlış anahtar 401." |
| 9 | `make test` | "101 passed" | "Testler internet istemiyor, sahte veriyle çalışıyor." |

Terminalden göstermek istersen README'deki `curl` komutunu kullan. `make smoke` hepsini tek seferde çağırıp sonuçları yazdırır.

Bir şey ters giderse: "Canlı demoda bu olur" de ve `reports/` altındaki hazır rapor ve grafikleri göster. Hepsi repoda.

## 6. Dürüstlük notu

**Gerçek çalıştırmadan gelen rakamlar** (23 Aralık 2026, Linux, Python 3.13, 4 çekirdek):

- 21.613 → 21.419 satır; 177 + 13 + 1 + 3 = 194 atılan satır; 422 işaretli pahalı ev.
- Zaman bölmesi: MAE 67.384 $, MAPE %12,0, R² 0,899, yanlılık -%2,8. İlk sürüm: 73.172 $, %12,7, 0,884, -%5,4.
- Geriye dönük test: aylık eğitim -%0,8 yanlılık, dondurulmuş model -%2,7 (Mayıs'ta -%6,7).
- Fiyat aralığı: hedef %80, ölçülen %78,3.
- 101 test geçti; ruff temiz. API gerçekten çağrıldı; README'deki cevap o çalıştırmadan.
- Docker imajı derlendi, hat içinde çalıştı, API'den fiyat alındı. GitHub Actions bunu her push'ta tekrarlıyor.

**Doğrulanmayanlar:**

- Buluta hiçbir şey kurulmadı. Bulut eşlemesi bir tasarımdır.
- Veri dosyası Kaggle'daki asıl dosyayla bayt bayt karşılaştırılamadı. Satır sayısı, sütunlar ve format tutuyor.
- Linux dışındaki sistemler denenmedi.

**Söylememen gerekenler:** "Üretimde çalışıyor", "kullanıcıları var", "buluta deploy ettim", "gerçek evlere değer biçiyor". Bunların hiçbiri doğru değil. Doğru olan zaten yeterince iyi: çalışan, test edilmiş, dürüstçe ölçülmüş bir hat.
