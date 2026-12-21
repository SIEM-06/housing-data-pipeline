# housing-data-pipeline: Anlatım Rehberi

Bu dosya senin için, Arda. Projeyi mülakatta kendi cümlelerinle anlatabilmen için yazıldı. Rakamların hepsi `reports/` klasöründeki dosyalardan geliyor; ezberlemeden önce bir kez `make pipeline` çalıştır ve aynı rakamları kendi ekranında gör.

## 1. Üç uzunlukta anlatım

### 30 saniye

> "Bir ev satış verisi var: Seattle çevresinden 21 bin satış. Okulda bunu tek bir notebook'ta yapmıştık. Ben aynı fikri baştan, gerçek bir veri hattı olarak kurdum. Tek komutla veri iniyor, doğrulanıyor, katman katman Parquet dosyalarına yazılıyor, DuckDB ile SQL analizleri çıkıyor, fiyat modeli eğitiliyor ve API anahtarıyla korunan bir servis ayağa kalkıyor. En önem verdiğim şey dürüst ölçüm: modeli rastgele değil, zamana göre test ettim. Rastgele bölmede hata 64 bin dolar görünüyor, gerçekçi bölmede 73 bin. Ben 73 bini söylüyorum."

### 2 dakika

> "Projenin konusu ev fiyatı tahmini ama asıl göstermek istediğim şey veri mühendisliği tarafı.
>
> Veri üç katmandan geçiyor. Raw katmanında kaynak dosya olduğu gibi duruyor, sadece tipleri belli. Clean katmanında temizlik yapılıyor: iki kez satılan evlerin eski satışı, sıfır odalı ya da 33 odalı kayıtlar çıkıyor. 21.613 satırdan 21.419 satır kalıyor ve çıkan 194 satırın her birinin nedeni bir manifest dosyasında yazılı. Marts katmanında DuckDB ile dört SQL tablosu üretiliyor: posta koduna göre metrekare fiyatı, aylara göre satışlar, mahallesine göre ucuz kalan evler, yapı kalitesine göre fiyat.
>
> Her katman sınırında pandera ile şema kontrolü var. Kontrol geçmezse hat duruyor.
>
> Modelde yedi yöntemi karşılaştırdım: ortalama, posta kodu medyanı, ridge regresyon ve üç gradient boosting kütüphanesi. İki farklı şekilde test ettim. Rastgele bölmede XGBoost'un hatası 64.650 dolar. Zamana göre bölmede, yani eski satışlarla eğitip yeni satışlarda test edince 73.172 dolar. Çünkü o dönemde fiyatlar yükseliyordu ve model bunu bilemiyor; yeni satışları ortalama yüzde 5,4 ucuz tahmin ediyor. Gerçek hayatta model hep geleceği tahmin eder, o yüzden doğru rakam bu.
>
> Son olarak model FastAPI ile servis ediliyor: API anahtarı ortam değişkeninden geliyor, hatalı girdi 422, yanlış anahtar 401 dönüyor, her cevapta model sürümü var. 93 test var, hepsi geçiyor."

### 5 dakika

2 dakikalık anlatımın üzerine şunları ekle:

> "Birkaç tasarım kararını özellikle anlatmak isterim.
>
> **Birincisi, aykırı değerleri silmedim, işaretledim.** Okul versiyonunda 3 çarpı IQR kuralıyla pahalı evleri atmıştık. Burada aynı kural 1,6 milyon doların üstündeki 422 evi buluyor. Ama bunlar hata değil, gerçek ve pahalı evler. Silersem modelin bütün metrikleri güzelleşir ama model sessizce 'sadece ucuz evlerde çalışırım' demiş olur. O yüzden veride bıraktım, bir sütunla işaretledim ve raporda bu evlerdeki hatayı ayrıca gösterdim: 1 milyon doların üstünde hata yüzde 17.
>
> **İkincisi, sızıntı.** Posta kodunu modele 'bu posta kodundaki ortalama fiyat' olarak veriyorum. Bunu yanlış yaparsan test verisinin fiyatı özelliğin içine sızar. Ben bu hesaplamayı scikit-learn pipeline'ının içine koydum, sadece eğitim verisinden öğreniyor. Bunu kanıtlayan bir test de var: test verisindeki bütün fiyatları 100'le çarpıyorum, tahminler bir kuruş değişmiyor.
>
> **Üçüncüsü, şampiyon modeli test verisine bakmadan seçtim.** Eğitim döneminin son yüzde 20'sini doğrulama için ayırdım. Orada en iyi XGBoost çıktı. Sonra test verisinde LightGBM bin dolar kadar daha iyi çıktı. Değiştirmedim, çünkü test sonucuna bakıp model seçersen test verisi artık test olmaz. Raporda bunu açıkça yazdım. Pratikte üç boosting kütüphanesi bu veride eşit.
>
> **Dördüncüsü, doğru boyutta araç.** 21 bin satır için Spark kurmak gereksiz. DuckDB dört tabloyu 0,1 saniye civarında üretiyor. Aynı posta kodu hesabını PySpark ile de yazdım ve çalıştırdım: sonuç birebir aynı, ama 15 ila 34 saniye sürdü, neredeyse hepsi Java'nın açılış süresi. Veri büyürse ne değişir, hangi bulut servisine karşılık gelir, onu da bir dokümanda eşleştirdim. Ama buluta hiçbir şey kurmadım, bunu da açıkça söylüyorum.
>
> **Beşincisi, tekrar üretilebilirlik.** Veri dosyası bir commit'e ve SHA-256 özetine sabitlenmiş. Bütün yollar ve eşikler tek bir YAML dosyasında. Aynı aşamayı iki kez çalıştırınca aynı dosya çıkıyor, bunun da testi var.
>
> Zayıf yanları: tek bölge, 13 aylık 2014-15 verisi, hiperparametre ayarı yapılmadı, Docker imajını yazdım ama derleyemedim çünkü çalıştığım ortamda Docker servisi yoktu."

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
| `features.py` | Modelin kullandığı 19 özellik, model tarifleri, posta kodu kodlaması | Fiyattan türetilen sütunlar (metrekare fiyatı gibi) özellik olamaz; bunu kod da test de engeller |
| `splits.py` | Zamana göre ve rastgele bölme | İkisini yan yana koyunca rastgele bölmenin ne kadar iyimser olduğu görünür |
| `evaluation.py` | MAE, MAPE, R², bootstrap güven aralığı, fiyat bandına göre hata | Tek bir rakam yerine "bu rakam ne kadar oynar" ve "nerede kötü" sorularını cevaplar |
| `modelling.py` | Bütün modelleri iki bölmede eğitir, MLflow'a yazar, şampiyonu seçer, raporları ve grafikleri üretir, modeli kaydeder | Deney takibi olmadan "hangi ayarla hangi sonucu almıştım" unutulur |
| `serving.py` + `app/main.py` | İsteği doğrular, modelin beklediği satıra çevirir, tahmin + aralık + sürüm döner | Model bir dosya olarak kalmasın, başka bir programın çağırabileceği bir servis olsun |
| `spark/` | Aynı posta kodu hesabının PySpark hali | Mantığın motora bağlı olmadığını gösterir; büyük veride yol haritası |
| `tests/` | 93 test, sahte (sentetik) veriyle, internet gerektirmez | Her dönüşümün, sözleşmenin, API'nin hem doğru hem hatalı durumları sınanır |

### Küçük örnek: sızıntı neden tehlikeli

Diyelim posta kodu 98039'da ortalama fiyat 1,9 milyon dolar. Bu ortalamayı bütün veriden hesaplarsan, test evinin kendi fiyatı da ortalamanın içindedir. Model test sırasında cevabın bir kısmını görmüş olur. Sonuç kâğıt üzerinde iyi, gerçekte kötü çıkar. Doğrusu: ortalamayı sadece eğitim satırlarından hesapla.

### Küçük örnek: zaman bölmesi neden farklı

Veri Mayıs 2014 ile Mayıs 2015 arası. Fiyatlar 2015 baharında yükseliyor. Rastgele bölmede model Nisan 2015 satışlarının bir kısmını eğitimde görüyor, yani yeni fiyat seviyesini biliyor. Zaman bölmesinde 10 Mart 2015 öncesiyle eğitiliyor, sonrasında test ediliyor; yükselişi bilmiyor ve ortalama yüzde 5,4 düşük tahmin ediyor. Gerçek kullanımda model her zaman bu ikinci durumdadır.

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
"Üç şey. Bir: veri tek bölge ve 13 ay; model bugünkü piyasayı bilmiyor. İki: zaman bölmesinde yüzde 5,4 düşük tahmin ediyor, çünkü trend özelliği yok; bunu gizlemek yerine ölçtüm. Üç: 1 milyon doların üstünde hata yüzde 17'ye çıkıyor. Ayrıca hiperparametre ayarı yapmadım ve Docker imajını derleyemedim."

**3. Gerçek ortamda neyi değiştirirdin?**
"Modeli kayan pencereyle düzenli yeniden eğitirdim ve yeni satışlardaki işaretli hatayı izlerdim. Tek bir zaman kesimi yerine kayan başlangıçlı geri test yapardım. Veriyi nesne depolamaya, SQL'i bir veri ambarına taşırdım; API anahtarını bir gizli anahtar yöneticisinden alırdım; imajı CI'da derleyip tarardım. Bunların eşlemesi `docs/scaling.md` içinde, ama hiçbirini kurmadım."

**4. Neden rastgele bölme yerine zaman bölmesi?**
"Çünkü model gerçek hayatta hep gelecekteki satışları tahmin eder. Rastgele bölmede model test döneminden örnekler görüyor ve fiyat seviyesini öğreniyor. Fark burada ölçülü: MAE 64.650'den 73.172 dolara, yanlılık artı 1,6'dan eksi 5,4'e."

**5. Aykırı değerleri neden silmedin?**
"Çünkü hata değiller, pahalı evler. Silmek metrikleri güzelleştirir ama modelin kapsamını sessizce daraltır. İşaretledim, veride bıraktım ve o evlerdeki hatayı ayrıca raporladım. Gerçekten hatalı olanları (0 oda, 33 oda) ise sildim ve saydım."

**6. Veri sızıntısını nasıl önledin, nasıl emin oldun?**
"Posta kodu kodlaması pipeline'ın içinde, sadece eğitim satırlarından öğreniyor ve eğitim içinde de çapraz hesaplanıyor. Fiyattan türeyen sütunlar özellik listesinde yok. Emin olmak için test yazdım: test fiyatlarını 100'le çarpınca tahminler değişmiyor. İki kez satılan evleri de teke indirdim ki aynı ev hem eğitimde hem testte olmasın."

**7. Neden DuckDB, neden Spark değil?**
"21 bin satır belleğe binlerce kez sığar. DuckDB dört tabloyu 0,1 saniye civarında üretiyor ve işletilecek bir sunucu yok. Aynı işi PySpark'ta da yazıp çalıştırdım: aynı sonuç, 15 ila 34 saniye. Veri tek makineye sığmadığında ya da çok kişi aynı anda sorguladığında tercih değişir."

**8. XGBoost şampiyon ama tabloda LightGBM daha iyi görünüyor. Neden?**
"Şampiyonu doğrulama verisinde seçtim; orada XGBoost en iyiydi. Testte LightGBM yaklaşık bin dolar daha iyi çıktı. Testten sonra değiştirseydim test verisini ayar için kullanmış olurdum. Fark küçük; pratikte üçü eşdeğer."

**9. Bu rakama ne kadar güveniyorsun?**
"MAE için yüzde 95 bootstrap aralığı 70.184 ile 76.354 dolar. Ama bu tek bir test penceresi: Mart-Mayıs 2015. Başka bir dönemde farklı çıkabilir. O yüzden bir sonraki adım olarak kayan geri test yazdım."

**10. Hat yarıda kalırsa ya da iki kez çalışırsa ne olur?**
"Her aşama çıktısını geçici dosyaya yazıp sonra adını değiştiriyor, yani yarım dosya kalmıyor. İki kez çalışınca aynı dosya çıkıyor; bunun testi var. Hata olursa manifest yine yazılıyor, son tamamlanan adım görülüyor."

**11. API'yi nasıl güvenli hale getirdin?**
"Anahtar ortam değişkeninden geliyor, repoda yok. Karşılaştırma sabit zamanlı. Anahtar kontrolü gövde doğrulamasından önce yapılıyor, yani yetkisiz biri şema hakkında bilgi alamıyor. Sunucuda anahtar tanımlı değilse servis tahmin vermiyor, 503 dönüyor. Girdiler pydantic ile aralık kontrolünden geçiyor. Eksikler: hız sınırı yok, HTTPS'i önüne konacak bir katman sağlamalı, anahtar tek ve paylaşımlı."

**12. Veri kalitesini nasıl ölçtün?**
"Altı veri kümesinde toplam 132 kontrol çalışıyor: tipler, aralıklar, tekillik, alan tutarlılığı. Rapor `reports/data_quality.md` içinde; hangi adımda kaç satır neden gitti, tablo halinde."

**13. Model en çok neye bakıyor?**
"Permütasyon önemine göre posta kodu, yaşam alanı ve enlem ilk üçte. Konum özelliklerini tamamen çıkarınca hata yaklaşık 47 bin dolar artıyor. Yani fiyatın büyük kısmı 'nerede' sorusunda."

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
| 1 | `make pipeline` | Akan log satırları; sonunda "24 steps" | "Tek komut: indir, doğrula, üç katman, dört SQL tablosu, yedi model." (1-2 dakika sürer; beklerken mimariyi anlat. Zamanın darsa önceden çalıştır.) |
| 2 | `cat reports/data_quality.md` | Adım tablosu: 21.613 → 21.419 | "Atılan her satırın nedeni burada. 422 pahalı ev silinmedi, işaretlendi." |
| 3 | `cat src/housing_pipeline/sql/03_bargain_listings.sql` | Pencere fonksiyonu ve JOIN | "SQL ayrı dosyalarda. Her evi kendi posta kodunun medyanıyla kıyaslıyorum." |
| 4 | `reports/figures/model_split_comparison.png` dosyasını aç | İki çubuk grafiği | "Aynı model, iki test şekli. Rastgele bölme piyasanın hareket ettiğini gizliyor." |
| 5 | `export HOUSING_API_KEY=demo-anahtar` sonra `make api` | Sunucu açılıyor | "Anahtar ortam değişkeninden geliyor." |
| 6 | Tarayıcıda `http://127.0.0.1:8000` | Formu doldur, anahtarı gir, "Estimate price" | "Tahmin, aralık ve model sürümü dönüyor." |
| 7 | Formda yatak odası sayısını 33 yap | Kırmızı hata mesajı | "Geçersiz girdi 422 dönüyor, hangi alan olduğunu söylüyor." |
| 8 | Anahtarı yanlış gir | "API key was rejected" | "Yanlış anahtar 401." |
| 9 | `make test` | "93 passed" | "Testler internet istemiyor, sahte veriyle çalışıyor." |

Terminalden göstermek istersen README'deki `curl` komutunu kullan. `make smoke` hepsini tek seferde çağırıp sonuçları yazdırır.

Bir şey ters giderse: "Canlı demoda bu olur" de ve `reports/` altındaki hazır rapor ve grafikleri göster. Hepsi repoda.

## 6. Dürüstlük notu

**Gerçek çalıştırmadan gelen rakamlar** (21 Aralık 2026, Linux, Python 3.13, 4 çekirdek):

- 21.613 → 21.419 satır; 177 + 13 + 1 + 3 = 194 atılan satır; 422 işaretli pahalı ev.
- 70 posta kodu; en pahalı 98039 (6.081 $/m²), en ucuz 98023 (1.566 $/m²).
- Zaman bölmesi: XGBoost MAE 73.172 $, MAPE %12,7, R² 0,884, yanlılık -%5,4. Rastgele bölme: 64.650 $, %11,8, 0,888, +%1,6.
- 93 test geçti; ruff temiz.
- API gerçekten başlatıldı ve çağrıldı; README'deki örnek cevap o çalıştırmadan.
- PySpark işi yerel modda çalıştırıldı ve DuckDB ile aynı sonucu verdi.

**Doğrulanmayanlar:**

- Docker imajı derlenmedi ve çalıştırılmadı (ortamda Docker servisi yoktu). `docker compose config` dosyayı kabul ediyor, o kadar. Evde `docker compose up --build` ile dene; çalışmazsa mülakatta "yazdım ama doğrulayamadım" de.
- GitHub Actions iş akışı henüz GitHub'da çalışmadı.
- Buluta hiçbir şey kurulmadı. Bulut eşlemesi bir tasarımdır.
- Veri dosyası Kaggle'daki asıl dosyayla bayt bayt karşılaştırılamadı (Kaggle'a erişim yoktu). Satır sayısı, sütunlar ve format tutuyor.
- Python 3.13 dışındaki sürümler ve Linux dışındaki sistemler denenmedi.

**Söylememen gerekenler:** "Üretimde çalışıyor", "kullanıcıları var", "buluta deploy ettim", "modeli optimize ettim". Bunların hiçbiri doğru değil. Doğru olan zaten yeterince iyi: çalışan, test edilmiş, dürüstçe ölçülmüş bir hat.
