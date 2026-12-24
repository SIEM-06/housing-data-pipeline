# housing-data-pipeline: Anlatım Rehberi

Bu dosya senin için, Arda. Projeyi mülakatta kendi cümlelerinle anlatabilmen için yazıldı. Rakamların hepsi `reports/` klasöründeki dosyalardan geliyor; ezberlemeden önce bir kez `make pipeline` çalıştır ve aynı rakamları kendi ekranında gör.

## 1. Üç uzunlukta anlatım

### 30 saniye

> "İstanbul'da Mart 2026'da satılık 24 bin daire ilanı var. Ben bundan bir ürün yaptım: haritada bir mahalleye tıklıyorsun, daireyi tarif ediyorsun; kaça ilana çıkacağını, fiyat aralığını ve karşılaştırdığı beş benzer daireyi görüyorsun. Arkasında tek komutla çalışan bir veri hattı var. Tipik hata yüzde 13. Mahallenin ortalama metrekare fiyatıyla hesap yapsan yüzde 24 şaşıyorsun. En önem verdiğim şey dürüst ölçüm: modeli hep hiç görmediği emlak ofislerinin ilanlarında test ettim."

### 2 dakika

> "Veri katman katman ilerliyor. Raw'da kaynak olduğu gibi duruyor. Clean'de temizlik var: 24.767 ilandan 23.698 kalıyor ve çıkan 1.069 ilanın her birinin nedeni yazılı. En çok çıkan, aynı dairenin ikinci kez ilana konması: 981 tane. Marts'ta DuckDB ile beş SQL tablosu üretiliyor. Her sınırda pandera ile şema kontrolü var; geçmezse hat duruyor.
>
> Veri kendi başına da ilginç. Kadıköy'de metrekare 211 bin lira, Esenyurt'ta 32 bin 500. Aynı mahallede sıfır bina yüzde 13 pahalı, 21-30 yaşındaki bina yüzde 28 ucuz.
>
> Model toplam fiyatı değil metrekare fiyatını tahmin ediyor, sonra alanla çarpıyor. Bir de emlakçı gibi yakındaki en benzer on daireye bakıyor.
>
> Kritik nokta testti. Bir emlak ofisi aynı binadan üç beş daireyi neredeyse aynı fiyata koyuyor. Rastgele bölersen model testteki dairenin kopyasını eğitimde görmüş oluyor. Ben ofisleri komple ayırdım: test edilen ofisin hiçbir ilanı eğitimde yok.
>
> Son olarak FastAPI ile servis ediliyor: anahtar ortam değişkeninden, hatalı girdi 422, yanlış anahtar 401. Docker ile tek komutta kalkıyor ve GitHub Actions her push'ta bütün hattı baştan çalıştırıyor."

### 5 dakika

2 dakikalık anlatımın üzerine şunları ekle:

> "**Birincisi, pahalı daireyi hata saymadım.** Şehir geneli bir kural Bebek'i siler, Esenyurt'ta bir sıfırı fazla yazılmış ilanı bırakırdı. Ben her ilanı kendi mahallesiyle kıyasladım: metrekare fiyatı mahalle medyanının beş katından fazla ya da beşte birinden azsa bu bir yazım hatası. 39 ilan böyle çıktı.
>
> **İkincisi, modeli test verisine bakmadan seçtim.** Eğitim ofislerinin beşte birini doğrulama için ayırdım; şampiyon orada seçildi. Testte XGBoost ile LightGBM berabere. İkisinin ortalamasını da denedim, kazandırmadı, bıraktım.
>
> **Üçüncüsü, tek test setine güvenmedim.** Ayırdığım 479 ofis kolay denk gelmiş: testte ortalama hata 2,02 milyon, doğrulamada 2,39 milyon lira. O yüzden manşet rakamı beş parçalı çapraz doğrulamadan veriyorum: her ilan, ofisini hiç görmemiş bir modelle fiyatlanıyor. Tipik hata yüzde 13,2.
>
> **Dördüncüsü, fiyat aralığı ölçülü.** Yüzde 80 tutacak şekilde kuruldu, görülmemiş ofislerde yüzde 80,4 tuttu. Ama geniş: tahminin yüzde 54'ü kadar. Çünkü ilanda yazmayan çok şey var.
>
> **Beşincisi, doğru boyutta araç.** 24 bin satır için Spark gereksiz. DuckDB beş tabloyu saniyenin onda birinde üretiyor. Aynı hesabı PySpark ile de yazdım: sonuç aynı, 15 saniye.
>
> Zayıf yanları: bunlar istenen fiyat, satış fiyatı değil. Tek haftalık veri, fiyatların nasıl değiştiğini söyleyemez. 4 milyonun altındaki daireleri ortalama yüzde 19 yüksek tahmin ediyor. Beşiktaş ve Sarıyer'de hata yüzde 21-23."

## 2. Parçalar: ne yapıyor, neden öyle

| Parça | Ne yapıyor | Neden böyle |
|---|---|---|
| `scripts/download_data.py` | CSV'yi GitHub'daki sabit bir commit'ten indirir; SHA-256, sütun adları ve satır sayısını kontrol eder | Veri değişirse ya da yarım inerse hat en başta dursun. Veri dosyasını repoya koymuyoruz |
| `config/pipeline.yaml` | Bütün dosya yolları, temizlik eşikleri, model ayarları | Kodun içinde sabit sayı olmasın. Yanlış yazılmış bir ayar adı program açılırken hata verir |
| `ingest` aşaması | CSV'yi tipleri belli bir Parquet dosyasına çevirir (`lake/raw`) | Ham veriyi değiştirmeden saklarız; kural değişirse yeniden indirmeden baştan oynatırız |
| `clean` aşaması + `transforms.py` | İmkânsız alanları, yanlış haneli fiyatları, tekrar ilanları atar; konum ekler | Her adım ayrı bir fonksiyon, tek tek test edilir ve kaç satırı neden attığını döndürür |
| `geo.py` + `data/neighbourhoods.geojson` | 730 mahalle sınırı; daireyi mahallesinin ortasına koyar | İlanda adres yok. Sınırlar OpenStreetMap'ten, haritayı da bunlarla çiziyoruz |
| `schemas.py` | pandera şemaları: raw, clean ve her mart için | Katmanlar arası sözleşme |
| `manifest.py` | Her adım için giren satır, çıkan satır, atılma nedeni, süre | "Bu 1.069 ilan nereye gitti?" sorusunun cevabı dosyada yazılı |
| `sql/*.sql` + `analytics.py` | Beş SQL dosyası: ilçeler, mahalleler, bina yaşı, oda düzeni, ucuz ilanlar | SQL ayrı dosyada durur, gözden geçirilebilir. DuckDB sunucu istemez |
| `comps.py` | En benzer on ilanı bulur: uzaklık, alan, oda, yaş, kat sayısı, site | Emlakçı yöntemi. Eğitimde kendi ofisinin ilanlarına bakması yasak |
| `splits.py` | Üç test: rastgele, yeni ofisler, yeni mahalleler | Yan yana koyunca kolay testin ne kadar iyimser olduğu görünür |
| `features.py` | Özellikler, model tarifleri, mahalle kodlaması | Fiyattan türetilen sütunlar özellik olamaz; bunu kod da test de engeller |
| `evaluation.py` | Hata ölçüleri, ofis bazlı bootstrap aralığı, dilimlere göre hata | "Bu rakam ne kadar oynar" ve "nerede kötü" sorularını cevaplar |
| `intervals.py` | Fiyat aralığını öğrenir, görülmemiş ofislerle düzeltir | Aralığın gerçekten kaç kez tuttuğu ölçülmeli |
| `modelling.py` | Modelleri eğitir, MLflow'a yazar, şampiyonu seçer, rapor ve grafikleri üretir | Deney takibi olmadan "hangi ayarla hangi sonucu almıştım" unutulur |
| `serving.py` + `app/main.py` | İsteği doğrular; tahmin, aralık, emsaller, sürüm döner; harita sayfasını sunar | Başka bir programın çağırabileceği bir servis olsun |
| `spark/` | Aynı ilçe hesabının PySpark hali | Mantığın motora bağlı olmadığını gösterir |
| `tests/` | 110 test, sahte (sentetik) veriyle, internet gerektirmez | Her dönüşümün, sözleşmenin, API'nin hem doğru hem hatalı durumları sınanır |

### Küçük örnek: ofisler neden ayrılıyor

Bir ofis Esenler'de yeni bir binadan 4 daire koymuş: hepsi 90 m², hepsi 3,7 milyon civarı. Rastgele bölmede üçü eğitime, biri teste düşer. Model testteki daireyi "bilir", çünkü kardeşlerini görmüştür. Gerçekte ise ona ilk kez göreceği bir ofisin dairesi sorulur. Ofisin dördünü birden teste koyunca bu kopya kapanır. Fark burada ölçülü: yüzde 12,2 yerine 13,0.

### Küçük örnek: neden metrekare fiyatı

Göztepe'de 95 m² ile 190 m² iki daire olsun. Toplam fiyatı tahmin eden model "iki kat büyük, iki kat pahalı" kuralını veriden öğrenmek zorunda. Metrekare fiyatını tahmin eden model bunu bedava alır ve öğrenme gücünü asıl farka (mahalle, yaş, kat) harcar.

## 3. Kavramlar sözlüğü

- **Veri hattı (pipeline):** Verinin kaynaktan sonuca kadar geçtiği, sırayla ve otomatik çalışan adımlar.
- **Katmanlı veri gölü (raw / clean / marts):** Veriyi olgunluk seviyesine göre ayrı klasörlerde tutma düzeni. Ham, temiz ve özet tablolar.
- **Parquet:** Sütun bazlı, sıkıştırılmış, tipleri içinde saklayan dosya formatı. CSV'den küçük ve analizde çok daha hızlı.
- **DuckDB:** Sunucu gerektirmeyen, programın içinde çalışan analitik SQL veritabanı. "Analitiğin SQLite'ı" diye düşünebilirsin.
- **Mart:** Belli bir soruya cevap veren küçük özet tablo. Örnek: ilçeye göre metrekare fiyatı.
- **Pencere fonksiyonu (window function):** Satırları gruplamadan, her satırın yanına grubuna ait bir hesap koyan SQL özelliği. Örnek: her ilanın yanına kendi mahallesinin medyan fiyatı.
- **Şema doğrulama / veri sözleşmesi:** Bir tablonun hangi sütunları, tipleri ve değer aralıklarını taşıması gerektiğini kodla tanımlamak ve her çalıştırmada kontrol etmek.
- **pandera:** pandas tabloları için şema doğrulama kütüphanesi.
- **Manifest:** Bir çalıştırmanın kaydı: hangi adım kaç satır okudu, kaç satır yazdı, neden attı, kaç saniye sürdü.
- **Idempotent:** Aynı işlemi iki kez çalıştırınca sonucun değişmemesi. Burada her aşama çıktısının üzerine yazar, eklemez.
- **Atomik yazma:** Önce geçici dosyaya yaz, sonra adını değiştir. Yarım kalmış dosya asla görünmez.
- **Hedef sızıntısı (data leakage):** Modelin, tahmin anında bilemeyeceği bir bilgiyi eğitimde görmesi. Sonuçları sahte biçimde iyi gösterir.
- **Hedef kodlama (target encoding):** Bir kategoriyi (mahalle) o kategorideki ortalama hedef değerle (fiyat) sayıya çevirmek.
- **Doğrulama kümesi (validation):** Model seçmek için kullanılan, test verisinden ayrı parça.
- **Baseline:** Karşılaştırma için en basit yöntem (mahallenin medyan metrekare fiyatını alanla çarpmak gibi). Model bunu açık farkla geçemiyorsa model yoktur.
- **Ridge regresyon:** Katsayıları küçük tutmaya zorlayan doğrusal regresyon.
- **Gradient boosting:** Her biri öncekinin hatasını düzelten çok sayıda küçük karar ağacı. XGBoost ve LightGBM bunun iki ayrı uygulaması.
- **Log hedef:** Fiyatın kendisi yerine logaritmasını tahmin etmek. Çok pahalı evlerin modeli tek başına sürüklemesini engeller.
- **MAE:** Ortalama mutlak hata. "Tahminim ortalama kaç lira şaşıyor."
- **MAPE:** Ortalama mutlak yüzde hata. "Ortalama yüzde kaç şaşıyor."
- **R²:** Modelin fiyat farklılıklarının ne kadarını açıkladığı. 1 mükemmel, 0 ortalamayı söylemekle aynı.
- **Bias (yanlılık):** Hatanın işaretli ortalaması. Eksi ise model genelde düşük tahmin ediyor.
- **Bootstrap güven aralığı:** Test satırlarını tekrar tekrar rastgele seçip metriği yeniden hesaplayarak "bu rakam ne kadar oynar" sorusuna cevap bulmak.
- **Eşli karşılaştırma (paired bootstrap):** İki modeli aynı ilanlar üzerinde kıyaslamak; fark sıfırı içeriyorsa "berabere".
- **Permütasyon önemi:** Bir sütunu karıştırınca hatanın ne kadar arttığı. Modelin neye yaslandığını gösterir.
- **Kantil regresyon:** Ortalama yerine "yüzde 10'luk alt sınır" gibi bir sınırı tahmin eden model.
- **Konformal düzeltme:** Aralığı, görülmemiş ilanlarda hedef oranı tutacak kadar genişletip daraltmak.
- **MLflow:** Deney takip aracı. Her eğitimin ayarlarını ve sonuçlarını kaydeder.
- **FastAPI:** Python ile web API yazma çatısı. **pydantic** gelen veriyi doğrular.
- **API anahtarı / X-API-Key:** İstekle birlikte gönderilen gizli değer. Burada ortam değişkeninden okunur, koda yazılmaz.
- **HTTP 401 / 422 / 503:** Yetkisiz / geçersiz girdi / servis hazır değil.
- **Docker / docker-compose:** Uygulamayı bağımlılıklarıyla paketleyen kap; compose birden fazla kabı birlikte tanımlar (burada: hat işi + API).
- **CI (sürekli entegrasyon):** Her push'ta lint ve testleri otomatik çalıştıran iş akışı.
- **PySpark:** Apache Spark'ın Python arayüzü; birçok makineye dağıtık veri işleme.
- **Doğru boyutlandırma (right-sizing):** Problemin büyüklüğüne uygun araç seçmek.
- **Medyan hata:** Hataların ortasındaki değer. İlanların yarısında hata bundan az. Birkaç yalı ortalamayı bozar, medyanı bozmaz.
- **Emsal ilan (comparable):** Fiyatı belirlemek için bakılan, yakındaki benzer daire.
- **Gruplu bölme:** Aynı gruba (burada emlak ofisine) ait satırların hepsini ya eğitime ya teste koymak.
- **Çapraz doğrulama (cross-validation):** Veriyi 5 parçaya bölüp her parçayı sırayla test etmek. Böylece her ilan, onu hiç görmemiş bir modelle bir kez fiyatlanır.
- **k-d ağacı:** "Bana en yakın 10 noktayı bul" sorusunu hepsine tek tek bakmadan cevaplayan veri yapısı.
- **GeoJSON:** Harita sınırlarını tutan metin dosyası.

## 4. Olası mülakat soruları ve iyi cevaplar

**1. Bu projeyi yapay zekâya mı yaptırdın?**
"Tasarımı ve yönlendirmeyi ben yaptım, kodu yapay zekâ kodlama ajanlarıyla (Claude Code) yazdım; bunu README'de de açıkça yazıyorum. Ajanları kendi yazdığım beceri kütüphanesiyle yönettim. Benim işim neyin yapılacağına karar vermek, sonucu sorgulamak ve doğrulamaktı. Her rakamı kendi makinemde yeniden üretebilirim. İsterseniz herhangi bir dosyayı açıp üzerinden geçelim." (Bu cevabı verebilmek için kodu gerçekten oku: özellikle `transforms.py`, `comps.py`, `splits.py`, `app/main.py`.)

**2. Projenin en zayıf yanı ne?**
"Üç şey. Bir: bunlar istenen fiyat, satış fiyatı değil. İki: tek haftalık fotoğraf; fiyatların hızını bilmiyor, eskidiğinde de haber vermiyor. Üç: ucuz daireleri yüksek tahmin ediyor. Ucuzluğun nedeni, mesela hisseli tapu ya da hasar, çoğu zaman ilan metninde yazıyor ve o metin bende yok."

**3. Gerçek ortamda neyi değiştirirdin?**
"Önce veriyi: izinli bir kaynaktan her ay yeni bir kopya. Sonra modeli yeni ilanlardaki hatayla izler, hata büyüyünce alarm verirdim. Veriyi nesne depolamaya, SQL'i bir veri ambarına taşırdım; API anahtarını bir gizli anahtar yöneticisinden alırdım. Bunların eşlemesi `docs/scaling.md` içinde, ama hiçbirini kurmadım."

**4. Neden rastgele bölmedin?**
"Çünkü ofisler aynı binadan birbirinin kopyası daireler koyuyor. Rastgele bölmede bu kopyalar iki tarafa dağılıyor ve sonuç olduğundan iyi görünüyor: yüzde 12,2. Ofisleri ayırınca 13,0. Modelin hiç görmediği mahallelerde ise 17,0. Üçünü de raporda veriyorum."

**5. Pahalı daireleri neden silmedin?**
"Çünkü hata değiller. Her ilanı kendi mahallesiyle kıyasladım. Mahalle medyanının beş katından pahalı ya da beşte birinden ucuzsa bir hane yanlış yazılmıştır; onu sildim. Bebek'teki 100 milyonluk daire yerinde duruyor."

**6. Veri sızıntısını nasıl önledin, nasıl emin oldun?**
"Mahalle kodlaması ve emsal araması modelin içinde, sadece eğitim satırlarından öğreniyor. Emsal ararken daire kendi ofisinin ilanlarını göremiyor. Fiyattan türeyen sütunlar özellik listesinde yok. Emin olmak için test yazdım: test fiyatlarını değiştirince tahminler değişmiyor."

**7. Neden DuckDB, neden Spark değil?**
"24 bin satır belleğe binlerce kez sığar. DuckDB beş tabloyu saniyenin onda birinde üretiyor ve işletilecek bir sunucu yok. Aynı işi PySpark'ta da yazıp çalıştırdım: aynı sonuç, 15 saniye. Veri tek makineye sığmadığında ya da çok kişi aynı anda sorguladığında tercih değişir."

**8. Emsaller ne kazandırdı?**
"Yeni ofislerde ortalama 80 bin lira, yeni mahallelerde yaklaşık 390 bin lira. Yani mahalleyi tanıdığında az, tanımadığında çok. Bir de kullanıcıya gösterecek bir şey veriyor: 'şu beş daireye baktım' demek, tek bir sayı söylemekten daha ikna edici."

**9. Bu rakama ne kadar güveniyorsun?**
"Ortalama hata için yüzde 95 aralık 2,04 ile 2,49 milyon lira. Aralığı hesaplarken ilanları değil ofisleri yeniden örnekledim, çünkü aynı ofisin ilanları birbirinden bağımsız değil. Bu yüzden aralık geniş ama dürüst."

**10. Hat yarıda kalırsa ya da iki kez çalışırsa ne olur?**
"Her aşama çıktısını geçici dosyaya yazıp sonra adını değiştiriyor, yani yarım dosya kalmıyor. İki kez çalışınca aynı dosya çıkıyor; bunun testi var. Hata olursa manifest yine yazılıyor, son tamamlanan adım görülüyor."

**11. API'yi nasıl güvenli hale getirdin?**
"Anahtar ortam değişkeninden geliyor, repoda yok. Karşılaştırma sabit zamanlı. Anahtar kontrolü gövde doğrulamasından önce yapılıyor. Sunucuda anahtar tanımlı değilse servis tahmin vermiyor, 503 dönüyor. Eksikler: hız sınırı yok, HTTPS'i önüne konacak bir katman sağlamalı, anahtar tek ve paylaşımlı."

**12. Veri kalitesini nasıl ölçtün?**
"Yedi veri kümesinde toplam 129 kontrol çalışıyor: tipler, aralıklar, tekillik. Rapor `reports/data_quality.md` içinde; hangi adımda kaç satır neden gitti, hangi sütunun yüzde kaçı boş, tablo halinde."

**13. Model en çok neye bakıyor?**
"Konuma. Boylam ve enlem karıştırılınca hata en çok artıyor, sonra net alan, sonra bina yaşı. Konumu tamamen çıkarınca tipik hata yüzde 13'ten 27'ye çıkıyor."

**14. Bu model birine zarar verebilir mi, veriyi kullanma hakkın var mı?**
"Konum gelirle ilişkili; kredi, sigorta ya da kişi hakkında bir kararda kullanılmamalı, model kartında yazdım. Veri setini Kaggle'da Enes Ulusoy yayımlamış, lisansı CC BY-SA 4.0 olarak belirtilmiş. Bir ilan sitesinden toplanmış, o yüzden ticari kullanımdan önce sitenin şartlarına da bakmak gerekir. Dosyayı repoya koymadım, kaynağı ve sahibini yazdım. İçinde isim ya da telefon yok."

**15. Proje sırasında çıkan bir sorunu ve nasıl çözüldüğünü anlat.** (davranışsal soru)
"Tek test setinde hata 2,02 milyon liraydı, doğrulamada 2,39. Aradaki fark modelden değil, hangi ofislerin nereye düştüğünden geliyordu. İyi olanı yazıp geçmek kolaydı. Bunun yerine çapraz doğrulama eklendi ve manşete biraz daha kötü ama daha sağlam olan rakam kondu." (Dürüst ol: kodu yazan ajan buldu ve çözdü, kararı ve yönü sen verdin. Kendi yaşadığın bir hata ayıklama anın varsa onu anlat.)

**16. Neden İstanbul?**
"İlk sürüm herkesin kullandığı Seattle verisiyleydi; 2014'ten kalma ve bana bir şey ifade etmiyordu. İstanbul'da sonuca bakınca doğru mu yanlış mı görebiliyorum. Kadıköy'ün en pahalı, Esenyurt'un en ucuz çıkması beklediğim şeydi; aynı mahallede 21-30 yaşındaki binanın 30 üstünden de ucuz olması beklemediğim şeydi."

## 5. Canlı demo adımları

Önce evde bir kez prova et. Toplam 4-5 dakika.

| # | Komut | Ne göster | Ne söyle |
|---|---|---|---|
| 1 | `make pipeline` | Akan log satırları; sonunda "25 steps" | "Tek komut: indir, doğrula, temizle, SQL tabloları, sekiz tarif, üç test." (2-4 dakika sürer; demodan önce çalıştır, burada sadece sonucu göster.) |
| 2 | `cat reports/data_quality.md` | Adım tablosu: 24.767 → 23.698 | "Atılan her ilanın nedeni burada." |
| 3 | `cat src/housing_pipeline/sql/05_bargain_listings.sql` | SQL dosyası | "Her ilanı kendi mahallesinin medyanıyla kıyaslıyorum. Yüzde 30'dan fazla ucuzsa bakmaya değer; önce tapuya bak." |
| 4 | `reports/figures/model_split_comparison.png` dosyasını aç | Üç çift çubuk | "Aynı model, üç test. Kolay test modeli olduğundan iyi gösteriyor." |
| 5 | `export HOUSING_API_KEY=demo-anahtar` sonra `make api` | Sunucu açılıyor | "Anahtar ortam değişkeninden geliyor." |
| 6 | Tarayıcıda `http://127.0.0.1:8000` | Haritada kendi mahalleni seç, anahtarı gir, "Estimate price"; sonra başka bir mahalleye tıkla ve tekrar iste | "Fiyat, aralık ve karşılaştırdığı beş daire. Aynı daire Esenyurt'ta çok daha ucuz." |
| 7 | Net alanı brütten büyük yap | Hata mesajı | "Geçersiz girdi 422 dönüyor." |
| 8 | Anahtarı yanlış gir | "Missing or invalid API key" | "Yanlış anahtar 401." |
| 9 | `make test` | "110 passed" | "Testler internet istemiyor, sahte veriyle çalışıyor." |

Terminalden göstermek istersen README'deki `curl` komutunu kullan. `make smoke` hepsini tek seferde çağırıp sonuçları yazdırır.

Bir şey ters giderse: "Canlı demoda bu olur" de ve `reports/` altındaki hazır rapor ve grafikleri göster. Hepsi repoda.

## 6. Dürüstlük notu

**Gerçek çalıştırmadan gelen rakamlar** (24 Aralık 2026, Linux, Python 3.13, 4 çekirdek):

- 24.767 → 23.698 ilan; 49 + 39 + 981 = 1.069 atılan ilan.
- Çapraz doğrulama (ofisler ayrı): medyan hata %13,2, yüzde 20 içinde %67, ortalama hata 2,26 milyon TL, R² 0,797.
- Ayrılmış ofisler: %13,0 ve 2,02 milyon TL. Mahalle medyanı: %23,6 ve 3,19 milyon TL.
- Fiyat aralığı: hedef %80, ölçülen %80,4.
- 110 test geçti; ruff temiz. API gerçekten çağrıldı; README'deki cevap o çalıştırmadan.

**Doğrulanmayanlar:**

- Buluta hiçbir şey kurulmadı. Bulut eşlemesi bir tasarımdır.
- Veri, Kaggle'daki asıl dosyayla bayt bayt karşılaştırılamadı; lisans da Kaggle sayfasından değil, kopyanın notundan okundu.
- "Emlak ofisi" ilan numarasının ilk parçasından çıkarıldı. Mantıklı ama kaynak bunu yazmıyor.

**Söylememen gerekenler:** "Üretimde çalışıyor", "kullanıcıları var", "buluta deploy ettim", "evin gerçek değerini söylüyor". Bunların hiçbiri doğru değil. Doğru olan zaten yeterince iyi: çalışan, test edilmiş, dürüstçe ölçülmüş bir hat.
