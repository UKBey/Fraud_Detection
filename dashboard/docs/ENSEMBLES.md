# Hard voting, soft voting ve stacking

Dashboard’daki **Model birleşimleri** ekranı, seçilen her veri ayarı için
iki temel modelden 13 temel modele kadar bütün grupları tarar. 13 modelde
8.178 grup, üç yöntemde 24.534 aday vardır. Beş veri ayarı toplam 122.670 adaydır.
Tekli gruplar taranmaz. Bir aday, yöntem ve model grubunun birleşimidir;
aynı grup farklı yöntemlerle ayrı adaylar oluşturur.
Minimum ve maksimum grup boyutu 2–13 aralığında seçilebilir; örneğin 4–6 seçimi
yalnızca dörtlü, beşli ve altılı grupları tarar.

Sıralama tablosundaki renkli **Referans** satırı, taramaya katılan temel modeller
arasından aynı doğrulama sıralama bölümünde ham skor PR-AUC, eşitlikte F1 ile
seçilen en iyi tek modeldir. Kayıtlı karar eşiği korunur; kalibrasyon uygulanmaz.
Referans seçili metriğe göre birleşimlerle birlikte sıralanır ve yalnızca kendi
konumunun bulunduğu sayfada görünür. Görünen sıra numaraları referansı içerir;
birleşim aday sayısı ve ilk 10 finalist listesi değişmez. Referansın test
skorları da seçim tamamlandıktan sonra hesaplanır.

## Tahminler ve çalışma seçimi

Her model için son oluşturulmuş tamamlanan/çalışan/bekleyen katalog çalışması
seçilir. Çalışma kimlikleri tarama oluşturulurken dondurulur; daha sonra
başlatılan bir eğitim bu seçimi değiştirmez. Eksik model çalışması varsa ilgili
veri ayarı gerekçesiyle eklenmez. Bekleyen bağımlılıklar tamamlanana kadar tarama
kuyrukta kalır. Bağımlılık iptal olur veya başarısız biterse tarama da hata verir.

Yeni eğitimler işlem bazında doğrulama ve test tahminlerini kaydeder.
Eski bir kayıtta doğrulama tahminleri yoksa kayıtlı model, eğitimdeki kategori
sözlükleri ve ön işleme parametreleri kullanılarak yeniden tahmin üretilir.
Temel model yeniden eğitilmez; test tahminleri ve özgün metrikler değiştirilmez.

Dataset dosyalarının boyutu/zaman damgasından üretilen sürüm bilgisi, örnek
kimlikleri, zamanlar ve etiketler kontrol edilir. Eski kayıtlarda özgün veri
sürümü kaydedilmemiş olabilir; bu durum protokolde açıkça belirtilir.
Zamansal GNN örnekleyicisi yeniden komşu seçebilir, bu yüzden tekrar tahminler
bit düzeyinde aynı olmak zorunda değildir. Bu da protokole kaydedilir.

## Zaman sırasını koruyan protokol

Doğrulamanın farklı zaman grupları üç ardışık parçaya ayrılır:

1. İlk yaklaşık %50: soft voting kalibrasyonu ve stacking üst modeli öğrenilir.
2. Sonraki yaklaşık %25: soft/stacking için F1 karar eşiği seçilir.
3. Son yaklaşık %25: adaylar PR-AUC (Average Precision), eşitlikte F1 ile sıralanır.

Aynı zaman damgasındaki örnekler bölünmez. Her parçada iki sınıf bulunmalıdır;
yetersiz veride başarı sonucu uydurmak yerine açıklayıcı hata üretilir.
Temel modellerin erken durdurması veya eşik seçimi bütün doğrulamayı kullanmış
olabilir. Bu nedenle sıralama skorları bağımsız bir başarı tahmini değildir.

Seçilen ilk 10 adayın listesi **test tahminleri okunmadan önce** yazılır.
Yalnızca bu 10 aday testte değerlendirilir; test sonuçları tekrar sıralama veya
eşik seçimi için kullanılmaz. Arayüzde doğrulama sıralamasını değiştirmek bu
dondurulmuş finalist listesini değiştirmez. Daha önce incelenmiş bir benchmark
üzerinde bu işlem, tamamen yeni ve hiç görülmemiş veriyle testin yerini tutmaz.

## Yöntemler

- **Hard voting:** Her temel modelin kayıtlı karar eşiği korunur. Fraud oylarının
  oranı skor olur; yalnızca yarıdan fazlası fraud derse alarm üretilir. Beraberlik
  alarm değildir. Sabit kuralların %60 eşiği değiştirilmez. AP oy oranından
  hesaplanır; bu değer temel modellerin sürekli skor AP’sinden farklı olabilir.
- **Soft voting:** Her temel skor, ilk parçada öğrenilen tek değişkenli sigmoid
  kalibrasyonundan geçirilir. Kalibre edilmiş skorların eşit ağırlıklı ortalaması
  alınır. İkinci parçada F1 eşiği seçilir. Kalibrasyon, iyi kalibrasyon garantisi
  vermez; ilk parçada sınıf ağırlığı uygulanmaz.
- **Stacking:** Ham temel skorlar, ilk parçanın ortalama ve standart sapmalarıyla
  ölçeklenir. L2 düzenlemeli lojistik regresyon (`C=1`, `max_iter=200`) üst model
  olarak eğitilir. Bu, zaman sıralı ayrılmış veriyle **blending** uygulamasıdır;
  temel modelleri yeniden eğiten out-of-fold stacking değildir. Eşik ikinci
  parçada seçilir. Bütün seçili gruplar için ayrı üst model denenir.

Sabit kurallı algoritmanın kendisi etiket öğrenmez. Onun skorunu kullanan
kalibrasyon veya stacking katmanı, etiket kullanan ayrı bir birleşim yöntemidir.

## Çıktılar ve kontrol

`output/runs/<id>/artifacts/` altında protokol, kalibrasyon parametreleri,
ilerleme, dondurulmuş finalistler, bütün adayların `results.csv` dosyası ve
doğrulamada birinci seçilen adayın test özeti saklanır. Bütün kombinasyonlar için
ayrı işlem tahmini CSV’leri oluşturulmaz. Tarama ortak çalışma kuyruğunu kullanır;
sunucu yeniden açıldığında çalışan süreçler korunur. İptal, tahmin kurtarma alt
süreçlerini de durdurur. Taramanın uzun sürmesi temel modellerin yeniden
eğitildiği anlamına gelmez.

Uygulama dayanakları: [VotingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.VotingClassifier.html),
[olasılık kalibrasyonu](https://scikit-learn.org/stable/modules/calibration.html),
[StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html).
