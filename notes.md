# Proje kararları

Bu dosya, projede alınan önemli kararların kalıcı kaydıdır. Yeni bir önemli
karar alındığında tarih, karar, gerekçe ve durum buraya eklenir. Bir karar
değişirse eski kayıt sessizce silinmez; hangi kararın yerine geçtiği belirtilir.
Bir öneri, onaylanmış veya uygulanmış karar gibi kaydedilmez. Değişikliklerden
önce ilgili kayıtlar okunur; güncel kodla uyuşmazlık varsa açıkça belirtilir.

## 31 Ekim 2026 — Geçerli kararların özeti

### K01 — Veri kaynakları ve deney ayarları

- Üç kaynak vardır: PAYSim, IEEE-CIS ve Elliptic. Bunlardan beş deney ayarı
  oluşturulur; beş bağımsız veri seti olduğu iddia edilmez.
- PAYSim bakiye dahil/hariç ayarları aynı işlemleri, etiketleri ve zaman
  bölmelerini kullanır. Bakiye hariç ayarında dört bakiye alanı ve türevleri
  tüm modellerin girdilerinden çıkarılır.
- IEEE-CIS, etiketli yarışma eğitim dosyası üzerinde zaman sıralı yaklaşık
  %70/%15/%15 olarak bölünür. Kamuya açık etiketsiz yarışma test dosyası,
  başarı ölçülen test kümesi değildir.
- Elliptic pre-43: eğitim 1–28, doğrulama 29–34, test 35–42.
  Elliptic stres: eğitim 1–34, doğrulama 35–42, test 43–49.
  Bu ayarlar örtüşür; bağımsız tekrarlar olarak değerlendirilmez.
- Elliptic `1=illicit` pozitif, `2=licit` negatif olarak eşlenir. `unknown`
  etiketler eğitim hedefinden ve metriklerden dışlanır; uygun grafik
  işlemlerinde etiketleri kullanılmadan bağlam sağlayabilir.
- PAYSim hedefi `isFraud` alanıdır. `isFlaggedFraud` model girdisi değildir.

### K02 — Ortak model kataloğu

Her ayarda aynı 13 ad korunur: Logistic Regression, Random Forest, XGBoost,
Behavioral XGBoost, Graph + XGBoost, CatBoost, LightGBM, Extended LightGBM,
GraphSAGE, GCN, GAT, Ortak Referans Risk Algoritması ve Sabit Kurallı Risk
Algoritması. Veri özellikleri ve grafik anlamı gerektiğinde farklı
adaptörlerle sağlanır; bu uyarlamalar açıkça açıklanır. Modelleri birleştirirken
mevcut yöntemler kaybedilmez. Aynı ad, aynı girdi sütunları anlamına gelmez.

### K03 — İki risk algoritması birbirinden ayrıdır

- Ortak Referans Risk Algoritması: etiketli eğitim verisinden özellik kanıtı
  öğrenen denetimli yöntem; eşiği doğrulamada F1 ile seçilir.
- Sabit Kurallı Risk Algoritması: veri dağılımına veya etiketlere göre
  parametre/eşik öğrenmez. Kullanıcı sabit kurallarla devam edilmesini seçti.
  Mevcut V3 eşik değeri 0,60'tır; bu belge revizyonunda değiştirilmez.
- Sabit kuralların tasarımında geçmiş geliştirme/test geri bildiriminden
  yararlanılmıştır. Bir çalışmada eğitim yapılmaması, tüm geliştirme sürecinin
  testten bağımsız olduğu anlamına gelmez. Risk puanı kalibre olasılık değildir.
- Elliptic adaptörünün mevcut grafik kanıtı en fazla 35 puandır. 60 puanlık
  eşikte pozitif alarm üretemez. Bu kısıt raporlanır; başarıyı yükseltmek için
  sessizce veri setine özel eşik uygulanmaz. Kural kapsamını değiştirmek ayrı
  bir yöntem kararıdır.

### K04 — Ensemble kapsamı ve seçim

- Hard voting, kalibre soft voting ve lojistik regresyon üst modelli temporal
  blending uygulanır. Dashboard'daki stacking adı, out-of-fold temel model
  eğitimi yapıldığı anlamına gelmez.
- Minimum ve maksimum grup boyutları kullanıcı tarafından 2–13 aralığında
  seçilir. Minimum 2'ye sabitlenmez; yalnızca 1 seçeneği kaldırılmıştır.
  Bu karar önceki sabit minimum yorumunun yerine geçer.
- Tüm 13 model ve tüm boyutlar seçilirse 8.178 grup, üç yöntemde ayar başına
  24.534, beş ayarda toplam 122.670 aday vardır. Tekli gruplar aday değildir.
- Adaylar doğrulamada AP, eşitlikte F1 ile seçilir. Her ayarda ilk 10 birleşim
  mevcut aramanın test aşamasından önce belirlenir; test skoruyla yeniden
  sıralanmaz. Her grup için temel modeller yeniden eğitilmez.
- Hard voting kayıtlı temel eşikleri kullanır; beraberlik negatif karardır.
  Sabit kural modelinin sürekli negatif olduğu Elliptic'te onu içeren ikili
  hard voting birleşimleri de sürekli negatif karar verir.
- Tek model referansı, taramaya katılan temel modeller arasından aynı
  doğrulama sıralama bölümünde ham AP, eşitlikte kayıtlı eşikle F1 kullanılarak
  seçilir. Rengi farklıdır; seçili sıralamadaki konumunda ve ilgili sayfada
  gösterilir, başa sabitlenmez. Aday sayısına veya ilk 10 birleşime katılmaz.

### K05 — Mevcut doğrulama protokolünün sınırları

- Ensemble aşamasında doğrulamanın farklı zaman grupları yaklaşık %50
  kalibrasyon/üst model, %25 soft/stacking eşiği ve %25 sıralama için ayrılır.
  Aynı zaman damgası bölünmez; her blokta iki sınıf da bulunmalıdır.
- Mevcut uygulamada erken durdurma/checkpoint seçimi kullanan temel modeller
  doğrulamanın tamamını kullanır. Öğrenilen temel eşikler de doğrulamanın
  tamamından seçilir. Bu nedenle son sıralama bloğu temel model seçiminden
  bağımsız değildir. Belgede olasılık gibi değil mevcut davranış olarak yazılır.
- Tek modelin kayıtlı F1 eşiği ile soft/stacking eşiğinin seçim verileri
  farklıdır. Aynı sıralama dönemi üzerinde ölçülmeleri, eşik seçim politikalarının
  eşit olduğu anlamına gelmez. AP doğrudan çalışma eşiğine bağlı değildir.
- Bu sınırlamaların belgelenmesi, protokolün kodda düzeltilmesi olarak sunulmaz.
  Bağımsız seçim katmanları ve yeni dokunulmamış değerlendirme dönemi ayrı bir
  çalışma gerektirir; bu revizyonda eğitimler veya bölmeler değiştirilmez.

### K06 — Ölçüm ve sonuçların adlandırılması

- Belgede ölçüm adı Average Precision (AP) olarak kullanılır. Mevcut
  dashboard'daki `PR-AUC` alanı AP hesaplamasının arayüz adıdır; trapezoidal
  PR-AUC ile aynı hesaplama olduğu ileri sürülmez.
- Geçmiş test dönemleri geliştirme sırasında incelendiğinden mevcut sonuçlar
  `development-stage holdout results` olarak tanımlanır. Sürecin sonundaki
  test adımı, yeni ve hiç görülmemiş bağımsız değerlendirme olduğu iddiasını
  taşımaz. Yeni bağımsız performans kanıtı için yeni veri/dönem gerekir.
- Elliptic'te AP için sınıf oranı, değerlendirilen dönemin etiketli işlemlerinden
  hesaplanır. Tüm düğümler içindeki illicit oranı ile yalnızca etiketli
  düğümlerdeki pozitif oranı birbirine karıştırılmaz.

### K07 — Dashboard ve depo düzeni

- Çalışma akışı dashboard üzerindendir; eski notebook akışı ana çalışma
  yöntemi değildir. Ortak katalog, toplu eğitim, tarihli sonuçlar ve
  Model birleşimleri ekranı korunur. Birleşimler sekmesi Eğitim merkezi'nin
  altında bulunur.
- Koyu/açık tema, açılır kapanır sol panel, tarihli sonuçların sayfalanması,
  veri seti filtreleri ve sütun başlıklarından sıralama kullanılır.
- Ana çalışma klasörleri `dashboard`, `datasets`, `latex` ve `output` olarak
  düzenlenmiştir. Veri dosyaları korunur; üretilen sonuçlar `output` altında
  tutulur ve Git'e eklenmez. Silinmesi istenen geçmiş eğitim kayıtları daha
  önce yedeklenmiştir; bu işlem yeni eğitim protokolü onayı sayılmaz.

### K08 — Akademik belge ve bu revizyonun sınırı

- Rapor İngilizcedir. Güncel teslim: kapak, içindekiler, şekil/tablo listeleri,
  Introduction, Background ve ilgili kaynakça. Sonuç bölümleri bu teslimin
  kapsamına eklenmez.
- Ders: SWE401; dönem: 2026–2027 Güz. Danışman: Prof. Dr. Devrim AKGÜN.
  Öğrenciler: B211202551 Ukbe Taha Şahinkaya; B221202061 Türkbey Yozçu;
  B221202063 Yiğit Şeker. Bireysel görev dağılımı uydurulmaz.
- `Financial Fraud Detection and Risk Scoring` geçici başlıktır; kesin başlık
  onayı kaydedilmemiştir.
- Kullanıcının bu revizyondaki talimatı: `notes.md` ve rapor belgelerini
  güncellemek; uygulama, eğitim kodu, model politikaları, veri bölmeleri ve
  eğitim sonuçlarını değiştirmemek. PDF yeniden export edilip incelenir.
- Small LLM ile açıklama bileşeni mevcut uygulamanın parçası olarak
  doğrulanmamıştır. Onaylı geliştirme kararı verilmeden uygulanmış veya
  kesinleşmiş kapsam gibi rapora eklenmez.

### K09 — İlk teslimin akademik yapısı ve tekrarların azaltılması

- Durum: 31 Ekim 2026 tarihli rapor revizyonunda uygulandı; uygulama koduna
  veya eğitim politikasına ilişkin yeni bir karar alınmadı.
- Introduction & Background tesliminde arka plan bölümü kavramlara ve
  literatüre odaklanır. Ayrıntılı bölme, eşik, veri erişimi ve blok sayısı
  tabloları sonraki Method/System Design bölümü için
  `latex/sections/methodology_details.tex` dosyasında korunur; ilk PDF'ye
  eklenmez. Bu karar, K08'in belge kapsamını netleştirir.
- Tekrarlanan metodolojik sınırlamalar Introduction 1.5'te toplanır. Bilimsel
  sınırlamalar silinmez; düzeltme sürecini anlatan savunmacı cümleler çıkarılır.
- Elliptic'te sabit politika ortak katalog/taşınabilirlik kontrolü olarak
  tutulur. Katalogdan çıkarma, eşik düşürme veya yeni model ekleme yapılmaz.
- Kaynakçada görünür URL/DOI adresleri yazdırılır. Platt, Wolpert ve ilgili
  birincil çalışmalar, yalnızca kütüphane belgelerine dayanmayı önlemek için
  kullanılır. Yeni literatürün incelenmesi o yöntemlerin uygulandığı anlamına
  gelmez.
- Özet ve önsöz tam rapor şablonunda vardır; kullanıcının istediği sınırlı
  ilk teslimde bilinçli olarak dışarıda tutulur. Yeni bir ders gereksinimi
  gelmeden bu kapsam değiştirilmez.
- Son kaynak ve kod incelemesinde takım adı kaynakta geçtiği gibi `[ods.ai]`
  önekiyle yazıldı. Tek model referansının kayıtlı eşiğinin otomatik seçilmiş,
  elle verilmiş veya sabit politika eşiği olabileceği belgeye açıklandı; bu,
  K05'teki otomatik eşik seçiminin veri erişimi sınırlamasını değiştirmez.

### K10 — Assignment 1 teslim kopyası

- Kapak, içindekiler, listeler, Introduction, Background ve kaynakçayı içeren
  PDF ile bağımsız derleme için gerekli kaynaklar kökteki `Assignment 1/`
  klasöründe bir teslim anı kopyası olarak tutulur. Ana `latex/` klasöründeki
  sonraki değişiklikler bu kopyaya otomatik yansımaz.

## Sonraki kararlar için kayıt biçimi

Her yeni kayıtta aşağıdakiler bulunur:

- Tarih ve benzersiz karar numarası.
- Alınan karar ve kapsamı.
- Gerekçesi, önemli etkileri ve varsa yerine geçtiği karar.
- Durumu: kararlaştırıldı, uygulandı veya yalnızca öneri/bekleyen konu.
- İlgili dosya veya doğrulanabilir çıktı; önerinin uygulandığı varsayılmaz.
