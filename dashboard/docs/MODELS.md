# Ortak model rehberi

Model adları dataset isminden bağımsızdır. Tüm 13 yöntem beş veri seçeneğinde çalışır. Açıklamalar dashboard kataloğuyla aynı kaynaktan üretilmiştir.

Katalog: [catalog.py](../catalog.py). Eğitim: [training.py](../ml/training.py). Adaptörler: [dataset_adapters.py](../ml/dataset_adapters.py).

## XGBoost

İşlem özelliklerinden ardışık karar ağaçları öğrenir.

Her yeni ağaç önceki ağaçların hatalarını azaltır. Pozitif sınıf ağırlığı yalnızca eğitim etiketlerinden hesaplanır. Doğrulama AP ile erken durdurma, doğrulama F1 ile karar eşiği seçilir.

PAYSim: adım, tutar, işlem türü ve seçeneğe göre dört bakiye. IEEE-CIS: temel işlem/kart/C/D/M alanları. Elliptic: 93 yerel anonim özellik.

Model kimligi: `xgboost`. Calisma grubu: `boosting`.

## Behavioral XGBoost

XGBoost’a davranış bağlamı ekler.

XGBoost ile aynı eğitim ve eşik mantığı uygulanır. PAYSim ve IEEE-CIS geçmiş sayımları mevcut zaman damgasından kesinlikle önceki kayıtlardan çıkarılır. Elliptic uyarlaması aynı zaman dilimindeki komşuların yerel özellik ortalamalarıdır; gerçek hesap geçmişi değildir.

PAYSim: işlem alanları + 20 gönderici/alıcı geçmiş özelliği. IEEE-CIS: temel alanlar + kart geçmişi. Elliptic: 93 yerel alan + 93 komşuluk ortalaması.

Model kimligi: `behavioral_xgboost`. Calisma grubu: `boosting`.

## Graph + XGBoost

İlişki grafiğinden üretilen sayısal özelliklerle XGBoost çalıştırır.

Grafik bir sinir ağıyla öğrenilmez; bağlantı istatistikleri tabloya eklenir. PAYSim/IEEE-CIS geçmiş ilişkileri, Elliptic aynı adımın bağlantı yapısı kullanılır. Elliptic sonucu çevrimdışı grafik değerlendirmesidir.

PAYSim: davranış + geçmiş grafik özellikleri. IEEE-CIS: kart, cihaz/e-posta ve çift geçmiş sayımları. Elliptic: yerel alanlar + gelen/giden bağlantı sayıları.

Model kimligi: `graph_xgboost`. Calisma grubu: `boosting`.

## Logistic Regression

Standartlaştırılmış özelliklerin doğrusal birleşiminden skor üretir.

Eksik sayılar eğitim medyanıyla doldurulur, ölçek yalnızca eğitimden öğrenilir. Kategoriler eğitim sözlüğüyle one-hot kodlanır. Dengeli sınıf ağırlığı ve doğrulama F1 eşiği kullanılır.

Her dataset’in temel işlem özellikleri; PAYSim’in bakiye seçimi korunur. Etiket ve ham hesap/işlem kimlikleri girdiye girmez.

Model kimligi: `logistic`. Calisma grubu: `logistic`.

## Random Forest

Birçok bağımsız karar ağacının skorlarını birleştirir.

Ağaçlar farklı örnek ve özellik alt kümeleriyle eğitilir. Eksikler eğitim medyanıyla doldurulur. Dengeli sınıf ağırlığı kullanılır; ağaç sayısı, derinlik ve yaprak boyutu ayarlanabilir. Eşik doğrulamada seçilir.

Temel dataset özellikleri ve eğitimde tanımlanan kategori göstergeleri.

Model kimligi: `forest`. Calisma grubu: `forest`.

## CatBoost

Kategorik alanları doğal olarak işleyen ağaç artırma modeli.

Kategoriler sayısal bir sıralama gibi yorumlanmadan modele verilir. Sınıf ağırlıkları eğitimden hesaplanır, en iyi iterasyon ağırlıksız doğrulama PR-AUC ile seçilir. CatBoost PRAUC ölçüsü ile rapordaki sklearn Average Precision birebir aynı değildir. Karar eşiği doğrulama F1 değerine göre dondurulur.

Temel dataset özellikleri; IEEE-CIS kart, ürün ve M kategorileri; PAYSim işlem türü. Elliptic alanları sayısaldır.

Model kimligi: `catboost`. Calisma grubu: `boosting`.

## LightGBM

Histogram tabanlı ağaç artırma modeli.

Yaprakları hata azalmasına göre büyütür. Eğitim sınıf oranıyla ağırlıklandırılır. Doğrulama AP ile erken durdurulur; F1 eşiği yalnızca doğrulamada belirlenir.

Temel dataset özellikleri. Kategoriler yalnızca eğitimde görülen sözlükle kodlanır; yeni kategoriler eksik kabul edilir.

Model kimligi: `lightgbm`. Calisma grubu: `boosting`.

## Extended LightGBM

Aynı LightGBM yöntemini genişletilmiş bir özellik kümesiyle kullanır.

Eğitim mantığı LightGBM ile aynıdır; fark ek özelliklerdedir. IEEE-CIS için V ve kimlik alanları, PAYSim için davranış/grafik bağlamı, Elliptic için yayımlanan komşuluk alanları eklenir. Ek alanlar daha yüksek sonuç garantilemez.

PAYSim: temel + davranış + grafik. IEEE-CIS: temel + V1–V339 + mevcut identity alanları + geçmiş/tutar/zaman türevleri. Elliptic: 165 anonim alan + bağlantı sayıları. Yayımlanmış anonim toplulaştırmaların zaman semantiği kesin değildir.

Model kimligi: `lightgbm_extended`. Calisma grubu: `boosting`.

## GraphSAGE

Komşu düğüm temsillerini ortalayarak grafik üzerinde öğrenir.

İki mesajlaşma katmanı ve sınıflandırıcı kullanılır. PAYSim/IEEE-CIS işlemleri bağlantı olarak, Elliptic işlemleri düğüm olarak sınıflandırılır. İlk ikisinde kesin geçmiş komşuluk örneklenir; Elliptic bağımsız aynı-adım grafikleriyle çalışır. En iyi epoch doğrulama AP, eşik doğrulama F1 ile seçilir.

PAYSim: gerçek hesap bağlantıları. IEEE-CIS: kart–cihaz/e-posta vekil bağlantıları. Elliptic: Bitcoin akış bağlantıları ve 93 yerel özellik.

Model kimligi: `graphsage`. Calisma grubu: `gnn`.

## GCN

Dereceye göre normalize edilen komşuluk mesajlarını birleştirir.

GraphSAGE ile aynı veri/split/eşik düzeninde iki GCNConv katmanı kullanır. PAYSim/IEEE-CIS örneklenmiş zamansal alt grafik, Elliptic aynı-adım tam grafik kullanır. Örneklenmiş GCN, tam-grafik GCN normalizasyonuna bir yaklaşımdır.

GraphSAGE ile aynı dataset adaptörleri; komşuluk birleştirme işlemi GCN normalizasyonudur.

Model kimligi: `gcn`. Calisma grubu: `gnn`.

## GAT

Komşuların katkısını öğrenilen dikkat ağırlıklarıyla belirler.

GraphSAGE ile aynı veri/split/eşik düzeninde iki tek-başlıklı GATConv katmanı kullanır. Dikkat ağırlığı bir işlemin fraud nedenini tek başına açıklamaz.

GraphSAGE ile aynı dataset adaptörleri; ortalama yerine öğrenilen dikkat kullanılır.

Model kimligi: `gat`. Calisma grubu: `gnn`.

## Ortak Referans Risk Algoritması

Eğitim referansına göre kanıt puanlarını birleştiren denetimli yöntem.

Eğitim etiketlerini ve özellik dağılımlarını kullanarak kanıt aralıkları oluşturur; katkılar ortak risk skoruna çevrilir. Eşik doğrulamada otomatik seçilir. Sabit kurallı, eğitimsiz algoritmayla karıştırılmamalıdır.

Dataset adaptörünün sayısal alanları; PAYSim bakiye hariç seçeneğinde bakiye referansı çıkarılır. Elliptic 93 yerel alan kullanır.

Model kimligi: `risk_rules`. Calisma grubu: `rules`.

## Sabit Kurallı Risk Algoritması

Eğitim yapmadan, önceden belirlenmiş kurallarla risk puanı üretir.

Hiçbir etiket, dağılım veya referans öğrenilmez. İlişkili kurallardan yalnızca grup içi en yüksek katkı sayılır; sabit eşik %60’tır. Skor kalibre edilmiş olasılık değildir. Etiketler yalnızca tahmin dosyası yazıldıktan sonra değerlendirme için okunur. Mevcut V3 kuralları değiştirilmemiştir.

Adaptörün anlamı bilinen alanları. Bakiye hariç PAYSim’de bakiye kuralları devre dışıdır. Elliptic yalnızca grafik kanıtı sağlar: azami %35 puan, dolayısıyla sabit %60 eşikte alarm yok.

Model kimligi: `fixed_rules`. Calisma grubu: `fixed`.

## Onceki modellerin eslenmesi

| Onceki kimlik | Ortak ad | Tarihsel veri secenegi |
|---|---|---|
| `full` | XGBoost | PAYSim bakiye dahil |
| `no_balance` | XGBoost | PAYSim bakiye haric |
| `behavioral` | Behavioral XGBoost | PAYSim bakiye haric |
| `graph` | Graph + XGBoost | PAYSim bakiye haric |
| `graphsage` | GraphSAGE | PAYSim bakiye haric |
| `paysim_logistic` | Logistic Regression | PAYSim bakiye dahil |
| `paysim_forest` | Random Forest | PAYSim bakiye dahil |
| `paysim_catboost` | CatBoost | PAYSim bakiye dahil |
| `paysim_lightgbm` | LightGBM | PAYSim bakiye dahil |
| `ieee_xgboost` | XGBoost | IEEE-CIS |
| `ieee_logistic` | Logistic Regression | IEEE-CIS |
| `ieee_forest` | Random Forest | IEEE-CIS |
| `ieee_behavioral` | Behavioral XGBoost | IEEE-CIS |
| `ieee_graph` | Graph + XGBoost | IEEE-CIS |
| `ieee_graphsage` | GraphSAGE | IEEE-CIS |
| `ieee_catboost` | CatBoost | IEEE-CIS |
| `ieee_lightgbm` | LightGBM | IEEE-CIS |
| `ieee_lightgbm_extended` | Extended LightGBM | IEEE-CIS |
| `elliptic_logistic` | Logistic Regression | Elliptic |
| `elliptic_forest` | Random Forest | Elliptic |
| `elliptic_xgboost` | XGBoost | Elliptic |
| `elliptic_catboost` | CatBoost | Elliptic |
| `elliptic_lightgbm` | LightGBM | Elliptic |
| `elliptic_graph_xgboost` | Graph + XGBoost | Elliptic |
| `elliptic_graphsage` | GraphSAGE | Elliptic |
| `elliptic_gcn` | GCN | Elliptic |
| `elliptic_gat` | GAT | Elliptic |
| `risk_rules` | Ortak Referans Risk Algoritması | tum datasetler |
| `fixed_rules` | Sabit Kurallı Risk Algoritması | tum datasetler |

Eski metrikler yeniden hesaplanmaz. Kayitlar okunurken adlar eslenir; ozgun ad ve uygulama bilgisi ayrintida korunur. Yeni katalog surumu 2 olarak kaydedilir. Katalog oncesi ve sonrasi girdilerin ayni oldugu varsayilmaz.

## Uygulama kaynaklari

[PyG katmanlari](https://pytorch-geometric.readthedocs.io/en/stable/cheatsheet/gnn_cheatsheet.html) ve [CatBoost siniflandirma metrikleri](https://catboost.ai/docs/en/concepts/loss-functions-classification) katman/metric secimini belgeler. Katman adi ortak olsa da islem-dugum ve islem-baglanti hedefleri ayni gorev degildir.
