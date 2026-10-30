# PAYSim

Kaynak dosya: `fraud_data.csv`. Tek dosya dashboard’da iki seçenekle kullanılır:
**bakiye dahil** ve **bakiye hariç**. Kaynak satırlar, etiketler ve zaman bölmeleri
aynıdır. İkinci seçenekte `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`,
`newbalanceDest` ve bu alanlardan türetilen özellikler bütün yöntemlerden çıkarılır.

`isFraud` hedef, `isFlaggedFraud` dışlanan hazır işaretleme alanıdır. Hesap adları
yalnızca geçmiş ve grafik eşleştirmesinde kullanılır. Bölmeler ve geçmiş özellikleri
gerektiğinde dashboard tarafından otomatik hazırlanır ve `output/data/paysim/`
altına yazılır; önce notebook veya başka model çalıştırmak gerekmez.

İşlem sonrası bakiyeli sonuçlar çevrimdışı taramayı temsil eder. Bakiye hariç
seçenekte mevcut V3 sabit kurallı algoritma alarm üretemez; bu başarı değildir.
Tüm alanların açıklamaları dashboard’daki veri sözlüğündedir.
