# Fraud Detection

PAYSim, IEEE-CIS ve Elliptic üzerinde deney çalıştıran yerel kontrol paneli.
Eğitim, sonuç geçmişi, model açıklamaları ve veri sözlükleri dashboard içindedir.

## Başlatma

Proje kökünde:

```powershell
python -m pip install -r dashboard/requirements.txt
python dashboard/server.py
```

Adres: http://127.0.0.1:8765/

Sunucu yalnızca yerel bilgisayardan erişime açıktır. Eğitim paketleri sunucunun
Python ortamında veya mevcut `.venv-ieee` ortamında bulunabilir. Uygun ortam
çalışma başlatılırken otomatik seçilir. Yeni bir makinede GNN kurulumu:

```powershell
python dashboard/ml/gnn/gnn_runtime.py --build auto
```

Bu komut uyumlu PyTorch, PyG ve zamansal örnekleyici ortamını kurup doğrular.
Notebook çalıştırılması gerekmez. Mevcut sanal ortamlar taşınmadı; taşımak
içlerindeki mutlak yolları bozabildiği için kökte gizli ve Git dışında kalırlar.

## Veri seçenekleri

| Seçenek | Girdiler ve değerlendirme |
|---|---|
| PAYSim · bakiye dahil | İşlem alanları ve dört işlem öncesi/sonrası bakiye |
| PAYSim · bakiye hariç | Aynı satırlar ve bölmeler; bakiye ve bakiye türevleri çıkarılır |
| IEEE-CIS | Etiketli yarışma eğitim dosyasından zaman sıralı %70/%15/%15 iç bölme |
| Elliptic · 43 öncesi | Eğitim 1–28, doğrulama 29–34, test 35–42 |
| Elliptic · 43 sonrası stres testi | Eğitim 1–34, doğrulama 35–42, test 43–49 |

PAYSim fiziksel olarak iki kez kopyalanmaz: tek kaynak dosyaya iki farklı
özellik sözleşmesi uygulanır. Bölme satır oranı yerine farklı step değerleri
üzerinden yapılır. Hazırlanan bölmeler ve geçmiş özellikleri gerektiğinde
otomatik oluşturulur. Kimlikler ilişki kurmak içindir; ham kimlik kodları
sınıflandırıcının sayısal özelliklerine verilmez.

Kaynak dosyalar:
- `datasets/paysim/fraud_data.csv`
- `datasets/ieee_cis/train_transaction.csv` ve `train_identity.csv`
- `datasets/eliptic/elliptic_txs_{features,classes,edgelist}.csv`

Bütün özgün alanlar, dışlanan sütunlar, anonim özellikler ve yöntem
uyarlamaları dashboard’daki **Veri ve sinyaller** sayfalarında açıklanır.
Anonim alanlara belgelenmemiş anlamlar atanmaz.

## Ortak modeller

Beş veri seçeneğinin tamamında aynı 13 yöntem bulunur:
XGBoost, Behavioral XGBoost, Graph + XGBoost, Logistic Regression,
Random Forest, CatBoost, LightGBM, Extended LightGBM, GraphSAGE, GCN, GAT,
Ortak Referans Risk Algoritması ve Sabit Kurallı Risk Algoritması.

Ayrıntılar: [model rehberi](dashboard/docs/MODELS.md).
Tanımların tek kaynağı [katalog](dashboard/catalog.py); ortak eğitim ve çıktı
sözleşmesi [training.py](dashboard/ml/training.py), dataset uyarlamaları
[dataset_adapters.py](dashboard/ml/dataset_adapters.py) içindedir.

Eski “Full baseline” ve “No-balance” aynı XGBoost yönteminin iki PAYSim veri
seçeneğidir. Behavioral ve Graph aileleri korunmuştur. Dataset adını model
adına ekleyen eski isimler ortak ailelere eşlenir. Eski çalışmaların özgün
adları, parametreleri, metrikleri ve dosyaları korunur; katalog öncesi oldukları
ayrıntıda belirtilir. Yeni özellik/ön işleme sürümüyle birebir aynı deney
oldukları varsayılmaz.

Denetimli modellerin karar eşiği doğrulama F1 ile seçilir ve test için dondurulur.
Sabit kurallı algoritma eğitim yapmaz; V3 kuralları ve %60 eşiği korunmuştur.
Bu algoritma bakiye hariç PAYSim ve Elliptic uyarlamalarında alarm üretmez;
bu durum başarılı tespit olarak yorumlanmamalıdır. Bu düzenleme algoritmayı
güçlendirme çalışması değildir.

## Toplu çalışmalar

**Model birleşimleri** ekranında hard voting, soft voting ve stacking ile
2’li–13’lü bütün gruplar taranabilir. Sıralama doğrulama PR-AUC, eşitlikte F1
üzerindendir; sadece ilk 10 aday final testinde değerlendirilir. Temel modeller
yeniden eğitilmez. Eksik doğrulama tahminleri kayıtlı modellerden kurtarılır.
Stacking ve soft voting kalibrasyonu ayrı bir üst öğrenme adımıdır.
[Ayrıntılı birleşim protokolü](dashboard/docs/ENSEMBLES.md).

Eğitim merkezinde üç kapsam seçilebilir:
1. Seçili model ve seçili veri kümesi.
2. Seçili modeli beş veri seçeneğinde çalıştırma.
3. Seçili veri kümesinde 13 modeli çalıştırma.

Seçili modelin ayarları formdan alınır; diğer modeller kendi varsayılanlarıyla
başlatılır. Kuyruk varsayılan olarak tek çalışma yürütür; sınır 1–4 arasında
ayarlanabilir. Eksik ortam veya dosya bulunan kombinasyonlar gerekçesiyle
listelenir; sessizce atlanmaz. Her çalışma ayrı log, zaman ve çıktı kaydına sahiptir.

Sunucu kapatılınca başlamış eğitim süreci devam edebilir. Bekleyen işler diskte
saklanır ve sunucu yeniden açılınca devam eder. Yeniden açılan sunucu çalışan
süreçleri sayar ve doğrulanmış işçileri durdurabilir. Kuyruktaki işler de iptal
edilebilir. Yeniden başlatırken başka bir dashboard sunucusunu aynı çıktı
klasörüne bağlamayın.

## Klasör yapısı

```text
dashboard/
  server.py, catalog.py, analysis.py, data_profiles.py, dataset_docs.py
  web/                  HTML, CSS, JavaScript
  ml/
    training.py         ortak eğitim ve çıktı sözleşmesi
    dataset_adapters.py dataset uyarlamaları ve otomatik hazırlık
    dashboard_worker.py bağımsız çalışma süreci
    features/           PAYSim/IEEE geçmiş ve ilişki özellikleri
    gnn/                GraphSAGE, GCN, GAT ve ortam doğrulaması
    rules/              iki ortak risk algoritması
    legacy/             önceki uygulamalar ve tarihsel doğrulama
    tools/              veri indirme, bölme, analiz ve rapor araçları
  tests/                regresyonlar ve küçük gerçek eğitim kontrolleri
  docs/                 model ve algoritma belgeleri
datasets/               kaynak CSV’ler ve veri notları
latex/                  akademik rapor kaynakları
output/
  runs/                 tarihli dashboard çalışmaları
  data/                 bölmeler, özellik önbellekleri ve veri raporları
  legacy/               önceki model dosyaları
  archive/              eski notebook’lar; yeni akışta kullanılmaz
  pdf/                  dışa aktarılan raporlar
```

`output/` ve Python ortamları Git dışında; kaynak CSV’ler Git LFS ile izlenir.
Mevcut kaynak veri ve sonuçlar silinmeden yeni konumlarına taşınmıştır.
Raporların tarihsel sonuç tabloları bu düzenleme sırasında yeniden üretilmedi.

## Kontroller

```powershell
python dashboard/check.py
python dashboard/check.py --smoke
```

İlk komut birim/API ve JavaScript kontrollerini çalıştırır. `--smoke` ayrıca
geçici küçük kaynaklardan bütün 65 model–veri kombinasyonunu gerçek arka uçlarla
eğitir/değerlendirir. GNN ve boosting ortamları eksikse açık hata verir.
Bunlar çalışabilirlik kontrolleridir; tam dataset eğitimi veya başarı ölçümü değildir.
