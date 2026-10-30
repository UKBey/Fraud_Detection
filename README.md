# Fraud Detection

Yerel dashboard; PAYSim, IEEE-CIS ve Elliptic veri kümelerinde zamansal fraud
deneyleri çalıştırır ve kayıtlı sonuçları karşılaştırır.

## Başlangıç

Proje kökünde Python ortamına `numpy`, `pandas`, `scikit-learn`, `xgboost` ve
`psutil` kurun. Dashboard'u başlatın:

```powershell
python -m pip install numpy pandas scikit-learn xgboost psutil
python dashboard/server.py
```

Tarayıcıda `http://127.0.0.1:8765/` adresini açın. CatBoost ve LightGBM'in
ayrı ortamı için [IEEE-CIS kurulumuna](datasets/ieee_cis/README.md), GraphSAGE
ortamı için `gnn_test.ipynb` adımlarına bakın.

## Dosyalar

- `dashboard/`: arayüz, yerel API ve testler.
- `scripts/`: veri hazırlama, eğitim, değerlendirme ve ortak risk algoritması.
- `datasets/ieee_cis/`, `datasets/eliptic/`: kaynak dosyalar ve veri notları.
- `fraud_data.csv`: PAYSim kaynak verisi; `time_splits/` hazırlanan ayrımlar.
- `baselines.ipynb`, `gnn_test.ipynb`: deney ve GraphSAGE hazırlama notebook'ları.
- `dashboard_runs/` ve `*_models/`: yerel eğitim çıktıları; Git dışında tutulur.

PAYSim ayrımları için `python scripts/split_dataset_by_time.py` çalıştırın.
Elliptic'in iki farklı test dönemi ve etiketsiz işlemler için
[veri açıklamasını](datasets/eliptic/README.md) okuyun. Ortak algoritmanın
nasıl çalıştığı [burada](scripts/RISK_ALGORITHM.md) açıklanır.

Eğitim veya etiket kullanmayan yeni yöntem, model menüsündeki
**Sabit Kurallı Fraud Modeli · Eğitimsiz** seçeneğidir. Tek politika tüm
datasetlerde adapter'larla çalışır; kurallar, ağırlıklar ve %60 eşik sabittir.
Etiketsiz kullanım, karar gerekçeleri ve sınırlar için
[sabit model açıklamasını](scripts/FIXED_RULE_MODEL.md) okuyun.

Kaynak CSV dosyaları Git LFS kullanır; klonlama ve ekleme öncesi `git lfs install`
çalıştırın. GitHub'ın LFS kota ve dosya limitlerini ayrıca kontrol edin.

## Kontroller

```powershell
python -m unittest discover -s dashboard -p 'test_*.py'
.\.venv-graphsage-runall\Scripts\python.exe -m unittest discover -s scripts -p 'test_*.py'
node dashboard/check.mjs
node dashboard/test_help.mjs
node dashboard/test_threshold_lab.js
node dashboard/test_risk_batch.js
node dashboard/test_fixed_rules.js
python -m unittest discover -s scripts -p test_fixed_rules.py
```

Scripts testleri için önce `gnn_test.ipynb` ile GraphSAGE ortamını hazırlayın.
İsteğe bağlı model paketleri bulunmayan ortamda bazı model testleri atlanır.
