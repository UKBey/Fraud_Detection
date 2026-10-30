"""Public model names and dataset contracts, independent of training backends."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASETS = {
    'paysim': {'name': 'PAYSim · bakiye dahil', 'source': 'paysim', 'balance': True,
               'description': 'İşlem türü, tutar, hesap ilişkileri ve işlem öncesi/sonrası bakiyeler. İşlem sonrası alanlar nedeniyle çevrimdışı değerlendirme.'},
    'paysim_no_balance': {'name': 'PAYSim · bakiye hariç', 'source': 'paysim', 'balance': False,
               'description': 'Aynı kayıtlar, aynı etiketler ve aynı zaman bölmeleri. Dört bakiye sütunu ve bakiye türevleri hiçbir modelin girdisine verilmez.'},
    'ieee_cis': {'name': 'IEEE-CIS', 'source': 'ieee_cis', 'balance': False,
               'description': 'Etiketli yarışma eğitim kayıtlarının zaman sıralı %70/%15/%15 ayrımı. Kart ve cihaz alanları müşteri kimliği yerine kullanılan vekillerdir.'},
    'elliptic_pre': {'name': 'Elliptic · 43 öncesi', 'source': 'eliptic', 'balance': False,
               'description': 'Eğitim 1–28, doğrulama 29–34, test 35–42. Bilinmeyen etiketli düğümler grafikte bulunur; hedef ve metriklerde kullanılmaz.'},
    'elliptic': {'name': 'Elliptic · 43 sonrası stres testi', 'source': 'eliptic', 'balance': False,
               'description': 'Eğitim 1–34, doğrulama 35–42, test 43–49. Geç dönemdeki dağılım değişimi ayrı değerlendirilir.'},
}

MODELS = {
    'xgboost': dict(name='XGBoost', kind='boosting', package='xgboost',
        summary='İşlem özelliklerinden ardışık karar ağaçları öğrenir.',
        method='Her yeni ağaç önceki ağaçların hatalarını azaltır. Pozitif sınıf ağırlığı yalnızca eğitim etiketlerinden hesaplanır. Doğrulama AP ile erken durdurma, doğrulama F1 ile karar eşiği seçilir.',
        features='PAYSim: adım, tutar, işlem türü ve seçeneğe göre dört bakiye. IEEE-CIS: temel işlem/kart/C/D/M alanları. Elliptic: 93 yerel anonim özellik.'),
    'behavioral_xgboost': dict(name='Behavioral XGBoost', kind='boosting', package='xgboost',
        summary='XGBoost’a davranış bağlamı ekler.',
        method='XGBoost ile aynı eğitim ve eşik mantığı uygulanır. PAYSim ve IEEE-CIS geçmiş sayımları mevcut zaman damgasından kesinlikle önceki kayıtlardan çıkarılır. Elliptic uyarlaması aynı zaman dilimindeki komşuların yerel özellik ortalamalarıdır; gerçek hesap geçmişi değildir.',
        features='PAYSim: işlem alanları + 20 gönderici/alıcı geçmiş özelliği. IEEE-CIS: temel alanlar + kart geçmişi. Elliptic: 93 yerel alan + 93 komşuluk ortalaması.'),
    'graph_xgboost': dict(name='Graph + XGBoost', kind='boosting', package='xgboost',
        summary='İlişki grafiğinden üretilen sayısal özelliklerle XGBoost çalıştırır.',
        method='Grafik bir sinir ağıyla öğrenilmez; bağlantı istatistikleri tabloya eklenir. PAYSim/IEEE-CIS geçmiş ilişkileri, Elliptic aynı adımın bağlantı yapısı kullanılır. Elliptic sonucu çevrimdışı grafik değerlendirmesidir.',
        features='PAYSim: davranış + geçmiş grafik özellikleri. IEEE-CIS: kart, cihaz/e-posta ve çift geçmiş sayımları. Elliptic: yerel alanlar + gelen/giden bağlantı sayıları.'),
    'logistic': dict(name='Logistic Regression', kind='logistic', package='sklearn',
        summary='Standartlaştırılmış özelliklerin doğrusal birleşiminden skor üretir.',
        method='Eksik sayılar eğitim medyanıyla doldurulur, ölçek yalnızca eğitimden öğrenilir. Kategoriler eğitim sözlüğüyle one-hot kodlanır. Dengeli sınıf ağırlığı ve doğrulama F1 eşiği kullanılır.',
        features='Her dataset’in temel işlem özellikleri; PAYSim’in bakiye seçimi korunur. Etiket ve ham hesap/işlem kimlikleri girdiye girmez.'),
    'forest': dict(name='Random Forest', kind='forest', package='sklearn',
        summary='Birçok bağımsız karar ağacının skorlarını birleştirir.',
        method='Ağaçlar farklı örnek ve özellik alt kümeleriyle eğitilir. Eksikler eğitim medyanıyla doldurulur. Dengeli sınıf ağırlığı kullanılır; ağaç sayısı, derinlik ve yaprak boyutu ayarlanabilir. Eşik doğrulamada seçilir.',
        features='Temel dataset özellikleri ve eğitimde tanımlanan kategori göstergeleri.'),
    'catboost': dict(name='CatBoost', kind='boosting', package='catboost',
        summary='Kategorik alanları doğal olarak işleyen ağaç artırma modeli.',
        method='Kategoriler sayısal bir sıralama gibi yorumlanmadan modele verilir. Sınıf ağırlıkları eğitimden hesaplanır, en iyi iterasyon ağırlıksız doğrulama PR-AUC ile seçilir. CatBoost PRAUC ölçüsü ile rapordaki sklearn Average Precision birebir aynı değildir. Karar eşiği doğrulama F1 değerine göre dondurulur.',
        features='Temel dataset özellikleri; IEEE-CIS kart, ürün ve M kategorileri; PAYSim işlem türü. Elliptic alanları sayısaldır.'),
    'lightgbm': dict(name='LightGBM', kind='boosting', package='lightgbm',
        summary='Histogram tabanlı ağaç artırma modeli.',
        method='Yaprakları hata azalmasına göre büyütür. Eğitim sınıf oranıyla ağırlıklandırılır. Doğrulama AP ile erken durdurulur; F1 eşiği yalnızca doğrulamada belirlenir.',
        features='Temel dataset özellikleri. Kategoriler yalnızca eğitimde görülen sözlükle kodlanır; yeni kategoriler eksik kabul edilir.'),
    'lightgbm_extended': dict(name='Extended LightGBM', kind='boosting', package='lightgbm',
        summary='Aynı LightGBM yöntemini genişletilmiş bir özellik kümesiyle kullanır.',
        method='Eğitim mantığı LightGBM ile aynıdır; fark ek özelliklerdedir. IEEE-CIS için V ve kimlik alanları, PAYSim için davranış/grafik bağlamı, Elliptic için yayımlanan komşuluk alanları eklenir. Ek alanlar daha yüksek sonuç garantilemez.',
        features='PAYSim: temel + davranış + grafik. IEEE-CIS: temel + V1–V339 + mevcut identity alanları + geçmiş/tutar/zaman türevleri. Elliptic: 165 anonim alan + bağlantı sayıları. Yayımlanmış anonim toplulaştırmaların zaman semantiği kesin değildir.'),
    'graphsage': dict(name='GraphSAGE', kind='gnn', package='torch',
        summary='Komşu düğüm temsillerini ortalayarak grafik üzerinde öğrenir.',
        method='İki mesajlaşma katmanı ve sınıflandırıcı kullanılır. PAYSim/IEEE-CIS işlemleri bağlantı olarak, Elliptic işlemleri düğüm olarak sınıflandırılır. İlk ikisinde kesin geçmiş komşuluk örneklenir; Elliptic bağımsız aynı-adım grafikleriyle çalışır. En iyi epoch doğrulama AP, eşik doğrulama F1 ile seçilir.',
        features='PAYSim: gerçek hesap bağlantıları. IEEE-CIS: kart–cihaz/e-posta vekil bağlantıları. Elliptic: Bitcoin akış bağlantıları ve 93 yerel özellik.'),
    'gcn': dict(name='GCN', kind='gnn', package='torch',
        summary='Dereceye göre normalize edilen komşuluk mesajlarını birleştirir.',
        method='GraphSAGE ile aynı veri/split/eşik düzeninde iki GCNConv katmanı kullanır. PAYSim/IEEE-CIS örneklenmiş zamansal alt grafik, Elliptic aynı-adım tam grafik kullanır. Örneklenmiş GCN, tam-grafik GCN normalizasyonuna bir yaklaşımdır.',
        features='GraphSAGE ile aynı dataset adaptörleri; komşuluk birleştirme işlemi GCN normalizasyonudur.'),
    'gat': dict(name='GAT', kind='gnn', package='torch',
        summary='Komşuların katkısını öğrenilen dikkat ağırlıklarıyla belirler.',
        method='GraphSAGE ile aynı veri/split/eşik düzeninde iki tek-başlıklı GATConv katmanı kullanır. Dikkat ağırlığı bir işlemin fraud nedenini tek başına açıklamaz.',
        features='GraphSAGE ile aynı dataset adaptörleri; ortalama yerine öğrenilen dikkat kullanılır.'),
    'risk_rules': dict(name='Ortak Referans Risk Algoritması', kind='rules', package='sklearn',
        summary='Eğitim referansına göre kanıt puanlarını birleştiren denetimli yöntem.',
        method='Eğitim etiketlerini ve özellik dağılımlarını kullanarak kanıt aralıkları oluşturur; katkılar ortak risk skoruna çevrilir. Eşik doğrulamada otomatik seçilir. Sabit kurallı, eğitimsiz algoritmayla karıştırılmamalıdır.',
        features='Dataset adaptörünün sayısal alanları; PAYSim bakiye hariç seçeneğinde bakiye referansı çıkarılır. Elliptic 93 yerel alan kullanır.'),
    'fixed_rules': dict(name='Sabit Kurallı Risk Algoritması', kind='fixed', package='sklearn',
        summary='Eğitim yapmadan, önceden belirlenmiş kurallarla risk puanı üretir.',
        method='Hiçbir etiket, dağılım veya referans öğrenilmez. İlişkili kurallardan yalnızca grup içi en yüksek katkı sayılır; sabit eşik %60’tır. Skor kalibre edilmiş olasılık değildir. Etiketler yalnızca tahmin dosyası yazıldıktan sonra değerlendirme için okunur. Mevcut V3 kuralları değiştirilmemiştir.',
        features='Adaptörün anlamı bilinen alanları. Bakiye hariç PAYSim’de bakiye kuralları devre dışıdır. Elliptic yalnızca grafik kanıtı sağlar: azami %35 puan, dolayısıyla sabit %60 eşikte alarm yok.'),
}

ALIASES = {'full':'xgboost', 'no_balance':'xgboost', 'behavioral':'behavioral_xgboost', 'graph':'graph_xgboost'}
for prefix in ('paysim_', 'ieee_', 'elliptic_'):
    for suffix in ('logistic','forest','catboost','lightgbm','lightgbm_extended','xgboost','graphsage','gcn','gat'):
        ALIASES[prefix+suffix] = suffix
ALIASES.update(ieee_behavioral='behavioral_xgboost', ieee_graph='graph_xgboost', elliptic_graph_xgboost='graph_xgboost')


def normalize_record(record):
    item = dict(record)
    old = item['model']
    if not item.get('catalog_version'):
        item['artifact_model'] = old
        item['original_model_name'] = item.get('model_name', old)
        item['model'] = ALIASES.get(old, old)
        if item.get('dataset') == 'paysim' and old in ('no_balance','behavioral','graph','graphsage'):
            item['dataset'] = 'paysim_no_balance'
    item['model_name'] = MODELS.get(item['model'], {}).get('name', item.get('model_name', old))
    return item


def dataset_list(root=ROOT):
    result = []
    for key, spec in DATASETS.items():
        files = (['datasets/paysim/fraud_data.csv'] if spec['source']=='paysim' else
                 ['datasets/ieee_cis/train_transaction.csv'] if key=='ieee_cis' else
                 ['datasets/eliptic/'+n for n in ('elliptic_txs_features.csv','elliptic_txs_classes.csv','elliptic_txs_edgelist.csv')])
        result.append(dict(id=key, **spec, ready=all((Path(root)/p).is_file() for p in files)))
    return result


def model_list():
    return [dict(id=key, **value, datasets=list(DATASETS)) for key,value in MODELS.items()]
