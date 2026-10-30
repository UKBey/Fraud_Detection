"""Complete, honest field dictionaries, including anonymous source columns."""
import csv
from pathlib import Path
from catalog import DATASETS, MODELS

PAY_FIELDS = {
 'step':('Zaman','Simülasyondaki saat adımı. Zaman bölmesi ve kesin geçmiş özellikleri için kullanılır.'),
 'type':('Kategori','CASH_IN, CASH_OUT, DEBIT, PAYMENT veya TRANSFER işlem türü.'),
 'amount':('İşlem','Simülasyon para birimiyle işlem tutarı; gerçek bir döviz kuru varsayılmaz.'),
 'nameOrig':('Kimlik','Gönderici hesap kimliği. Ham değer sınıflandırıcıya verilmez; geçmiş ve grafik eşleştirmesinde kullanılır.'),
 'nameDest':('Kimlik','Alıcı hesap/merchant kimliği. Ham değer sınıflandırıcıya verilmez; geçmiş ve grafik için kullanılır.'),
 'oldbalanceOrg':('Bakiye','Göndericinin işlem öncesi bakiyesi. Yalnızca bakiye dahil seçeneğinde.'),
 'newbalanceOrig':('Bakiye','Göndericinin işlem sonrası bakiyesi. Gerçek zamanlı ön-onay bilgisi değildir.'),
 'oldbalanceDest':('Bakiye','Alıcının işlem öncesi bakiyesi. Merchant ve sıfır yer tutucu değerleri eksiksiz gözlem sayılmaz.'),
 'newbalanceDest':('Bakiye','Alıcının işlem sonrası bakiyesi. Bakiye hariç seçeneğinde tamamen dışlanır.'),
 'isFraud':('Hedef','1 fraud, 0 meşru işlem. Özellik değildir. Sabit kurallı modelde yalnızca tahmin sonrası değerlendirmede okunur.'),
 'isFlaggedFraud':('Dışlanan','Kaynak sistemin önceden işaretleme alanı; fraud tespitini hazır sinyalden kopyalamamak için tüm modellerde dışlanır.'),
}


def field(name,dataset):
    if dataset.startswith('paysim'):
        group,description = PAY_FIELDS.get(name,('Diğer','Kaynakta bulunan ek alan; varsayılan model girdisi değildir.'))
        role = 'hedef' if name=='isFraud' else 'kimlik / ilişki' if name in ('nameOrig','nameDest') else 'dışlanan' if name=='isFlaggedFraud' or (dataset=='paysim_no_balance' and group=='Bakiye') else 'girdi'
        return group,description,role
    if dataset=='ieee_cis':
        exact = {
          'TransactionID':('Kimlik','İşlem anahtarı; identity birleştirmesi ve izlenebilirlik için kullanılır. Model girdisi değildir.','kimlik'),
          'isFraud':('Hedef','Etiketli yarışma kayıtlarında 1 fraud, 0 meşru. Özellik olarak kullanılmaz.','hedef'),
          'TransactionDT':('Zaman','Referans başlangıca göre geçen saniye. Gerçek takvim tarihi değildir; zaman bölmesi için kullanılır.','zaman / girdi'),
          'TransactionAmt':('İşlem','İşlem tutarı. Tutarın gerçek ekonomik anlamı dataset bağlamıyla sınırlıdır.','girdi'),
          'ProductCD':('Kategori','Anonimleştirilmiş ürün kodu; etiket adlarından ürün anlamı çıkarılmaz.','girdi'),
          'P_emaildomain':('İletişim','Purchaser e-posta alan adı; kişi veya hesap kimliği değildir.','girdi'),
          'R_emaildomain':('İletişim','Recipient e-posta alan adı; farklı alan adları tek başına fraud kanıtı değildir.','girdi'),
          'DeviceType':('Kimlik eki','Kaynak cihaz türü; Extended LightGBM girdisi.','genişletilmiş girdi'),
          'DeviceInfo':('Kimlik eki','Kaynak cihaz bilgisi; genişletilmiş modelde girdi, ilişkisel modellerde cihaz vekili. Benzersiz kişi kimliği değildir.','genişletilmiş / ilişki'),
        }
        if name in exact:
            return exact[name]
        if name.startswith('card'):
            return 'Kart','Anonimleştirilmiş kart niteliği. Alanın özel anlamı yayımlanmamışsa banka/kişi anlamı atanmaz. Kart vekil anahtarında da kullanılabilir.','girdi'
        if name.startswith('addr'):
            return 'Adres','Anonim adres kodu; ham sayı bir fiziksel mesafe olarak yorumlanmaz.','girdi'
        if name.startswith('dist'):
            return 'Mesafe','Kaynakta sağlanan mesafe niteliği; ölçüm türünün özel anlamı açıklanmamıştır.','girdi'
        if name.startswith('id_'):
            return 'Kimlik eki','Anonim kimlik/cihaz niteliği. Alan bazında gerçek anlam bilinmiyor; Extended LightGBM kullanır.','genişletilmiş girdi'
        if name[:1] in ('C','D','M','V') and name[1:].isdigit():
            group = {'C':'Sayım','D':'Zaman farkı','M':'Eşleşme','V':'Vesta türevi'}[name[0]]
            description = {'C':'Anonim sayım özelliği; neyin sayıldığı alan bazında açıklanmamıştır.',
                           'D':'Anonim süre/zaman farkı özelliği; belirli bir olayın yaşı olduğu varsayılmaz.',
                           'M':'Kaynağın eşleşme kategorisi. T/F ve M4 gibi kategoriler aynı anlamda değildir; alan bazında fraud kuralı olarak doğrulanmamıştır.',
                           'V':'Vesta tarafından sağlanan anonim mühendislik özelliği. Özel anlamı bilinmiyor; yalnızca Extended LightGBM kullanır.'}[name[0]]
            return group,description,'genişletilmiş girdi' if name[0]=='V' else 'girdi'
        return 'Diğer','Kaynakta bulunan ek alan; gerçek anlamı belgelenmemiştir.','diğer'
    if name=='txId':
        return 'Kimlik','Bitcoin işleminin dataset içi düğüm kimliği. Girdi olarak sayısal risk anlamı yoktur.','kimlik'
    if name=='step':
        return 'Zaman','1–49 zaman dilimi. Bağlantılar aynı adım içinde kalır; eğitim/test dönemini tanımlar.','zaman bölmesi'
    if name=='class':
        return 'Hedef','1 illicit (pozitif), 2 licit (negatif), unknown bilinmeyen. Unknown hiçbir zaman meşru etikete çevrilmez.','hedef'
    if name in ('txId1','txId2'):
        return 'Bağlantı','Yönlü Bitcoin akış bağlantısının kaynak/hedef işlem kimliği.','grafik'
    index = int(name.split('_')[-1])
    return ('Yerel anonim' if index<=93 else 'Komşuluk anonim',
            'Yayımlanan sayısal özellik; özgün alan adı ve birimi açıklanmamıştır. '+
            ('Yerel 93 özellik kümesinde. Yerel adı, tüm alt özelliklerin kesin geçmişte üretildiğini garanti etmez.' if index<=93 else 'Yayımlanmış 72 komşuluk toplulaştırmasından biri; Extended LightGBM kullanır. Toplulaştırmanın zaman semantiği kesin değildir.'),
            'girdi' if index<=93 else 'genişletilmiş girdi')


def documentation(root,dataset):
    root = Path(root)
    spec = DATASETS[dataset]
    sources = (['datasets/paysim/fraud_data.csv'] if dataset.startswith('paysim') else
               ['datasets/ieee_cis/train_transaction.csv','datasets/ieee_cis/train_identity.csv'] if dataset=='ieee_cis' else
               ['datasets/eliptic/elliptic_txs_features.csv','datasets/eliptic/elliptic_txs_classes.csv','datasets/eliptic/elliptic_txs_edgelist.csv'])
    fields,files = [],[]
    for source in sources:
        path = root/source
        files.append(dict(path=source,present=path.is_file()))
        if not path.is_file():
            continue
        with path.open(encoding='utf-8-sig',newline='') as stream:
            first = next(csv.reader(stream),[])
        names = ['txId','step',*[f'feature_{i}' for i in range(1,len(first)-1)]] if source.endswith('elliptic_txs_features.csv') else first
        for name in names:
            group,description,role = field(name,dataset)
            fields.append(dict(name=name,group=group,description=description,role=role,source=path.name))
    notes = [spec['description'],
             'Tüm denetimli modeller yalnızca eğitim bölmesinde öğrenir. Karar eşiği doğrulama F1 ile seçilir; testte yeniden ayarlanmaz.',
             'Sabit kurallı algoritma eğitim yapmaz ve etiketleri tahmin sırasında okumaz. Diğer risk algoritması eğitim etiketlerini kullanır.']
    if dataset.startswith('paysim'):
        notes += ['Bakiye dahil/hariç seçenekleri fiziksel CSV kopyaları değil, aynı veri üzerindeki iki girdi sözleşmesidir. Karşılaştırmada satırlar ve zaman bölmeleri aynıdır.',
                  'Bölme farklı step değerleri üzerinden %70/%15/%15 yapılır; bu oranlar satır sayılarının oranı olmak zorunda değildir. Geç adımlardaki sınıf oranı tüm dataset oranından farklıdır.',
                  'Mevcut V3 sabit kurallı model bakiye hariç PAYSim’de yüksek puan üretecek kanıt bulamaz ve fraud alarmı üretmez. Bu durum başarı olarak yorumlanmamalıdır.']
    elif dataset=='ieee_cis':
        notes += ['Kaggle test dosyasının etiketleri yayımlanmadığından buradaki test, train_transaction.csv içinden ayrılan iç holdout’tur.',
                  'Identity kaydı her işlem için bulunmaz. Eksik kayıt fraud etiketi değildir. Anonim V/C/D/M alanları için özgül anlamlar uydurulmaz.']
    else:
        notes += ['Davranış uyarlaması, komşuların 93 yerel alanının ortalamasıdır. PAYSim’deki geçmiş hesap davranışıyla aynı veri semantiğine sahip değildir.',
                  'Grafik değerlendirmesi çevrimdışıdır: aynı adımın etiketsiz düğümleri ve bağlantıları kullanılır. Gerçek zamanlı ön-onay iddiası yoktur.',
                  'V3 sabit kurallar yalnızca grafik sinyali bulur; azami puan %35 olduğundan sabit %60 eşikte alarm üretmez.']
    return dict(id=dataset,name=spec['name'],description=spec['description'],fields=fields,files=files,notes=notes,
                models=[dict(id=k,name=m['name'],features=m['features'],method=m['method']) for k,m in MODELS.items()])
