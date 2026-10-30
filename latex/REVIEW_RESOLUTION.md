# Rapor incelemelerinin doğrulanması ve çözümü

29 Ekim 2026. TP: doğrulanan rapor eksikliği veya hata. FP: kod/kayıtlarla
çelişen iddia. Öneriler, gözlemler ve kanıtlanmamış nedenler ayrıca ayrılmıştır.
Mevcut deney kayıtları değiştirilmedi; rapor ve rapora ait yardımcılar güncellendi.

## İnceleme 1

| Bulgu | Sonuç | Yapılan işlem / kanıt |
|---|---|---|
| 1. Bakiye kullanan modellerin genellenmesi | **TP** | Post-transaction bakiye kullananlar açıkça Full XGBoost, CatBoost, LightGBM, Random Forest ve logistic regression olarak listelendi. No-balance, Behavioral, Behavioral + Graph ve PAYSim GraphSAGE tüm bakiye alanlarını dışlıyor. Common v2 yalnızca önceki gönderici bakiyesini kullanıyor. `model_protocols.tex` ve özellik metadata dosyaları temel alındı. |
| 2. `clip(z,-20,20)` gereksiz | **TP, zararsız fazlalık** | Kodla denklem uyumu korundu; ağırlıklı ortalama nedeniyle `z ∈ [-5,5]`, skorun yaklaşık `[0.00669,0.99331]` aralığında olduğu ve dış clip'in mevcut sınırlarla etkisiz kaldığı açıklandı. Algoritma kodu veya eski modeller değiştirilmedi. |
| 3. “normal training values” belirsiz | **TP** | “legitimate (class y=0)” olarak değiştirildi; Gauss dağılımı varsayılmadığı belirtildi. |
| 4. Hazır PAYSim split izlenimi | **TP** | Bölmenin proje tarafından `step` alanında tanımlandığı yazıldı. |
| 5. Türkçe karakterler | **Kısmen TP** | Önceki PDF görsel olarak doğruydu, ancak çıkarımda `Ş` ve `ğ` ayrık aksanlara dönüşüyordu. **T1 yok iddiası FP:** T1 zaten vardı. XeLaTeX/Tectonic yolunda Unicode OpenType fonta geçildi; pdfLaTeX uyumluluğu için T1 dalı korundu. Son PDF'te üç adın da Unicode metin çıkarımı doğrulandı. |

## İnceleme 2: ciddi bulgular

| Bulgu | Sonuç | Yapılan işlem / kanıt |
|---|---|---|
| 1. Baseline eşik politikası yazılmamış | **TP** | Politika tablosu ve her sonuç tablosuna kayıtlı sayısal eşikler eklendi. |
| 1. Baseline'lar 0.5 kullanmış; v2 eşik avantajıyla kazanıyor | **FP** | Tüm raporlanan baseline'lar validasyon F1 ile seçilmiş dondurulmuş eşik kullanıyor. Örnekler: PAYSim Full 0.953249, No-balance 0.608064, LightGBM 1.0; Elliptic pre RF 0.623948, v2 0.584496. `train_xgboost_baseline.py`, `train_xgboost_no_balance_baseline.py`, `train_paysim_models.py`, `train_elliptic.py`, ilgili değerlendirme kodları ve kaydedilmiş metrikler tutarlı. Uç recall değerleri sabit eşik kanıtı değil. Diğer özellik/bütçe farkları hâlâ karşılaştırmayı sınırlar. |
| 2. PAYSim LightGBM doygun/bozuk konfigürasyon | **TP** | İlk iterasyon seçilmiş, train sınıf ağırlığı 1051.07, testte dört farklı skor ve tam 1.0 olan 3.765 skor doğrulandı. F1/AP yeniden hesaplanıp kayıtla karşılaştırıldı. Başarısız konfigürasyon raporda açıklandı; tarihsel sonuç silinmedi veya başka bir sonuçla değiştirilmedi. |
| 2. Sorunun kesin nedeni aşırı sınıf ağırlığı | **Kanıtlanmamış neden** | Büyük ağırlık ve çok büyük yaprak çıktıları kayıtlı. Ancak ağırlık/başlangıç ayarlarını tek tek değiştiren deney yapılmadan tek neden ilan edilmedi. |
| 2. PAYSim RF precision/AP kopyalama hatası | **FP** | Tahminlerden bağımsız yeniden hesaplama: precision %96.46017699, AP %96.45817906. İki ondalıkta ikisi de %96.46. Testte 9.076 farklı skor var. |
| 3. Model adları/özellikler/dengeleme tanımlanmamış | **TP** | PAYSim, IEEE-CIS ve iki Elliptic ayarı için model gruplarını, girdileri, sınıf ağırlıklarını ve eşik politikasını veren tablo eklendi. “Approved features” kaldırıldı; “training center” dashboard eğitim formu olarak açıklandı. |
| 4. Elliptic baseline girdileri belirsiz | **TP** | RF ve diğer tabular modeller ile common v2 aynı 93 yerel sayısal alanı kullanıyor. Graph + XGBoost bunlara iki derece alanı ekliyor; GNN'ler 93 alan ve snapshot topolojisini kullanıyor. |
| 4. RF 165 sayısal alanın hepsini kullanıyor olabilir | **FP** | Kayıtlı `elliptic_config.json` dosyaları ve `train_elliptic.py` bunu dışlıyor. 72 hazır aggregate alan ve step predictor olarak kullanılmıyor. |
| 5. No-skill AP referansı eksik | **TP** | Her sonuç tablosunun başlığına test pozitif oranı eklendi: PAYSim %1.40, IEEE-CIS %3.48, Elliptic pre %9.16, stres %2.53. |
| 5. Stres v2'nin rastgeleden istatistiksel olarak kötü olduğu | **Bu biçimde kanıtlanmış değil** | Gözlenen AP %2.18 ve %2.53 referansının altında. Bu açıkça yazıldı; tek gözlemden istatistiksel bir rastgelelik karşılaştırması çıkarılmadı. Sabit skorun AP'si prevalanstır; sonlu rastgele sıralamalar aynı AP'yi her defasında vermek zorunda değildir. |

## İnceleme 2: orta önemdeki bulgular

| Bulgu | Sonuç | Yapılan işlem / sınır |
|---|---|---|
| 6. Naive Bayes/WoE bağlantısı | **TP, literatür bağlamı eksik** | Mitchell'in Naive Bayes metni ve SAS'ın WoE açıklaması eklendi. Yöntem WoE-benzeri kanıt skoru olarak konumlandı. Standart Naive Bayes ile aynı olmadığı; class prior, toplama/ortalama, kırpma ve ağırlık farkları anlatıldı. |
| 7. “Normal” belirsizliği | **TP, inceleme 1 ile aynı** | Legitimate/class 0 olarak düzeltildi. |
| 8. Küçük F1 farkında belirsizlik raporlanmamış | **TP** | Aynı işlem ID'leriyle eşleşen v2/RF tahminlerine 5.000 tekrarlı eşlenik zaman-adımı cluster bootstrap uygulandı. v2 F1 aralığı %79.49–90.45, RF %77.25–89.40; eşlenik fark +0.08–4.30 yüzde puanı. Sekiz cluster ile sınırlı, modele/eşiğe koşullu ve zaman-adımları arası değiştirilebilirlik varsayımına bağlı olduğu yazıldı. |
| 8. Bootstrap “single runs” sorununu tamamen kapatır | **FP** | Test seti bootstrap'ı eğitim tohumu değişkenliğini, geliştirme sırasında test sonuçlarına bakılmasını veya gelecek dönem performansını ölçmez. Bu sınırlar korunuyor. |
| 9. Aynı PAYSim özellikleriyle XGBoost kontrolü | **Uygulanabilir deney önerisi; yapıldı** | Common adapter'ın aynı yedi sütunu ve aynı bölmeleri kullanıldı. Tek önceden belirlenmiş konfigürasyon: depth 6, learning rate 0.05, seed 42, en çok 300 round, validation early stopping 50, validation-F1 eşiği. XGBoost F1 %81.80, AP %94.55, FP 47/FN 353; v2 F1 %57.13, AP %35.57. Özellik farkı tek başına açıklama değil. Bütçe eşitliği ve çoklu seed iddia edilmedi. Sonuç rapora özel; dashboard model kayıtlarına karıştırılmadı. |
| 10. Train/validation pozitifleri eksik | **TP** | Sayım tablosu tüm bölmelerin pozitif sayılarını içeriyor. PAYSim genel %0.129 ve test %1.40 farkı, son adımlardaki meşru işlem hacmi düşüşüyle birlikte açıklandı. |

## Biçim ve tamamlayıcı öneriler

- **TP:** Önsözde danışman unvanı eklendi; Bölüm 3 “Motivation and Requirements” oldu.
- Yüzde/0–1 sunumu kendi başına matematiksel çelişki değildi; okunabilirlik
  için tüm performans ölçümleri metinde ve tablolarda yüzdeye çevrildi.
  Eşikler ve algoritma skor aralıkları doğal 0–1 ölçeğinde bırakıldı.
- ROC-AUC'nin kaydedilip raporda gösterilmemesi veri hatası değildi. Raporun
  kapsamını daraltmak için ilgili kayıt cümlesi kaldırıldı; artefaktlar korunuyor.
- İlgili çalışmaların sentezinin zayıf olduğu **TP**: PAYSim, IEEE-CIS ve
  Elliptic üzerine önceki çalışmaları ele alan paragraf eklendi. “Sekiz
  kaynağın hepsi veri seti/kütüphane” iddiası **FP**: Weber çalışması deneysel
  model karşılaştırması, Saito–Rehmsmeier ise değerlendirme araştırmasıydı.
- Dashboard ekran görüntüsü bir doğruluk hatası değil, sunum önerisi.
  Bu turda eklenmedi: tarayıcı otomasyon bağlantısı kullanılamıyordu.
  Canlı uygulama görülmeden temsili veya uydurma ekran görüntüsü üretilmedi.

## Tekrarlanabilir kanıtlar

- `generated/results_snapshot.json`: mevcut deney kimlikleri, metrikler ve yollar.
- `generated/review_diagnostics.json`: şüpheli skorların yeniden hesabı ve bootstrap.
- `generated/controlled_paysim.json`: yeni özellik kontrollü deneyin parametreleri ve sonuçları.
- `audit_report_results.py`: kayıtlı tahminlerden denetim ve belirsizlik hesabı;
  işlem ID/etiket eşleşmesi, metrikler ve örnek bootstrap hesabı assertion ile kontrol edilir.
- `run_feature_control.py`: aynı mevcut adapter'ı kullanan ek deney;
  hiçbir mevcut dataset/model/deney dosyasını üzerine yazmaz.

Yeni iddialar, metrikler ve tablo/şekiller güncel PDF içinde kontrol edildi.
Başarısız LightGBM konfigürasyonunu düzeltmek için yeni hiperparametre taraması
ve modellerin eğitim seed'lerini tekrarlama bu rapor düzeltmesinin dışında bırakıldı.
