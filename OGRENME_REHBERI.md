# Makine Öğrenmesi Öğrenme Rehberi

Bu belge, makine öğrenmesini ilk kez gören bir öğrenci için hazırlanmıştır. Kod açıklamaları proje içindeki güncel `train.py` ve `analysis.py` dosyalarını izler.

## 1. Makine öğrenmesi ve sınıflandırma

Makine öğrenmesi, bilgisayarın örneklerden örüntü öğrenip yeni örnekler için tahmin üretmesidir. Bir öğrencinin örnek soruların çözümlerini inceleyerek benzer soruları öğrenmesi gibi, algoritma da özelliklerle cevaplar arasındaki örnek ilişkileri inceler.

Sınıflandırma, tahmin edilen cevabın bir kategori olduğu görevdir. Bu projede cevap `Yes` veya `No` olur. Bu iki sınıflı (ikili) sınıflandırmadır. `Yes` pozitif sınıf ve 1, `No` negatif sınıf ve 0 olarak kodlanmıştır. Bu adlandırma yalnızca hesaplamayı kolaylaştırır; tek başına tanı anlamına gelmez.

## 2. Bağımlı ve bağımsız değişkenler

Bağımlı değişken, modelin tahmin etmeye çalıştığı sonuçtur: `Heart Disease Status`. Bağımsız değişkenler tahminde kullanılan girdilerdir: yaş, kan basıncı, egzersiz alışkanlığı gibi diğer sütunlar. Hedefi girdiler içinde bırakmak, modelin cevabı kopyalamasına izin verir ve buna hedef sızıntısı denir.

## 3. Eğitim, test ve çapraz doğrulama

Eğitim verisi modelin örneklerden öğrenmesi için kullanılır. Test verisi öğrenme tamamlandıktan sonra performansın tahmini için ayrılır. `train_test_split` veriyi stratified biçimde %80 eğitim ve %20 test yapar. Stratified, Yes/No oranını her parçada korur. `random_state=42` aynı rastgele ayırımı tekrarlamayı sağlar.

5-Fold CV eğitim bölümünü beş parçaya ayırır. Her turda dört parça öğrenme, kalan parça doğrulama için kullanılır. Bu projede her eğitim satırı için üretilen OOF olasılık, o satırın doğrulama parçasında kaldığı modelden gelir. Model ayarları sabit bırakılmıştır; CV yeni parametre aramak için değil, eğitim performansını raporlamak için kullanılır.

Önemli sınırlama: aynı test bölümü önceki EBM projesinde daha önce görülmüştür. Bu sebeple bu projedeki test metrikleri bağımsız, kör bir final değerlendirmesi değildir. Test sonuçlarından eşik seçilmemiştir.

## 4. Sınıf dengesizliği ve referanslar

Bir sınıftaki örnek sayısı diğerinden belirgin biçimde fazlaysa sınıf dengesizliği vardır. Kaynak veride No=8.000, Yes=2.000; eğitim parçasında No=6.400, Yes=1.600 bulunur. Herkese No diyen model %80 Accuracy alabilir ama hiçbir Yes vakasını bulmaz. Herkese Yes diyen model de Recall=1 alır ama No vakalarının tamamında hata yapar. Bu nedenle Accuracy tek başına yeterli değildir.

## 5. Ensemble, Undersampling, AdaBoost ve EasyEnsemble

Ensemble Learning birden fazla modelin çıktısını birleştirir; bir komite gibi düşünülebilir. Random Undersampling çoğunluk sınıfındaki örneklerin bir kısmını rastgele azaltır. Bu, azınlık sınıfının öğrenmede duyulmasına yardımcı olur; ancak azaltılan örneklerde bilgi kaybı olabilir.

AdaBoost küçük/zayıf modelleri sırayla eğitir. Her turda önceki turda yanlış sınıflandırılan örneklere daha fazla ağırlık verir. EasyEnsembleClassifier çoğunluk sınıfından birden fazla dengeli alt küme kurar, her alt kümede bir AdaBoost topluluğu eğitir ve toplulukların tahminini birleştirir. Böylece farklı çoğunluk örnekleri kullanılabilir. Bu projede harici örnekleme yapılmaz; EasyEnsemble kendi dengeleme mekanizmasını kullanır.

## 6. Parametreler

- `n_estimators=10`: EasyEnsemble içindeki AdaBoost alt topluluklarının sayısıdır.
- `sampling_strategy="auto"`: her alt grupta çoğunluk sınıfını varsayılan dengeli orana indirir.
- `replacement=False`: undersampling sırasında bir çoğunluk örneğinin aynı alt grupta tekrar seçilmesini engeller.
- `random_state=42`: rastgele seçimleri tekrar üretilebilir yapar.
- `n_jobs=-1`: uygun işlemcileri paralel kullanır.
- Karar eşiği 0,50: olasılık 0,50 veya daha büyükse Yes tahmini üretir.
- Karar eşiği 0,32: önceki eğitim OOF tahminlerinden seçilmiş eşiktir. Bu projede korunmuştur; yeni eşik araması yapılmamıştır.
- `model_params`: Python sözlüğü; modelin ayar adlarını ve değerlerini birlikte saklar.

## 7. Ön işleme ve veri sorunları

CSV okunurken `keep_default_na=False, na_values=[""]` ayarı yalnızca boş hücreleri eksik değer sayar. Böylece `Alcohol Consumption` içindeki `None` yazısı kategori olarak korunur. Gerçek eksik sayısı 500 hücre, Alcohol Consumption sütunundaki gerçek boş sayısı 32; literal `None` kategorisi 2.554 satırdır.

Sayısal eksikler medyanla, kategorik eksikler en sık kategori ile doldurulur. One-Hot Encoding her kategori için 0/1 gösterge sütunları oluşturur. Dönüştürücüler Pipeline içindedir; her CV eğitim katı kendi medyan/mod ve kategori bilgisini yalnızca eğitim satırlarından öğrenir. Bu, doğrulama satırlarının dönüşüme bilgi sızdırmasını önler.

## 8. Metriklerin formülleri

Confusion Matrix'te Yes pozitif sınıftır:

| Gerçek / Tahmin | No | Yes |
|---|---:|---:|
| No | TN (doğru negatif) | FP (yanlış pozitif) |
| Yes | FN (yanlış negatif) | TP (doğru pozitif) |

- **Accuracy** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP). Yes tahminlerinin ne kadarı doğru?
- **Recall** = TP / (TP + FN). Gerçek Yes örneklerinin ne kadarı bulundu?
- **F1 Score** = 2 × Precision × Recall / (Precision + Recall). Precision ile Recall'un harmonik ortalamasıdır.
- **Balanced Accuracy** = (Yes Recall + No Recall) / 2. İki sınıfın başarısını eşit ağırlıkla ortalar.
- **ROC-AUC**: farklı eşiklerde True Positive Rate ile False Positive Rate ilişkisini özetler. 0,5 rastgele sıralama civarıdır.
- **Average Precision**: Precision-Recall eğrisindeki sıralama performansını özetler. Pozitif sınıf seyrek olduğunda bilgilendiricidir.

ROC-AUC ve Average Precision olasılık skorlarıyla hesaplandığından karar eşiği değişince değişmez. Accuracy, Precision, Recall, F1 ve Balanced Accuracy eşik değişince değişebilir.

## 9. Sonuçların ve analizlerin yorumu

0,50 eşiği testte Accuracy=0,4930, Precision=0,1842, Recall=0,4475, F1=0,2609, ROC-AUC=0,4743 ve Balanced Accuracy=0,4759 verdi. Korunan 0,32 eşiğinde Accuracy=0,2000, Precision=0,2000, Recall=1,0000, F1=0,3333 ve Balanced Accuracy=0,5000 oldu; model herkese Yes dedi. Bu F1, herkese Yes diyen referansın F1'ıyla aynıdır. Eşik farklılığı modelin sıralama gücünü değiştirmedi.

Feature ilişkisi analizinde sayısal özelliklerle hedef arasındaki Spearman ilişkileri; kategorik özellikler için kategori bazında Yes oranları hesaplanır. Mutual Information bir özelliğin hedef hakkında ne kadar bilgi taşıdığını yaklaşık ölçer; nedensellik kanıtı değildir. Sayısal özellik korelasyonu iki sayısal sütunun birlikte değişimini ölçer.

Etiket permütasyonu, eğitim etiketlerini 10 kez rastgele karıştırır ve her karıştırmada stratified 5-Fold CV uygular. Gerçek etiket OOF AP=0,2011; karıştırılmış ortalama AP=0,2025 (SS=0,0049), ROC-AUC ortalaması=0,5033 (SS=0,0087). Gerçek AP karıştırılmış ortalamadan yüksek değildir. Bu, bu model ve örneklerde öğrenilebilir sinyal zayıf olabilir fikrini destekler; verinin kesinlikle rastgele üretildiğini kanıtlamaz.

Grafikler: Confusion Matrix 0,32 eşiğinin hata sayılarını; Class Distribution sınıf adetlerini; Model Performance farklı eşiklerin F1'ını; ROC ve Precision-Recall eğrileri eşik boyunca modelin sıralamasını gösterir. Correlation Heatmap sayısal özellik çiftlerini, Mutual Information çubuk grafiği en bilgilendirici ilk özellikleri, Label Permutation Comparison ise gerçek skor ile rastgele etiket skorlarını karşılaştırır. Korelasyon grafiği hedefle nedensel bağ göstermez.

## 10. Kullanılan kütüphaneler

- `pandas`: CSV ve tablo işlemleri.
- `numpy`: diziler, sayısal hesaplar ve eşik tahminleri.
- `scikit-learn`: ayırma, CV, ön işleme, metrikler ve grafik yardımcıları.
- `imbalanced-learn`: `EasyEnsembleClassifier` ve uyumlu Pipeline.
- `matplotlib`: grafik üretimi.
- `scipy`: Spearman korelasyonu.
- `json`, `pathlib`, `time`: sonuçları yazma, dosya yolu ve süre ölçümü (Python standart kütüphanesi).

## 11. `train.py` açıklaması

Aşağıdaki aralıklar bu rehber güncellendiği sıradaki dosya satırlarına göredir. Boş satırlar yalnızca okunabilirlik içindir.

- **1–4:** Betik açıklaması ve dosya yolu, JSON, süre modüllerinin içe aktarımı.
- **6–20:** Matplotlib ekransız `Agg` arka ucuna ayarlanır; grafik, dizi, tablo, EasyEnsemble, pipeline, ön işleme, metrik, CV ve kodlama araçları alınır.
- **22–28:** Proje/veri/sonuç yolları, hedef, Yes etiketi, seed ve 0,50/0,32 eşikleri tanımlanır.
- **31–32:** Metrik hesaplama işlevi ve girdileri (doğru etiketler, olasılıklar, karar eşiği) açıklanır.
- **33–40:** Eşikle sınıf tahmini yapılır; Accuracy, Precision, Recall, F1, ROC-AUC, AP ve Balanced Accuracy hesaplanır.
- **41–45:** Metrikler sözlüğe konur; metrikler ve tahmin dizisi döndürülür.
- **48–55:** `main` başlar; süre ölçülür, klasör hazırlanır, CSV okunur, hedef ayrılır ve stratified 80/20 split yapılır.
- **57–65:** Sayısal/kategorik sütunlar belirlenir; medyan, mod ve One-Hot Encoder dönüştürücüleri hazırlanır.
- **67–73:** Önceki `model_params` değerleri değişmeden kullanılır ve ön işleme model Pipeline'ına bağlanır. Grid search yoktur.
- **76–80:** Stratified 5-Fold CV OOF olasılıkları eğitim satırlarında hesaplanır; 0,50 ve 0,32 CV metrikleri ayrı tutulur.
- **82–88:** Model eğitim verisinin tamamında fit edilir; test olasılıkları alınır, iki eşik için tahmin ve test metrikleri oluşturulur.
- **90–100:** 0,32 sonuçları ayrı `accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `balanced_accuracy` değişkenlerine; sonra ana `metrics` sözlüğüne yazılır.
- **102–110:** Herkese No ve herkese Yes basit referans tahminlerinin metrikleri hesaplanır.
- **112–115:** EBM projesinin kayıtlı 5-Fold CV JSON'u okunur ve sınıf ağırlıklı sonuç seçilir; çalışma süresi alınır.
- **116–129:** Gerçek metrikler, iki eşik, model parametreleri, CV sonuçları, referanslar, veri denetimi ve test sınırlaması JSON yapısına eklenir.
- **130–135:** JSON kaydedilir, grafik işlevi çağrılır ve özet terminale yazılır.
- **138–142:** Test Confusion Matrix 0,32 eşiğiyle çizilir.
- **144–150:** İki eşik ve iki referansın F1 değerleri Model Performance grafiğine yazılır.
- **152–155:** Eğitim sınıf sayıları Class Distribution grafiğinde gösterilir.
- **157–162:** Test olasılıklarından ROC ve Precision-Recall eğrileri kaydedilir.
- **165–166:** Dosya doğrudan çalıştırıldığında `main()` başlatılır.

## 12. `analysis.py` açıklaması

- **1–4:** Betik amacı ve yol, JSON, süre modülleri.
- **6–19:** Grafik arka ucu, tablo/sayısal araçlar, EasyEnsemble pipeline'ı, Spearman, Mutual Information, imputasyon, metrik, CV ve encoder kütüphaneleri alınır.
- **21–26:** Veri ve sonuç yolları, hedef, seed ve etiket karıştırma tekrar sayısı (10) belirlenir.
- **29–42:** `build_model`, eğitim sütunlarını türüne göre ayırır; imputer/encoder ve aynı sabit EasyEnsemble ayarlarıyla pipeline döndürür.
- **45–54:** `main` süreyi başlatır, veriyi okur, hedefi Yes/No kodlar, aynı stratified ayrımdan sadece eğitim parçasını alır ve 5-Fold CV'yi hazırlar.
- **56–57:** Analiz öznitelik ve kategori sonuçları için boş listeler açar.
- **58–66:** Sayısal özelliklerde eksikler medyanla doldurulur, Mutual Information ve Spearman hedef ilişkisi hesaplanıp sonuç tablosuna eklenir.
- **67–79:** Kategorik eksiklere açıklayıcı etiket verilir; kategoriler MI için sayısallaştırılır, her kategori için Yes oranı ve satır adedi hesaplanır.
- **81–87:** Özellik ilişkisi, kategori oranı ve sayısal Pearson korelasyon tabloları CSV olarak yazılır.
- **89–98:** İlk 15 MI özelliği çubuk grafik, sayısal özellik korelasyonları heatmap olarak kaydedilir.
- **100–104:** Eğitim sınıf sayıları ve gerçek etiketlerin 5-Fold OOF AP/ROC-AUC skorları hesaplanır.
- **105–114:** On tekrarda eğitim etiketleri karıştırılır; her karıştırmada aynı beş fold CV tahmini, AP ve ROC-AUC hesaplanır.
- **115–122:** Permütasyon metrikleri CSV'ye kaydedilir ve gerçek AP ile 10 rastgele AP karşılaştırma grafiği oluşturulur.
- **124–138:** Eğitim kapsamı, oranlar, gerçek/karıştırılmış sonuçların ortalama ve standart sapması, MI sıralaması, korelasyon özeti, yorum ve süre rapor sözlüğüne konur.
- **139–144:** JSON raporu kaydedilir ve temel sonuçlar ekrana basılır.
- **147–148:** Dosya doğrudan çalıştırıldığında `main()` başlatılır.

## 13. Öğretmenin sorabileceği 50 soru ve cevap

1. **Makine öğrenmesi nedir?** Veriden örüntü öğrenip tahmin yapma yöntemidir.
2. **Bu proje neyi tahmin ediyor?** `Heart Disease Status` değerini.
3. **Bağımlı değişken hangisidir?** Heart Disease Status.
4. **Bağımsız değişken nedir?** Tahmin girdisi olan diğer veri sütunları.
5. **Sınıflandırma nedir?** Bir kategori veya sınıf tahmini yapmaktır.
6. **Pozitif sınıf ne?** Yes, kodu 1.
7. **Negatif sınıf ne?** No, kodu 0.
8. **Eğitim verisi ne işe yarar?** Modelin örnek ilişkileri öğrenmesine yarar.
9. **Test verisi ne işe yarar?** Öğrenme bittikten sonra performansı ölçer.
10. **Stratified ayırma neden kullanılır?** Sınıf oranlarının parçalarda korunması için.
11. **Seed 42'nin anlamı nedir?** Rastgele ayırma ve seçimleri tekrar edilebilir yapar.
12. **Sınıf dengesizliği nedir?** Sınıfların örnek sayılarının farklı olmasıdır.
13. **Veride çoğunluk sınıfı hangisi?** No: 8.000 örnek.
14. **Herkese No demek neden kötü olabilir?** Yes vakalarını hiç yakalayamaz.
15. **Accuracy formülü nedir?** (TP+TN)/toplam kayıt.
16. **Precision nedir?** Yes tahminlerinin doğru olma oranı.
17. **Recall nedir?** Gerçek Yes vakalarının bulunan oranı.
18. **F1 nasıl hesaplanır?** Precision ve Recall'un harmonik ortalaması.
19. **Balanced Accuracy nedir?** İki sınıfın Recall ortalaması.
20. **ROC-AUC neyi ölçer?** Skorların pozitifleri negatiflerden sıralayabilme gücünü.
21. **Average Precision nedir?** Precision-Recall eğrisi boyunca özet performans.
22. **Confusion Matrix ne gösterir?** TP, TN, FP ve FN sayılarını.
23. **False Positive ne demektir?** Gerçek No'ya Yes demek.
24. **False Negative ne demektir?** Gerçek Yes'e No demek.
25. **Ensemble Learning nedir?** Birden fazla model çıktısını birleştirmektir.
26. **Random Undersampling nedir?** Çoğunluk sınıfındaki bazı örnekleri azaltmaktır.
27. **Undersampling'in riski nedir?** Atılan örneklerde bilgi kaybı olabilir.
28. **AdaBoost nasıl çalışır?** Ardışık modelleri önceki hatalara odaklayarak eğitir.
29. **EasyEnsemble nasıl denge kurar?** Farklı dengeli alt grupları ayrı topluluklarla öğrenir.
30. **Dış örnekleme uygulandı mı?** Hayır, EasyEnsemble kendi dengelemesini uygular.
31. **n_estimators ne demek?** Dengeli alt topluluk sayısı.
32. **sampling_strategy neyi ayarlar?** Alt örneklemedeki sınıf oranını.
33. **replacement=False ne demektir?** Aynı alt kümede çoğunluk örneğini tekrar seçmemektir.
34. **One-Hot Encoding neden gerekli?** Kategorik değerleri sayısal göstergelere çevirmek için.
35. **Sayısal eksikler nasıl doldurulur?** Eğitimde öğrenilen medyanla.
36. **Kategorik eksikler nasıl doldurulur?** Eğitimde en sık görülen değerle.
37. **None neden eksik değer sayılmadı?** CSV'de gerçek kategori metnidir.
38. **Veri sızıntısı nedir?** Doğrulama/test bilgisinin eğitim veya seçim kararına karışmasıdır.
39. **Pipeline ne sağlar?** Dönüştürücüleri modelle bir araya getirip kat içinde fit eder.
40. **5-Fold CV nedir?** Eğitimi beş doğrulama turunda kullanan yöntem.
41. **OOF tahmin nedir?** Satırın eğitimde bulunmadığı fold modelinden gelen tahmindir.
42. **Mutual Information ne ölçer?** Bir özelliğin hedef hakkında taşıdığı bilgi miktarını.
43. **Spearman korelasyonu ne ölçer?** Sıralar arasındaki monotonik ilişkiyi.
44. **Correlation Heatmap ne gösterir?** Sayısal sütun çiftlerinin korelasyon katsayılarını.
45. **Etiket permütasyonu niçin yapıldı?** Gerçek etiket eşleşmesini rastgele etiket sonuçlarıyla kıyaslamak için.
46. **Kaç permütasyon tekrarı yapıldı?** 10; her biri eğitim bölümünde 5-Fold CV ile.
47. **Permütasyon bulgusu ne oldu?** Gerçek AP 0,2011, karıştırılmış ortalama 0,2025; gerçek skor daha yüksek değildi.
48. **Veri kesinlikle rastgele üretilmiş mi?** Bunu söyleyemeyiz; analiz yalnızca zayıf sinyal ihtimalini destekler.
49. **0,32 eşiği testte mi seçildi?** Hayır, önceki eğitim OOF çalışmasından geldi ve burada korundu.
50. **Test sonucu bağımsız mı, model klinik kullanıma uygun mu?** Test daha önce EBM'de görüldü; model klinik tanı için doğrulanmadı.

## 14. 3 dakikalık sözlü sunum metni

Merhaba, bu projede Heart Disease veri setindeki `Heart Disease Status` değerini EasyEnsembleClassifier ile tahmin etmeye çalıştım. `Yes` pozitif, `No` negatif sınıf olarak kodlandı. Veri setinde No sayısı 8.000, Yes sayısı 2.000 olduğu için sınıf dengesizliği vardır.

Veriyi stratified biçimde yüzde 80 eğitim ve yüzde 20 test olarak ayırdım. `random_state=42` kullanarak aynı bölümü tekrar üretilebilir yaptım. CSV'deki gerçek boş değerleri eksik kabul ettim, `Alcohol Consumption` içindeki `None` kategorisini korudum. Sayısal eksikleri medyan, kategorik eksikleri en sık değer ile doldurup kategorileri One-Hot Encoding ile dönüştürdüm. Bu işlemler Pipeline içinde olduğundan çapraz doğrulama katları dönüşüm bilgilerini kendi eğitim satırlarından öğrendi.

EasyEnsembleClassifier çoğunluk sınıfını farklı alt gruplara böler, her birinde AdaBoost modelleri eğitir ve tahminleri birleştirir. Böylece algoritmanın kendi sınıf dengeleme yönteminden yararlandım; ek örnekleme yapmadım. Daha önce belirlenmiş parametreleri ve 0,32 karar eşiğini korudum; yeni hiperparametre araması yapmadım. Varsayılan 0,50 eşiğini de ayrı raporladım. Test sonuçlarından yeni eşik seçmedim.

0,50 eşiğinde test F1 değeri 0,2609; 0,32 eşiğinde 0,3333 oldu. Fakat 0,32 eşiğinde model test kayıtlarının tamamını Yes tahmin etti. Herkese Yes diyen basit referans da aynı F1 değerini verdi. ROC-AUC her iki eşikte 0,4743 oldu.

Veri analizinde Mutual Information değerleri düşük, sayısal özellikler arası en yüksek korelasyon yaklaşık 0,0283 çıktı. Gerçek etiketlerle OOF Average Precision 0,2011 iken 10 kez karıştırılmış etiketlerin ortalaması 0,2025 çıktı. Bu sonuçlar veride bu modelin öğrenebileceği sinyalin zayıf olabileceğini destekliyor; veri kümesinin kesinlikle rastgele üretildiğini kanıtlamıyor.

Son bir sınırlama: aynı test bölümü önceki EBM projesinde daha önce görülmüştür. Bu yüzden bağımsız kör test sonucu değildir. Ayrıca proje eğitim amaçlıdır, tıbbi tanı için kullanılamaz. Teşekkür ederim.
