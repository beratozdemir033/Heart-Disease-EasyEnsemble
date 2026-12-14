# Heart-Disease-EasyEnsemble

## Projenin amacı

Kalp hastalığı veri setindeki `Heart Disease Status` hedefini, sınıf dengesizliğini kendi içinde ele alan EasyEnsembleClassifier ile tahmin etmek ve sonuçları incelemektir. `Yes` pozitif, `No` negatif sınıftır.

## Veri kaynağı ve kullanım durumu

Veri, önceki Heart-Disease-EBM çalışmasında kullanılan Heart Disease CSV'sinin kopyasıdır. Kaynak: [Kaggle Heart Disease dataset](https://www.kaggle.com/datasets/oktayrdeki/heart-disease/data). CSV 10.000 satır ve hedef dâhil 21 sütun içerir. Dosya bu klasörde yerel olarak bulunur; `.gitignore` içinde olduğu için Git'e eklenmez. Veri lisansı ve yeniden dağıtım koşulları doğrulanana kadar GitHub'a yüklenmemelidir. Kaynak EBM projesi değiştirilmemiştir.

## Algoritma ve seçilme nedeni

EasyEnsembleClassifier, çoğunluk sınıfını farklı alt gruplara ayırır, her grubu azınlık sınıfıyla dengeler ve her alt grupta AdaBoost topluluğu eğitir. Alt toplulukların tahminlerini birleştirir. Veri setinde `No=8.000`, `Yes=2.000` olduğundan yöntem, model başına çoğunluk sınıfı baskınlığını azaltmayı amaçlar. Harici örnekleme uygulanmamıştır.

## Ön işleme ve değerlendirme

- Hedef `Heart Disease Status`; `Yes=1`, `No=0` olarak kodlanır.
- Boş CSV alanları gerçek eksiktir. `Alcohol Consumption` içindeki metin `None` kategori olarak korunur.
- Sayısal eksikler medyan, kategorik eksikler en sık değer ile doldurulur; kategoriler One-Hot Encoding ile kodlanır.
- Veri stratified %80 eğitim / %20 test olarak `random_state=42` ile ayrılır. EBM çalışmasındaki ayrımla aynıdır.
- Dönüştürücüler Pipeline içinde yer alır ve yalnızca eğitim katında fit edilir. Parametre/eşik seçimi test verisinden yapılmaz.
- `analysis.py` Mutual Information, sayısal korelasyon, kategori bazında Yes oranı ve 10 tekrarlı gerçek/karıştırılmış etiket 5-Fold CV analizlerini yalnızca eğitim bölümünde yapar.

## Model parametreleri

Yeni hiperparametre araması yapılmadı. Daha önce kullanılan değerler korundu: `n_estimators=10`, `sampling_strategy="auto"`, `replacement=False`, `random_state=42`, `n_jobs=-1`. `model_params` sözlüğü `train.py` içindedir.

Varsayılan 0,50 ve daha önce eğitim OOF sonuçlarıyla seçilmiş 0,32 karar eşikleri ayrı raporlanır. Test sonuçlarından yeni eşik seçilmez. Ana `metrics` sözlüğü önceki raporla uyum için 0,32 eşiğini temsil eder.

## Gerçek model sonuçları

| Test metriği | Eşik 0,50 | Önceden seçilmiş eşik 0,32 |
|---|---:|---:|
| Accuracy | 0,4930 | 0,2000 |
| Precision | 0,1842 | 0,2000 |
| Recall | 0,4475 | 1,0000 |
| F1 Score | 0,2609 | 0,3333 |
| ROC-AUC | 0,4743 | 0,4743 |
| Average Precision | 0,1883 | 0,1883 |
| Balanced Accuracy | 0,4759 | 0,5000 |

0,32 eşiğinde model test kayıtlarının tamamına `Yes` demiştir. Bu nedenle F1, herkese `Yes` diyen referansın 0,3333 sonucuyla aynıdır. ROC-AUC ve Average Precision eşikten bağımsızdır.

Bu ortamda sabit ayarlı model eğitimi, 5-Fold CV ve test değerlendirmesi 18,8 saniye; analiz betiği 10 permütasyon CV tekrarı dâhil 163,0 saniye sürdü. Süreler donanıma göre değişebilir.

Eğitim 5-Fold OOF CV'de 0,50 eşiğiyle EasyEnsemble AP=0,2011 ve ROC-AUC=0,5014'tür. Aynı ayrım üzerinde önceki EBM çalışmasının kayıtlı sınıf ağırlıklı CV sonuçları AP=0,1936 ve ROC-AUC=0,4879'dur. EBM değerleri önceki proje kayıtlarından alınmıştır.

## Veri analizi bulguları

- Eğitim sınıf dağılımı No=6.400, Yes=1.600 (%20 Yes).
- En yüksek Mutual Information: Homocysteine Level (0,0054), Sleep Hours (0,0042), Age (0,0042) ve Fasting Blood Sugar (0,0035). Değerler küçüktür.
- Sayısal değişkenlerin hedefle Spearman ilişkileri zayıftır; sayısal özellikler arası en yüksek mutlak korelasyon yaklaşık 0,0283'tür.
- 10 etiket karıştırma tekrarında gerçek OOF AP=0,2011; karıştırılmış AP ortalaması=0,2025 (SS=0,0049), ROC-AUC ortalaması=0,5033 (SS=0,0087) olmuştur. Gerçek etiket skoru permütasyon ortalamasından yüksek değildir. Bu, kullanılabilir sinyalin zayıf olabileceği ihtimalini destekler.
- Kategori bazında Yes oranları `results/categorical_disease_rates.csv` dosyasındadır. Oranlar satır sayılarıyla beraber yorumlanmalıdır ve nedensellik göstermez.

Bu bulgular veri setinin rastgele üretildiğini kanıtlamaz. Yalnızca mevcut örneklerde özellik-hedef ilişkisinin ve modelin bulduğu sinyalin zayıf olabileceği ihtimaliyle uyumludur.

## Düşük performansın olası nedenleri

Ölçülen özellik-hedef ilişkileri zayıftır; gerçek etiketli OOF skoru karıştırılmış etiket ortalamasından yüksek değildir. ROC-AUC 0,5 çevresindedir veya altındadır. Bu veri ve sabit model ayarlarıyla tahminler basit referanslardan anlamlı ölçüde daha iyi değildir.

## Grafikler ve sonuç dosyaları

- `confusion_matrix.png`: test karışıklık matrisi, 0,32 eşiği.
- `class_distribution.png`: eğitim sınıf sayıları.
- `model_performance.png`: iki eşik ve referansların F1 karşılaştırması.
- `roc_curve.png`, `precision_recall_curve.png`: test skorlarının eğrileri.
- `correlation_heatmap.png`, `mutual_information.png`, `label_permutation_comparison.png`: eğitim verisi analizleri.
- `results/metrics.json`: model metrikleri; `results/analysis_summary.json`: analiz özeti. CSV tabloları özellik ilişkileri, korelasyonlar, kategori oranları ve permütasyon skorlarını içerir.

## Sınırlılıklar

1. Aynı test bölümü önceki EBM projesinde görülmüştür; test sonuçları bağımsız/kör değerlendirme değildir.
2. EBM CV değerleri önceki projeden alınmıştır; CV modeli ve ayarları farklı olduğundan karşılaştırma bağlam içinde yorumlanmalıdır.
3. Etiket permütasyonu mevcut veri ve modelle sınırlı bir tanılamadır; veri kaynağının üretim yöntemini belirlemez.
4. Kategori oranları gözlemsel ilişkilerdir; nedensellik çıkarılamaz.
5. Veri lisansı doğrulanmamıştır; CSV Git dışında tutulmuştur.
6. Model klinik kullanım veya tıbbi tanı için doğrulanmamıştır.

## Kurulum ve çalıştırma

PowerShell'de proje klasöründe:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py
python analysis.py
```

`train.py` sabit ayarlarla eğitimi ve test ölçümünü yapar. `analysis.py` eğitim özellik analizlerini ve 10 tekrarlı etiket permütasyonu CV'sini çalıştırır. Analiz birden fazla dakika sürebilir. Paket kurulumu ağ kısıtına takılırsa ağ erişimli bir PowerShell'de `python -m pip install -r requirements.txt` çalıştırın.

Proje GitHub'a yüklenmemiştir. Önce veri lisansı doğrulanmalıdır; veri dosyası `.gitignore` ile dışarıda tutulur.

Lisans doğrulanana kadar GitHub kopyasında veri dosyası bulunmayacağından, `train.py` ve `analysis.py` çalıştırılmadan önce izin verilen kaynaktan alınan CSV'nin proje köküne `heart_disease.csv` adıyla konması gerekir. Mevcut yerel klasörde eğitim ve analiz için kullanılan kopya hazırdır.
