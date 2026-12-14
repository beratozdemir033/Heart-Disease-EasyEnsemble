# Heart-Disease-EasyEnsemble

## Projenin amacı

Bu proje, verilen kalp hastalığı verilerini kullanarak `Heart Disease Status` değerini tahmin eder. `Yes` pozitif, `No` negatif sınıftır.

## Veri seti

Veri setinin orijinal bağlantısı: [Kaggle Heart Disease](https://www.kaggle.com/datasets/oktayrdeki/heart-disease/data)

`heart_disease.csv` dosyasını proje klasörüne koyun. CSV dosyası `.gitignore` ile GitHub dışında tutulur.

## Algoritma

EasyEnsembleClassifier, çoğunluk sınıfından farklı alt örnek grupları seçer. Her grubu azınlık sınıfıyla dengeler, bu gruplarda AdaBoost modelleri eğitir ve modellerin tahminlerini birleştirir. Böylece sınıf dengesizliğinin öğrenmeyi zorlaştıran etkisini azaltmayı amaçlar.

Bu veri setinde `No` sınıfı `Yes` sınıfından daha fazladır. Sınıfların bu dengesizliği nedeniyle EasyEnsembleClassifier kullanılmıştır. Ek bir örnekleme yöntemi uygulanmamıştır.

## Model parametreleri

| Parametre | Değer | Görevi |
|---|---:|---|
| `n_estimators` | 10 | Oluşturulacak dengeli alt topluluk sayısını belirler. |
| `sampling_strategy` | `auto` | Sınıfların alt örneklerde nasıl dengeleneceğini belirler. |
| `random_state` | 42 | Rastgele seçimlerin tekrar üretilebilir olmasını sağlar. |
| `n_jobs` | -1 | Kullanılabilir işlemcilerle paralel çalışmayı sağlar. |

## Veri ön işleme

Veri, sınıf oranları korunarak %80 eğitim ve %20 test olarak ayrılır (`random_state=42`). Sayısal eksikler medyanla, kategorik eksikler en sık değerle doldurulur. Kategorik sütunlar One-Hot Encoding ile sayısal biçime çevrilir. Bu işlemler eğitim verisinde öğrenilir; test verisinden ön işleme bilgisi alınmaz. `Alcohol Consumption` sütunundaki `None` değeri kategori olarak korunur.

## Değerlendirme metrikleri

- **Accuracy (Doğruluk):** Tüm tahminlerin ne kadarının doğru olduğunu gösterir.
- **Precision (Kesinlik):** Modelin `Yes` dediği kayıtların ne kadarının gerçekten `Yes` olduğunu gösterir.
- **Recall (Duyarlılık):** Gerçek `Yes` kayıtlarının ne kadarının model tarafından bulunduğunu gösterir.
- **F1 Score:** Precision ve Recall değerlerini birlikte özetler.

## Gerçek test sonuçları

Karar eşiği varsayılan **0.50** olarak kullanılmıştır.

| Metrik | Sonuç |
|---|---:|
| Accuracy (Doğruluk) | 0.4930 |
| Precision (Kesinlik) | 0.1842 |
| Recall (Duyarlılık) | 0.4475 |
| F1 Score | 0.2609 |

Bu sonuçlar model performansının düşük olduğunu gösterir. Veri setindeki özellikler ile hedef arasındaki öğrenilebilir ilişkiler zayıf olabilir; bu sonuç tek başına veri üretim yöntemi hakkında kesin bir kanıt değildir. Aynı test bölümü önceki proje çalışmasında da kullanıldığı için sonuçlar bağımsız, daha önce görülmemiş bir test değerlendirmesi değildir.

## Kurulum ve çalıştırma

PowerShell'de proje klasöründe şu komutları çalıştırın:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

Model eğitim amaçlıdır; tıbbi tanı için kullanılmamalıdır.
