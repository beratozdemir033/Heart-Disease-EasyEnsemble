# Heart-Disease-EasyEnsemble

Bu proje, öğretmenin verdiği Heart Disease veri setinde `Heart Disease Status` sütununu EasyEnsembleClassifier ile tahmin eder. `Yes` pozitif (1), `No` negatif (0) sınıftır.

## Kurulum ve çalıştırma

İzin verilen kaynaktan aldığınız `heart_disease.csv` dosyasını proje klasörüne koyun. Veri dosyası `.gitignore` ile Git dışında tutulur.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

## Yöntem

Veri, sınıf oranları korunarak %80 eğitim ve %20 test olarak ayrılır (`random_state=42`). Boş sayısal hücreler medyanla, boş kategorik hücreler en sık değerle doldurulur. Kategoriler One-Hot Encoding ile çevrilir. Ön işleme model Pipeline'ı içindedir ve yalnızca eğitim verisinde fit edilir. `Alcohol Consumption` içindeki `None` metni kategori olarak korunur. Model sınıf dengelemesini kendi içinde yapar; ek örnekleme kullanılmaz. Karar eşiği varsayılan 0.50'dir.

## Bu çalıştırmadaki test sonuçları

| Metrik | Sonuç |
|---|---:|
| Accuracy | 0.4930 |
| Precision | 0.1842 |
| Recall | 0.4475 |
| F1 Score | 0.2609 |

Sonuçlar `train.py` çalıştırıldığında yeniden hesaplanır. Test kümesi önceki proje çalışmasında da kullanıldığından bağımsız/kör bir değerlendirme değildir. Model eğitim amaçlıdır, tıbbi tanı için kullanılmamalıdır.
