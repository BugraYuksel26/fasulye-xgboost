# XGBoost ile kuru fasulye sınıflandırma

**Buğra Yüksel** · Veri Madenciliği

**[Etkileşimli paneli tarayıcıda aç ↗](https://bugrayuksel26.github.io/fasulye-xgboost/)** · [Proje raporu (PDF)](https://bugrayuksel26.github.io/fasulye-xgboost/rapor.pdf)

Sıra ve Dermason fasulyesini şekline bakarak ayırmak ne kadar zor? Yedi çeşidi sınıflandıran model, 2.709 test örneğinin 191’inde yanıldı. **Bu hataların 100’ü Sıra ile Dermason arasında.** Modelin en yüksek sınıf skorunu kullanarak hangi taneleri ikinci bir kontrole ayırabileceğimi araştırdım.

[Hata analizi ve sınıf katkıları](hata-analizi.ipynb) · [Sonuç tabloları](sonuclar/)

[![Test örneklerini, karışıklık matrisini ve inceleme eşiğini gösteren ekran](panel.png)](https://bugrayuksel26.github.io/fasulye-xgboost/)

## Bir dakikalık deneme

1. [Paneli aç](https://bugrayuksel26.github.io/fasulye-xgboost/). Dosya indirmen veya Python kurman gerekmez.
2. **Eşiği kaldır** düğmesiyle bütün tahminleri kabul et. 191 yanlış etiket var.
3. Seçilen 0,78 eşiğine dön. **İncelemeye ayrılanlar** filtresini seçip Sıra satırı ile Dermason sütununun kesişimine tıkla. Oklarla taneleri incele.
4. Eşiği 0,90’a getir. Otomatik kararlardaki hata sayısı 57’den 29’a düşüyor. Bunun karşılığında 210 tane daha kontrol gerekiyor.

Panel kayıtlı test tahminlerini gösteriyor. Çevrimdışı kullanım için `inceleme.html` dosyası yeterli. Yeni ölçümlerle sınıflandırma için [tahmin.py](tahmin.py) kullanılabilir.

## Deney

UCI Dry Bean dosyasında 13.611 satır ve 16 ölçüm var. Birebir tekrarlanan 68 satırı ayıklayıp 13.543 örneği sınıf oranlarını koruyarak böldüm. Aynı ölçüm iki grupta yer almıyor. Rastgelelik tohumu 26.

| Bölüm | Tane | Kullanım |
|---|---:|---|
| Eğitim | 8.125 | Dört katlı doğrulama ile ağaç derinliği ve tur sayısı seçimi |
| Doğrulama | 2.709 | İkinci kontrole ayırma eşiğinin seçimi |
| Test | 2.709 | Sabit modellerle karşılaştırma ve hata analizi |

[Dört denemede](sonuclar/arama.csv) ağaç derinliğini 3 veya 5, tur sayısını 60 veya 120 olarak ayarladım. Öğrenme oranı 0,08. Dört kattaki ortalama makro F1 en yüksek değerine (0,9385) derinlik 3 ve tur sayısı 120 iken ulaştı. Lojistik regresyon ile SVM’de ölçekleme yalnızca eğitim bölümünden öğrenildi.

| Model | Test doğruluğu | Makro F1 |
|---|---:|---:|
| SVM (RBF) | %93,21 | 0,9430 |
| XGBoost | %92,95 | 0,9425 |
| Rastgele orman | %92,69 | 0,9386 |
| Lojistik regresyon | %92,21 | 0,9357 |
| Karar ağacı | %90,44 | 0,9141 |
| XGBoost, sadece alan ve eksen oranı | %88,67 | 0,8899 |
| Her taneye en sık sınıfı verme | %26,17 | 0,0593 |

SVM, test grubunda XGBoost’a göre yedi tane daha doğru sınıflandırdı. Karşılaştırma modellerinin ayarlarını sabit tuttum. Farklı bir hasatta veya farklı bir kamerada sıralamanın korunup korunmayacağını bu deney göstermiyor.

## İkinci kontrolün bedeli

Doğrulama grubunda otomatik kararların hata oranına %3 sınırı koydum. Bu sınır içinde en az elle kontrol gerektiren eşiği aradım. 0,00 ile 0,99 arasındaki 100 seçeneği taradım. **0,78** eşiğinde doğrulamada 2.379 otomatik kararın 69’u hatalıydı.

| Testte eşik | Kontrol bekleyen | Otomatik kabul | Otomatik grupta yanlış | Yanlış / kabul |
|---:|---:|---:|---:|---:|
| 0,00 | 0 | 2.709 | 191 | %7,05 |
| 0,78 | 346 | 2.363 | 57 | %2,41 |
| 0,90 | 556 | 2.153 | 29 | %1,35 |
| 0,95 | 751 | 1.958 | 16 | %0,82 |

Seçilen eşikte kontrol listesinde 134 yanlış ve 212 doğru tahmin yer alıyor. İnceleme sonrası kararları bilmiyoruz. %2,41 yalnızca otomatik kabul edilen tanelerin hata oranı. Skorlar kalibre edilmedi. 0,78 değeri, bir tahminin gerçek hayatta %78 olasılıkla doğru olduğu anlamına gelmiyor.

## Yerelde çalıştırma

Python 3.12 ile Windows PowerShell üzerinden proje klasöründe çalıştırılabilir. Veri dosyası ve eğitilmiş model klasörde yer alıyor.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tahmin.py veri/ornek.csv
.\.venv\Scripts\python.exe -m unittest -v
```

Kendi CSV dosyanda [örnekteki](veri/ornek.csv) 16 sütunu koru. Ham tablodaki `AspectRation` yazımı da aynen korunuyor. Modelin girdileri, fotoğraflardan daha önce çıkarılmış sayısal ölçümler. Dosyaya doğrudan fotoğraf verilemiyor. Alan piksel sayısı olduğundan farklı görüntü ölçeklerinde sonuç değişebilir.

Deneyi baştan çalıştırıp modeli, tabloları ve panel verisini yenilemek için aşağıdaki sırayı kullan. PDF ve ekran görüntüsü bu sürümün sabit özetidir.

```powershell
.\.venv\Scripts\python.exe analiz.py
.\.venv\Scripts\python.exe paneli_guncelle.py
.\.venv\Scripts\python.exe -m unittest -v
```

[Hata analizi defteri](hata-analizi.ipynb) aynı ortamda Jupyter ile açılabilir. Modelin ham sınıf puanları üzerindeki katkıları, XGBoost’un `pred_contribs` çıktısından hesaplandı. [Test tablosunda](sonuclar/test.csv) satır numarası başlık hariç 1’den, sınıflar [ayar dosyasındaki](sonuclar/ayarlar.json) sırayla 0’dan başlıyor.

## Kaynaklar

- M. Köklü ve İ. A. Özkan (2020), [Dry Bean](https://doi.org/10.24432/C50S4B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Arşivdeki Excel tablosu [CSV biçimine](veri/fasulye.csv) dönüştürüldü. Tekrarlar analiz sırasında çıkarılıyor. Örnek girişler ve sonuç tabloları bu veriden türetildi.
- T. Chen ve C. Guestrin (2016), [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785).
- Caner Erden, *Python ile Veri Madenciliği*, 2. baskı, Kodlab. Model değerlendirme, karar ağaçları ve uygulamalar için bölüm 7, 10 ve 13.
