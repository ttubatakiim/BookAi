\# BookAI



\*\*Kişiselleştirilmiş Kitap Öneri Sistemlerinde İşbirlikçi Filtreleme ve Matris Faktörizasyonu Yöntemlerinin Karşılaştırılması\*\*



BookAI, kişiselleştirilmiş kitap önerileri üreten ve farklı öneri algoritmalarının başarısını karşılaştıran akademik bir araştırma projesidir.



Proje, Goodbooks-10k veri seti üzerinde geliştirilen işbirlikçi filtreleme, matris faktörizasyonu ve hibrit öneri modellerini FastAPI ve React tabanlı bir web uygulamasıyla birleştirmektedir.



\*\*Geliştirici:\*\* Tuba Takım



\## 1. Veri Seti



Goodbooks-10k veri seti kullanılmaktadır.



Kaynak: https://github.com/zygmuntz/goodbooks-10k



| Gösterge | Değer |

|---|---:|

| Kullanıcı sayısı | 53.424 |

| Kitap sayısı | 10.000 |

| Toplam değerlendirme | 5.976.479 |

| Eğitim değerlendirmeleri | 4.802.569 |

| Test değerlendirmeleri | 1.173.910 |

| Fit değerlendirmeleri | 4.345.954 |

| Validation değerlendirmeleri | 456.615 |

| Nihai testte değerlendirilen kullanıcı | 53.344 |

| Matris seyrekliği | %98,88 |



\## 2. Öneri Modelleri



Uygulamada altı öneri modeli bulunmaktadır:



1\. Cosine User-Based Collaborative Filtering

2\. Implicit Alternating Least Squares (ALS)

3\. Adaptive Hybrid

4\. Weighted Hybrid

5\. Adaptive Weighted Balanced

6\. Adaptive Weighted Optimized



Hibrit modellerde CF ve ALS öneri sıralamaları

Weighted Reciprocal Rank Fusion yöntemiyle birleştirilir.



Optimize edilmiş Implicit ALS konfigürasyonu:



\- Gizli faktör sayısı: 64

\- Alpha: 1

\- Regularization: 0.1

\- İterasyon sayısı: 10



\## 3. Nihai Deney Sonuçları



Aşağıdaki sonuçlar ortak test veri setinde

53.344 kullanıcı üzerinde elde edilmiştir.



| Model | Precision@10 | Recall@10 | NDCG@10 | Katalog kapsamı |

|---|---:|---:|---:|---:|

| Cosine CF | 0.234639 | 0.159374 | 0.278988 | %45,87 |

| Implicit ALS | 0.243501 | 0.162339 | 0.290852 | %13,17 |

| Adaptive Hybrid | 0.244685 | 0.164883 | 0.292672 | %20,23 |

| Weighted Hybrid | 0.253884 | 0.171859 | 0.301385 | %31,85 |

| Adaptive Weighted Balanced | 0.255635 | 0.172771 | 0.303799 | %25,30 |

| Adaptive Weighted Optimized | 0.256421 | 0.173370 | 0.304261 | %27,69 |



Adaptive Weighted Optimized modeli, genel doğruluk

metriklerinde en yüksek sonucu elde etmiştir.



Adaptive Weighted Balanced modeli ise düşük etkileşimli

kullanıcılar için uygulama tasarımında varsayılan

model olarak tercih edilmiştir.



Bu tercih, düşük etkileşimli bütün kullanıcı gruplarında

istatistiksel üstünlük kanıtlandığı anlamına gelmemektedir.



\## 4. Deney Protokolü



\- Kullanıcı bazlı yaklaşık %80 eğitim, %20 test ayrımı.

\- Rastgelelik tohumu: 42.

\- Hiperparametre seçimi için eğitim verisinden

&#x20; ayrı validation kümesi oluşturulması.

\- 4 ve üzeri puanlanan kitapların ilgili kabul edilmesi.

\- Eğitimde bulunan kitapların öneri listesinden çıkarılması.

\- Test kümesinde ilgili kitap bulunmayan kullanıcıların

&#x20; ilgili doğruluk değerlendirmesinden hariç tutulması.

\- Kullanıcı bazında Precision@10, Recall@10 ve NDCG@10.

\- Kullanıcı etkinlik grupları: 1–20, 21–50 ve 51+.

\- Katalog kapsamı ve öneri popülerliği analizi.

\- Bootstrap güven aralıkları.

\- Eşleştirilmiş istatistiksel testler ve Holm düzeltmesi.

\- Gecikme, işlem kapasitesi ve bellek ölçümleri.



Veri setinde uygun zaman bilgisi bulunmadığından

kronolojik ayrım yerine rastgele kullanıcı bazlı

ayrım uygulanmıştır.



\## 5. Web Uygulaması



\### Okuyucu



\- Hesap oluşturma ve oturum açma

\- Kişiselleştirilmiş kitap önerileri

\- Kitap arama, filtreleme ve sıralama

\- Kitap detayları

\- Kişisel kitaplık

\- Okuma durumları

\- Favoriler

\- Beş yıldızlı kitap puanlama

\- Kullanıcı etkileşimlerine göre dinamik öneriler



Yeni kullanıcıların yeterli olumlu etkileşimi

bulunmadığında popülerlik tabanlı öneriler kullanılır.



\### BookAI Studio



\- Yöneticiye özel kimlik doğrulama

\- Kullanıcı hesabı yönetimi

\- Hesap etkinleştirme ve pasifleştirme

\- Varsayılan öneri modeli seçimi

\- Akademik deney grafikleri

\- İstatistiksel analiz

\- Performans ve kaynak kullanımı

\- Model Laboratuvarı



\### Model Laboratuvarı



Goodbooks-10k araştırma kullanıcılarının eğitim

profilleri üzerinden altı öneri modeli

karşılaştırılabilir.



\- Kullanıcı etkileşim geçmişi

\- Top-K kitap önerileri

\- CF ve ALS ağırlıkları

\- Anlık model hesaplama süreleri

\- Jaccard benzerlik matrisi



Araştırma kullanıcıları ile uygulama hesapları

birbirinden bağımsızdır.



\## 6. Sistem Mimarisi



```text

React + TypeScript

&#x20;       |

&#x20;    FastAPI

&#x20;       |

&#x20; Uygulama Servisleri

&#x20;  /        |        \\

SQLite   Katalog   Öneri Motoru

&#x20;                    |

&#x20;             CF + ALS + Hybrid

&#x20;                    |

&#x20;               Goodbooks-10k

```



\### Teknoloji yığını



| Katman | Teknoloji |

|---|---|

| Programlama dili | Python, TypeScript |

| Veri analizi | Pandas, NumPy |

| Öneri algoritmaları | SciPy, scikit-learn |

| Backend | FastAPI, Uvicorn |

| Frontend | React, Vite |

| Arayüz | Tailwind CSS, Lucide |

| Grafikler | Recharts |

| Veritabanı | SQLite |

| Backend testleri | unittest |

| Uçtan uca testler | Playwright |



\## 7. Kurulum



\### Gereksinimler



\- Python 3.11

\- Node.js

\- npm

\- Git



Geliştirme ortamında Python 3.11.9,

Node.js 24.17.0 ve npm 11.11.1 kullanılmıştır.



\### Python ortamı



Windows PowerShell:



```powershell

py -3.11 -m venv .venv

.venv\\Scripts\\python.exe -m pip install -r requirements-api.txt

```



Hiperparametre grafiklerinin yeniden üretilmesi

için Matplotlib de gerekebilir:



```powershell

.venv\\Scripts\\python.exe -m pip install matplotlib

```



\### Veri setini hazırlama



```powershell

New-Item -ItemType Directory -Force data/raw

```



```powershell

curl.exe -L "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/ratings.csv" -o data/raw/ratings.csv

```



```powershell

curl.exe -L "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/master/books.csv" -o data/raw/books.csv

```



\### Eğitim ve test verilerini oluşturma



```powershell

.venv\\Scripts\\python.exe run.py

```



Validation veri setini oluşturmak için:



```powershell

.venv\\Scripts\\python.exe prepare\_validation.py

```



\### Uygulama için ALS modelini eğitme



```powershell

.venv\\Scripts\\python.exe run\_implicit\_als.py --factors 64 --alpha 1 --reg 0.1 --iterations 10 --stage test

```



Uygulamanın öneri motoru aşağıdaki yerel

dosyaları kullanır:



```text

data/raw/books.csv

reports/train.csv

reports/implicit\_als\_test\_f64\_i10\_r0.1\_a1.0\_factors.npz

```



Büyük veri ve model dosyaları GitHub deposuna

eklenmemektedir. Bu dosyalar yerel ortamda

oluşturulmalıdır.



\### Yönetici oluşturma



```powershell

.venv\\Scripts\\python.exe create\_admin.py

```



\## 8. Uygulamayı Çalıştırma



\### Backend



Proje kök dizininde:



```powershell

.venv\\Scripts\\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

```



API dokümantasyonu:



http://127.0.0.1:8000/docs



\### Frontend



İkinci bir terminalde:



```powershell

cd frontend

```



```powershell

npm ci

```



```powershell

npm run dev

```



Uygulama:



http://127.0.0.1:5173



\### Frontend derleme



```powershell

npm run build

```



```powershell

npm run lint

```



Önceki Streamlit prototipi de depo içerisinde

korunmaktadır.



\## 9. Yazılım Doğrulama



| Test türü | Başarılı | Toplam |

|---|---:|---:|

| Backend otomatik testleri | 253 | 253 |

| Playwright E2E testleri | 9 | 9 |

| Toplam | 262 | 262 |



Son Playwright test çalıştırması 29,3 saniyede

tamamlanmıştır.



\### Backend testlerini çalıştırma



```powershell

.venv\\Scripts\\python.exe -m unittest discover -s tests -v

```



\### E2E testlerini çalıştırma



Önce normal Vite geliştirme sunucusunu durdurun.



```powershell

cd frontend

```



```powershell

npx playwright install chromium

```



```powershell

npm run test:e2e

```



Playwright, ayrı bir geçici SQLite veritabanı

kullanarak test ortamını başlatır.



Test backend portu: 8001



Test frontend portu: 5174



Test raporu:



```powershell

npx playwright show-report

```



E2E senaryoları kayıt, giriş, yetkilendirme,

katalog arama, kitaplık, favoriler, puanlama,

kişiselleştirilmiş öneriler, model yönetimi,

akademik raporlar ve Model Laboratuvarı

işlevlerini kapsamaktadır.



\## 10. Deneysel Doğrulama ve Raporlar



Deney özetleri `reports/` dizininde tutulmaktadır.



Başlıca raporlar:



\- `final\_evaluation\_report.md`

\- `final\_hybrid\_comparison.csv`

\- `final\_statistical\_analysis.csv`

\- `final\_verification\_results.csv`

\- `final\_verification\_checks.csv`

\- `performance\_benchmark\_summary.csv`

\- `performance\_benchmark\_resources.csv`

\- `als\_hyperparameter\_results.csv`



Nihai değerlendirmede altı model için toplam

3.200.640 öneri doğrulanmış ve 30 veri

bütünlüğü kontrolü başarıyla tamamlanmıştır.



Ayrıca araştırma öneri servisinin regresyon

kontrolünde 702 sıralama karşılaştırmasının

tamamında birebir eşleşme elde edilmiştir.



\## 11. Sınırlılıklar



\- Rastgele kullanıcı bazlı eğitim-test ayrımı

&#x20; kullanılmaktadır.

\- Yeni uygulama kullanıcılarında kişiselleştirmenin

&#x20; doğruluğu ayrıca bağımsız kullanıcı deneyleriyle

&#x20; ölçülmemiştir.

\- Uçtan uca tarayıcı testleri Chromium ile

&#x20; sınırlandırılmıştır.

\- Model Laboratuvarı'ndaki anlık süreler kontrollü

&#x20; benchmark sonuçlarından farklıdır.

\- Kitap kapakları veri setindeki harici bağlantılardan

&#x20; yüklenmektedir.

\- Uygulama yerel akademik araştırma prototipidir.

&#x20; Üretim ortamına yönelik güvenlik ve ölçeklendirme

&#x20; çalışmaları ayrıca gerçekleştirilmelidir.



\## 12. Proje Deposu



https://github.com/ttubatakiim/BookAi

