# BookAI
Kişiselleştirilmiş Kitap Öneri Sistemlerinde İşbirlikçi Filtreleme ve Matris Faktörizasyonu Yöntemlerinin Karşılaştırılması

## Windows PowerShell
```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Goodbooks-10k: https://github.com/zygmuntz/goodbooks-10k — ratings.csv ve books.csv dosyalarını data/raw içine koyun. Sonraki hibrit faz için tags.csv ve book_tags.csv de indirilebilir.
```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
.venv\Scripts\python.exe run.py
.venv\Scripts\python.exe -m streamlit run app.py
```
## Deney protokolü (başlangıç kararı)
Kullanıcı bazlı rastgele %80/%20 yaklaşık ayrım, seed 42; zaman bilgisi olmadığı için kronolojik ayrım değil. En az bir eğitim puanı korunur. İlgili kitap: puan >=4. Eğitimde puanlanan kitaplar çıkarılır. Testte ilgili kitabı olmayan kullanıcılar değerlendirme dışında tutulur; sayı raporlanır. Precision@10 paydası 10; Recall ve NDCG kullanıcı bazında ortalanır. Popülerlik modeli 20 sanal puanla yumuşatılmış ortalama kullanır. Etkileşim grupları eğitim sayısına göre 1–20, 21–50, 51+. Bunlar henüz danışman onayına sunulmamış deney kararlarıdır. Aynı ayrım sonraki modellerde kullanılacaktır. Gerçek veriyle sonuç henüz üretilmedi.
## Sonraki faz
User-based CF, regularized ALS, ortak değerlendirme, hibrit, rapor.
