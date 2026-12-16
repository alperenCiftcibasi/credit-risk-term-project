# Veri Seti: Credit Risk Dataset

## Kaynak

| Bilgi | Değer |
|---|---|
| Kaggle sayfası | https://www.kaggle.com/datasets/laotse/credit-risk-dataset |
| Kaggle kimliği | `laotse/credit-risk-dataset` |
| Yayınlayan | Lao Tse |
| Sürüm | 1 (son güncelleme: 2 Haziran 2020) |
| Lisans | **CC0: Public Domain** (Kaggle metadata'sından okundu). Serbestçe kopyalanabilir ve dağıtılabilir; bu yüzden CSV repoda tutuluyor. |
| Dosya | `data/raw/credit_risk_dataset.csv` (≈1,8 MB, 1.804.682 bayt) |
| Boyut | **32.581 satır × 12 sütun** (11 özellik + 1 hedef) |

### Yeniden indirme

Repo kökünden:

```bash
python -m src.download_data           # dosya varsa yalnızca doğrular
python -m src.download_data --force   # Kaggle'dan yeniden indirir
```

Betik veriyi `kagglehub` ile indirir, `data/raw/` altına kopyalar, sütunları kontrol eder,
satır/sütun sayısını ve hedef dağılımını yazdırır. Kaggle kimlik bilgisi için
`KAGGLE_API_TOKEN` ortam değişkeni ya da `~/.kaggle/kaggle.json` kullanılır.

### Verinin doğası hakkında not

Kaggle sayfasındaki alt başlığa göre veri, **kredi bürosu verisini simüle eden** sütunlardan oluşur.
Verinin hangi ülkeden, hangi kurumdan ve hangi döneme ait olduğu ve **para birimi belirtilmemiştir.**
Bu yüzden model sonuçları gerçek bir bankaya doğrudan genellenemez. Raporun "Sınırlılıklar"
bölümünde bu belirtilecektir.

## Sütunlar

| Sütun | Türkçe açıklama | Tip | Değerler / birim |
|---|---|---|---|
| `person_age` | Başvuru sahibinin yaşı | sayısal (tam sayı) | yıl |
| `person_income` | Başvuru sahibinin yıllık geliri | sayısal (tam sayı) | para birimi belirtilmemiş |
| `person_home_ownership` | Konut durumu | kategorik | `RENT`, `OWN`, `MORTGAGE`, `OTHER` (aşağıya bakın) |
| `person_emp_length` | Mevcut işteki çalışma süresi | sayısal (ondalıklı) | yıl; **eksik değer içerir** |
| `loan_intent` | Kredinin kullanım amacı | kategorik | 6 kategori (aşağıya bakın) |
| `loan_grade` | Bankanın krediye verdiği risk notu | sıralı kategorik | `A` (en düşük risk) → `G` (en yüksek risk) |
| `loan_amnt` | Talep edilen kredi tutarı | sayısal (tam sayı) | para birimi belirtilmemiş |
| `loan_int_rate` | Kredinin yıllık faiz oranı | sayısal (ondalıklı) | yüzde (ör. `11.14` = %11,14); **eksik değer içerir** |
| `loan_status` | **Hedef:** Kredi temerrüde düştü mü? | ikili (0/1) | `1` = temerrüt (geri ödenmedi), `0` = sorunsuz |
| `loan_percent_income` | Kredi tutarının yıllık gelire oranı | sayısal (ondalıklı) | oran, 0–1 arası (ör. `0.10` = gelirin %10'u) |
| `cb_person_default_on_file` | Kredi bürosu kaydında geçmiş temerrüt var mı? | ikili kategorik | `Y` = evet, `N` = hayır |
| `cb_person_cred_hist_length` | Kredi bürosundaki kredi geçmişinin uzunluğu | sayısal (tam sayı) | yıl |

`cb_` öneki, bilginin kredi bürosundan (*credit bureau*) geldiğini gösterir.
Kaggle açıklamasında son sütun `cb_preson_cred_hist_length` diye yanlış yazılmıştır;
CSV'deki gerçek ad `cb_person_cred_hist_length`'tir.

### Kategori kodları

**`person_home_ownership` (konut durumu)**

| Kod | Anlamı |
|---|---|
| `RENT` | Kiracı |
| `OWN` | Ev sahibi (konut kredisi borcu yok) |
| `MORTGAGE` | Ev sahibi, konut kredisi (ipotek) ödüyor |
| `OTHER` | Diğer |

**`loan_intent` (kredi amacı)**

| Kod | Anlamı |
|---|---|
| `EDUCATION` | Eğitim |
| `MEDICAL` | Sağlık giderleri |
| `VENTURE` | Girişim / iş kurma |
| `PERSONAL` | Kişisel ihtiyaç |
| `DEBTCONSOLIDATION` | Borç birleştirme (mevcut borçları tek krediyle kapatma) |
| `HOMEIMPROVEMENT` | Ev tadilatı / iyileştirme |

## İlk doğrulama (indirme sırasında)

- Beklenen 12 sütunun hepsi mevcut, fazladan sütun yok.
- Hedef dağılımı: `loan_status = 0` → %78,2, `loan_status = 1` → %21,8. Sınıflar **dengesiz**.

Eksik değer sayıları, tekrarlı satırlar ve aykırı değerler (ör. 123 yıl çalışma süresi)
Aşama 2'deki keşifsel analizde (`notebooks/01_eda.ipynb`) ayrıntılı olarak incelenecek.
