# 🏢 Kurumsal Doküman Yönlendirme ve Bilgi Getirme Sistemi

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-FF6F00?style=for-the-badge&logo=huggingface&logoColor=white)](https://www.sbert.net/)
[![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)

Kurumsal sorguları ilgili departmana akıllıca yönlendiren ve anlamsal olarak en uygun dokümanı getiren iki aşamalı **Sınıflandır ve Getir (Classify & Retrieve)** sistemi — tam bir **RAG (Retrieval-Augmented Generation)** hattının temelini oluşturur.

---

## 📌 Proje Özeti

Bir şirket çalışanı *"Yeni bir dizüstü bilgisayarı nasıl talep edebilirim?"* diye sorduğunda, naif bir yaklaşım **tüm** kurumsal dokümanlar içinde arama yapar. Bu proje ise daha akıllı, iki aşamalı bir boru hattı uygular:

1. **🔀 Yönlendirici (Sınıflandırma):** Lojistik Regresyon sınıflandırıcısı, sorgunun hangi departmanla ilgili olduğunu tahmin eder (İK, Muhasebe, Satın Alma, IT Destek, İdari İşler).
2. **🔍 Bilgi Getirici (Anlamsal Arama):** Kosinüs benzerliği tabanlı arama, **yalnızca** tahmin edilen departmanın dokümanları içinde yapılarak en uygun cevap bulunur.

Bu **Sınıflandır ve Getir** yaklaşımı, üretim ortamındaki RAG sistemlerinin temel mimarisini yansıtır.

## 🏗️ Sistem Mimarisi

```
Kullanıcı Sorgusu
    │
    ▼
┌──────────────────────────┐
│   BERT Gömme Katmanı      │  (dbmdz/bert-base-turkish-cased)
│   Sorgu → Vektör           │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Aşama 1: YÖNLENDİRİCİ   │  Lojistik Regresyon Sınıflandırıcı
│  Departman Tahmini         │  → İnsan Kaynakları
│                            │  → Muhasebe
│                            │  → Satın Alma
│                            │  → IT Destek
│                            │  → İdari İşler
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  Aşama 2: BİLGİ GETİRİCİ │  Kosinüs Benzerliği Araması
│  Filtrelenmiş departman    │  yalnızca ilgili dokümanlar içinde
│  dokümanlarında arama      │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│  En Uygun Doküman          │  + Benzerlik Skoru
└──────────────────────────┘
```

## 📂 Veri Seti

Sistem, **5 departman** genelinde **20 doküman** içeren Türkçe bir kurumsal bilgi tabanı kullanmaktadır:

| Departman | Doküman Sayısı | Kapsanan Konular |
|:---|:---:|:---|
| 🧑‍💼 İnsan Kaynakları | 4 | İzin talepleri, performans değerlendirme, sağlık sigortası, oryantasyon |
| 💰 Muhasebe | 4 | Maaş ödemeleri, masraf beyanları, avans talepleri, fatura yönetimi |
| 🛒 Satın Alma | 4 | Ofis malzemeleri, dizüstü/monitör talepleri, tedarikçi seçimi, siparişler |
| 💻 IT Destek | 4 | Parola sıfırlama, VPN sorunları, yazılım kurulumu, donanım desteği |
| 🏛️ İdari İşler | 4 | Yemekhane, servis güzergahları, ofis düzeni, misafir otoparkı |

## 🧪 Test Sonuçları

Uçtan uca sistem, 4 gerçek dünya sorgusuyla test edilmiştir:

| Sorgu | Tahmin Edilen Departman | Benzerlik Skoru | Getirilen Cevap |
|:---|:---|:---:|:---|
| *"Maaşımı ne zaman alırım?"* | ✅ Muhasebe | **0.8397** | Maaş ödemeleri her ayın son iş günü yatırılır |
| *"Yeni bir dizüstü bilgisayarı nasıl talep edebilirim?"* | ✅ Satın Alma | **0.8442** | IT onayı ile Satın Alma'ya iletilir |
| *"VPN'e bağlanamıyorum"* | ✅ IT Destek | **0.8145** | IT destek ekibine ticket açılmalı |
| *"Servis saatleri nelerdir?"* | ✅ İdari İşler | **0.8263** | Servis güzergahları intranette yayınlanmaktadır |

> 4 test sorgusunun tamamı doğru departmana yönlendirilmiş ve yüksek benzerlik skorları (0.81 – 0.84) elde edilmiştir.

## 🔧 Teknik Altyapı

| Bileşen | Teknoloji |
|:---|:---|
| Gömme Modeli | `dbmdz/bert-base-turkish-cased` (Türkçe BERT) |
| Cümle Kodlama | Sentence Transformers (ortalama havuzlama) |
| Sınıflandırma | Lojistik Regresyon (scikit-learn) |
| Anlamsal Arama | Kosinüs Benzerliği |
| Geliştirme Ortamı | Google Colab |

## 🚀 Hızlı Başlangıç

### 1. Bağımlılıkları Kurun

```bash
pip install sentence-transformers scikit-learn numpy
```

### 2. Notebook'u Çalıştırın

```bash
# LLM_WERAG.ipynb dosyasını Google Colab veya Jupyter Notebook ile açın
```

### 3. Özel Sorgularla Test Edin

```python
# Herhangi bir kurumsal soru için yönlendirme ve getirme
answer_corporate_question("Fatura nasıl kesilir?")
answer_corporate_question("İzin günlerimi nasıl kullanırım?")
```

## 💡 Temel Çıkarımlar ve Analiz

### ✅ İki Aşamalı Yaklaşımın Avantajları

- **Verimlilik:** 5 kategoriye sınıflandırma çok hızlıdır; 20 (veya binlerce) doküman yerine yalnızca 4 dokümanda arama yapmak hesaplama maliyetini dramatik şekilde azaltır.
- **Doğruluk:** Arama uzayını daraltmak, alakasız sonuçları (gürültüyü) eler — örneğin *"Maaşım ne zaman yatar?"* sorgusu, Satın Alma'nın "tedarikçi ödemeleri" dokümanıyla karışmaz.

### ⚠️ Bilinen Sınırlamalar

- **Çapraz departman sorguları:** *"İşe yeni başlayan birisi için bilgisayar nasıl talep edilir?"* gibi bir soru hem İK hem Satın Alma'yı ilgilendirir, ancak yönlendirici yalnızca bir departman seçer.
- **Çözüm önerisi:** `predict()` yerine `predict_proba()` kullanılarak belirli bir güven eşiğinin (örneğin %30) üzerindeki tüm departmanlarda arama yapılabilir ve sonuçlar karşılaştırılabilir.

### 🔮 Tam RAG Sistemine Geçiş Yolu

Bu proje, RAG'in **R (Retrieval — Bilgi Getirme)** bileşenini başarıyla gerçekleştirmektedir. Eksik olan **G (Generation — Üretim)** adımı şu şekilde entegre edilebilir:

1. Getirilen doküman + kullanıcı sorgusu bağlam olarak alınır
2. Bir Büyük Dil Modeline (LLM) girdi olarak verilir (GPT, Llama vb.)
3. Ham doküman metni yerine doğal ve akıcı bir yanıt üretilir

```
Getirilen Doküman + Kullanıcı Sorgusu  →  LLM  →  Doğal Dil Yanıtı
```

## 📁 Proje Yapısı

```
├── LLM_WERAG.ipynb     # Tam pipeline içeren ana notebook
└── README.md            # Proje dokümantasyonu
```

## 📜 Lisans

Bu proje açık kaynaklıdır ve [MIT Lisansı](LICENSE) altında sunulmaktadır.
