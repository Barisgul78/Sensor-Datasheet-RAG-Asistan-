# Sensör Datasheet RAG Asistanı

Gaz dedektörü sensör datasheet'lerini (PDF) yükleyip, doğal dilde soru-cevap
yapabilen bir RAG (Retrieval-Augmented Generation) web arayüzü.

> Stajyer öğrenme projesi, prototip aşamasında. Framework kullanılmadan
> (LangChain vb.) sade ve adım adım takip edilebilir kod hedeflendi.

## Özellikler

- Yüklenen datasheet'lere dayanarak doğal dilde soru-cevap
- Her cevapta kaynak gösterimi (hangi PDF, hangi sayfa)
- Sohbet geçmişi kaydı ve geri yükleme
- Birden fazla model/API key desteği - biri hata verirse otomatik diğerine geçer
- Cevaplara 👍/👎 geri bildirim; beğenilmeyenler etiket+not ile loglanır

## Gereksinimler

- Python 3.10+
- İnternet bağlantısı (ilk kurulumda embedding modeli iner, sorgularda Gemini API'ye erişim gerekir)
- Ücretsiz Google AI Studio API key

## Kurulum

1. Repoyu klonla ve klasöre gir

   ```bash
   git clone https://github.com/Barisgul78/Sensor-Datasheet-RAG-Asistan-.git
   cd Sensor-Datasheet-RAG-Asistan-
   ```

2. Sanal ortam oluştur ve etkinleştir (isteğe bağlı)

   Zorunlu değil - paketleri direkt sistem Python'ına da kurabilirsin.
   Sanal ortam sadece bu projenin paketlerini diğer projelerden izole tutar.

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # Linux/macOS:
   source .venv/bin/activate
   ```

3. Bağımlılıkları kur

   ```bash
   pip install -r requirements.txt
   ```

   `sentence-transformers` beraberinde PyTorch'u da indirir (~2 GB), ilk
   kurulum bu yüzden biraz uzun sürebilir.

4. API key'ini ayarla

   [Google AI Studio](https://aistudio.google.com/apikey)'dan ücretsiz bir
   API key al. Proje kökünde `.env` adında bir dosya oluştur, içine key'ini
   yaz:

   ```
   GOOGLE_API_KEY=senin-key-in
   ```

   Örnek ve açıklamalar için `.env.example` dosyasına bakabilirsin.

   **Key kod içine asla yazılmaz** - `.env` dosyası `.gitignore`'da olduğu
   için repoya gitmez. Birden fazla key eklemek istersen (kota dolunca
   otomatik diğerine geçilir) `GOOGLE_API_KEY_2`, `GOOGLE_API_KEY_3` diye
   devam edebilirsin.

5. Datasheet'lerini ekle

   `datasheets/` klasörü repoda boş gelir (içindeki PDF'ler üretici
   dökümanları olduğu için repoya dahil edilmez). Kendi PDF dosyalarını bu
   klasöre kopyala.

6. PDF'leri işle (embed et)

   ```bash
   python embed_kaydet.py
   ```

   Bu adım her PDF'i okuyup parçalara ayırır, embedding'e çevirir ve
   `chroma_db/` altında yerel vektör veritabanına yazar. Zaten işlenmiş
   PDF'ler otomatik atlanır, tekrar çalıştırmak güvenlidir.

## Çalıştırma

```bash
streamlit run app.py
```

Tarayıcı otomatik açılmazsa `http://localhost:8501` adresine git.

İlk açılışta embedding modeli belleğe yüklenene kadar (~10-30 saniye) arayüz
eksik/bozuk görünebilir (widget'lar yerine kırmızı hata kutuları, ikonlar düz
yazı). Sayfayı yenilemek (F5) yeterli - sonraki açılışlarda model zaten
yüklü olduğu için bu görünmez.

## Limitler ve bilinen kısıtlar

- **Ücretsiz API kotası**: Google AI Studio'nun ücretsiz katmanında dakika/gün
  başına istek sınırı var, güncel değerler zaman içinde değişebiliyor - kendi
  hesabındaki güncel limitleri [ai.google.dev/gemini-api/docs/rate-limits](https://ai.google.dev/gemini-api/docs/rate-limits)
  üzerinden kontrol et. Kota dolarsa sistem `.env`'deki sıradaki key'e, o da
  olmazsa yedek modele otomatik geçer (`llm_istemci.py`), ama tüm key'ler
  tükenirse sorgu hata verir.
- **Taranmış/resimli PDF**: pdfplumber sadece metin katmanı olan PDF'lerden
  metin çıkarabilir, OCR yapmaz - taranmış bir datasheet embed edilmeden
  atlanır.
- **Cevap kapsamı**: model sadece embed edilmiş datasheet'lerdeki bilgiye
  dayanarak cevap verir; aradığın bilgi hiçbir datasheet'te yoksa "bilgi
  bulunamadı" der, tahmin yürütmez.
- **İlk çalıştırma**: embedding modeli (~1 GB) HuggingFace'ten bir kereliğine
  iner, internet bağlantısı gerekir.
- **Ölçek**: bu bir POC/prototip. ChromaDB yerel dosya tabanlı ve tek
  kullanıcı için düşünüldü; çok kullanıcılı/sunucu kurulumu hedeflenmedi.

## Yeni datasheet ekleme

İki yoldan biriyle yapılabilir:

- **Arayüzden**: sol paneldeki "PDF yükle" kutusuna dosyayı sürükle, sonra
  "Verileri yenile" butonuna bas. İşlem uygulama içinde yapılır, terminale
  dönmene gerek yok.
- **Terminalden**: PDF'i `datasheets/` klasörüne kopyala, `python
  embed_kaydet.py` çalıştır.

## Proje yapısı

| Dosya | Görevi |
|---|---|
| `app.py` | Streamlit web arayüzü |
| `rag_sorgu.py` | Chunk arama + prompt kurma + cevap üretme akışı |
| `llm_istemci.py` | Gemini/Gemma API çağrısı, key/model fallback |
| `embed_kaydet.py` | PDF'leri işleyip ChromaDB'ye embedleme |
| `pdf_okuyucu.py` | PDF'den metin çıkarma ve chunk'lama |
| `sohbet_gecmisi.py` | Sohbetlerin diske kaydı/okunması |
| `geri_bildirim.py` | 👎 geri bildirimlerinin teşhis logu |

## Nasıl çalışır

1. PDF'ler sayfa sayfa okunup cümle sınırlarına göre parçalara (chunk) bölünür
2. Her chunk `intfloat/multilingual-e5-base` modeliyle embedding'e çevrilir
3. Sorulan soru da embed edilip ChromaDB'de cosine benzerliğine göre en
   yakın chunk'lar aranır (her PDF'ten ayrı ayrı, en yakın mesafeye göreceli
   bir payla dinamik sayıda chunk seçilir)
4. Bulunan chunk'lar kaynak (dosya + sayfa) etiketiyle birlikte bağlam
   olarak Gemma modeline gönderilir, cevap bu bağlama dayanarak üretilir

## Geri bildirim

Bir cevap 👎 alırsa, kullanıcıdan hata tipi (yanlış datasheet, eksik cevap,
uydurma bilgi vb.) ve kısa bir not istenir. Kayıt `geri_bildirim.jsonl`'e
soru, cevap, model ve o cevabı üreten chunk'ların dosya/sayfa/mesafe
bilgisiyle birlikte yazılır. Yeterince kayıt biriktiğinde bu dosya, hataların
retrieval mi (yanlış chunk bulma) yoksa üretim mi (chunk doğru ama model
yanlış kullanmış) kaynaklı olduğunu teşhis etmek için kullanılabilir.

## Sorun giderme

| Belirti | Sebep / çözüm |
|---|---|
| "ChromaDB koleksiyonu bulunamadı" | `python embed_kaydet.py` henüz çalıştırılmamış |
| "GOOGLE_API_KEY bulunamadı" | `.env` dosyası yok veya proje kökünde değil |
| İlk çalıştırma çok yavaş | Embedding modeli (~1 GB) HuggingFace'ten bir kereliğine iniyor |
| "metin çıkarılamadı, atlandı" uyarısı | Taranmış/resimli PDF - pdfplumber metin bulamıyor, OCR gerekir |
| İlk açılışta widget'lar yerine "Failed to fetch dynamically imported module" hatası, ikonların yazı olarak görünmesi, ham CSS metni | Embedding modeli ilk yüklenirken arayüzün JS parçaları inemiyor. **F5** yeterli, ikinci açılışlarda olmaz |
