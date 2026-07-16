# Proje: Sensör Datasheet RAG Asistanı
## Amaç
Gaz dedektörü sensör datasheet'lerini (PDF) bir RAG sistemine yükleyip,
doğal dilde soru-cevap yapabilen bir web arayüzü geliştirmek.
## Kullanılan Teknolojiler
- Python 3.x
- pdfplumber (PDF metin çıkarma)
- sentence-transformers (embedding, yerel/ücretsiz)
- ChromaDB (vektör veritabanı, dosya tabanlı)
- Google AI Studio API + Gemma 4 modeli (ücretsiz kota, açık ağırlıklı model)
- Streamlit (web arayüzü)
## Kod Stili Kuralları
- Basit ve okunabilir kod, gereksiz abstraction yok (LangChain gibi
framework'ler KULLANILMAYACAK — öğrenme amaçlı proje)
- Her fonksiyon için kısa docstring
- Kod üretirken kısa bir açıklama da ekle: ne yapıyor, neden bu yöntem seçildi
## Not
Bu bir stajyer öğrenme projesi. Kod üretilirken karmaşık/ileri seviye
optimizasyonlar yerine anlaşılır, adım adım takip edilebilir çözümler tercih et