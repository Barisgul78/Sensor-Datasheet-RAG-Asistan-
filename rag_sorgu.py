"""
RAG sorgu akisi: kullanicidan soru alir, ChromaDB'de en alakali chunk'lari
bulur, bunlari baglam olarak Gemini API'ye gonderip cevap alir.
"""
import os
import sys

import chromadb
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from embed_kaydet import MODEL_ADI

# .env dosyasindaki degiskenleri ortam degiskenlerine yukler
load_dotenv()

API_KEY = os.environ.get("GOOGLE_API_KEY")

if not API_KEY:
    raise SystemExit(
        "HATA: GOOGLE_API_KEY bulunamadi.\n"
        "Proje kokune .env dosyasi olustur, icine sunu yaz:\n"
        "GOOGLE_API_KEY=senin-key-in"
    )

# main.py ile ayni model kullaniliyor (500 hatasi yasanan buyuk modelin
# yerine gecen kucuk, stabil model).
GEMMA_MODEL_ADI = "gemma-4-26b-a4b-it"


def alakali_chunklari_bul(soru: str, koleksiyon, model: SentenceTransformer, n_sonuc: int = 8) -> list[str]:
    """Soruyu embed edip ChromaDB'de en yakin n_sonuc chunk'i dondurur."""
    soru_embedding = model.encode([soru]).tolist()
    sonuc = koleksiyon.query(query_embeddings=soru_embedding, n_results=n_sonuc)
    return sonuc["documents"][0]


if __name__ == "__main__":
    # Windows konsolu (cp1254 vb.) datasheet'teki bazi ozel unicode
    # karakterleri basarken cokebiliyordu, o yuzden utf-8'e zorlaniyor.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_collection("datasheet_chunks")

    model = SentenceTransformer(MODEL_ADI)
    gemini_client = genai.Client(api_key=API_KEY)

    soru = input("Sorunuzu yazin: ")

    chunklar = alakali_chunklari_bul(soru, koleksiyon, model)
    print("BULUNAN CHUNKLAR:\n", chunklar)   # <-- bunu ekle
    baglam = "\n\n".join(chunklar)

    prompt = f"""Asagidaki baglami kullanarak soruyu yanitla:

Baglam:
{baglam}

Soru: {soru}"""

    response = gemini_client.models.generate_content(
        model=GEMMA_MODEL_ADI,
        contents=prompt,
    )

    print("\nCevap:", response.text)
