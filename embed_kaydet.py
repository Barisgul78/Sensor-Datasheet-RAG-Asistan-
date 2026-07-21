"""
Metin chunk'larini embedding vektorlerine cevirip ChromaDB'ye kaydetme.
Amac: RAG akisinda benzerlik aramasi yapabilmek icin chunk'lari kalici
bir vektor veritabaninda saklamak.
"""
import os

import chromadb
from sentence_transformers import SentenceTransformer

from pdf_okuyucu import pdf_metni_cikar, metni_parcala

# Cok dilli model secildi: datasheet Ingilizce ama sorular Turkce soruluyor.
# all-mpnet-base-v2 sadece Ingilizce oldugu icin Turkce soru - Ingilizce metin
# eslesmesi zayifti (alakasiz chunk'lar donuyordu).
MODEL_ADI = "paraphrase-multilingual-mpnet-base-v2"


def chunklari_kaydet(parcalar: list[str], metadata_listesi: list[dict], koleksiyon) -> None:
    """Chunk'lari embed edip verilen ChromaDB koleksiyonuna metadata'lariyla kaydeder."""
    model = SentenceTransformer(MODEL_ADI)
    embeddingler = model.encode(parcalar).tolist()
    idler = [f"chunk_{i}" for i in range(len(parcalar))]

    koleksiyon.add(ids=idler, embeddings=embeddingler, documents=parcalar, metadatas=metadata_listesi)


if __name__ == "__main__":
    PDF_YOLU = r"datasheets/ornek.pdf"
    sayfalar = pdf_metni_cikar(PDF_YOLU)

    # Chunk'lama sayfa sayfa yapiliyor: bir chunk birden fazla sayfaya
    # yayilmiyor, boylece her chunk'a dogru sayfa numarasi etiketlenebiliyor.
    parcalar = []
    metadata_listesi = []
    for sayfa_no, sayfa_metni in sayfalar:
        sayfa_parcalari = metni_parcala(sayfa_metni)
        parcalar.extend(sayfa_parcalari)
        metadata_listesi.extend(
            {"sayfa": sayfa_no, "kaynak": os.path.basename(PDF_YOLU)} for _ in sayfa_parcalari
        )

    # Veri diske kalici kaydedilsin diye PersistentClient kullanildi.
    client = chromadb.PersistentClient(path="./chroma_db")
    # cosine mesafe: L2'nin aksine vektor uzunlugunu degil yonunu (anlamsal
    # benzerligi) olcuyor, mesafe skorlari da 0-2 araligina sikisip yorumlanabilir oluyor.
    koleksiyon = client.get_or_create_collection(
        "datasheet_chunks", metadata={"hnsw:space": "cosine"}
    )

    chunklari_kaydet(parcalar, metadata_listesi, koleksiyon)
    print(f"{koleksiyon.count()} chunk ChromaDB'ye kaydedildi.")
