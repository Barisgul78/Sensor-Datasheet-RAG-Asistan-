"""
Metin chunk'larini embedding vektorlerine cevirip ChromaDB'ye kaydetme.
Amac: RAG akisinda benzerlik aramasi yapabilmek icin chunk'lari kalici
bir vektor veritabaninda saklamak.
"""
import os

import chromadb
from sentence_transformers import SentenceTransformer

from pdf_okuyucu import (
    birlesik_metin_olustur,
    isaretleri_temizle,
    metni_parcala,
    pdf_metni_cikar,
    sayfa_araligi_bul,
)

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

    # Tum sayfalar [PAGE_N] isaretleriyle tek metinde birlestirilip chunk'lama
    # dokuman genelinde yapiliyor: bir konu/tablo iki sayfaya yayilsa bile
    # sayfa sinirinda zorla kesilmiyor. Sayfa numarasi, chunk icindeki
    # isaretlerden sonradan cikariliyor (tek sayfa "10", aralik "10-11").
    birlesik = birlesik_metin_olustur(sayfalar)
    ham_parcalar = metni_parcala(birlesik)

    parcalar = [isaretleri_temizle(p) for p in ham_parcalar]
    metadata_listesi = [
        {"sayfa": sayfa_araligi_bul(p), "kaynak": os.path.basename(PDF_YOLU)} for p in ham_parcalar
    ]

    # Veri diske kalici kaydedilsin diye PersistentClient kullanildi.
    client = chromadb.PersistentClient(path="./chroma_db")
    # cosine mesafe: L2'nin aksine vektor uzunlugunu degil yonunu (anlamsal
    # benzerligi) olcuyor, mesafe skorlari da 0-2 araligina sikisip yorumlanabilir oluyor.
    koleksiyon = client.get_or_create_collection(
        "datasheet_chunks", metadata={"hnsw:space": "cosine"}
    )

    chunklari_kaydet(parcalar, metadata_listesi, koleksiyon)
    print(f"{koleksiyon.count()} chunk ChromaDB'ye kaydedildi.")
