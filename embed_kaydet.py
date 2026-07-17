"""
Metin chunk'larini embedding vektorlerine cevirip ChromaDB'ye kaydetme.
Amac: RAG akisinda benzerlik aramasi yapabilmek icin chunk'lari kalici
bir vektor veritabaninda saklamak.
"""
import chromadb
from sentence_transformers import SentenceTransformer

from pdf_okuyucu import pdf_metni_cikar, metni_parcala

# Cok dilli model secildi: datasheet Ingilizce ama sorular Turkce soruluyor.
# all-mpnet-base-v2 sadece Ingilizce oldugu icin Turkce soru - Ingilizce metin
# eslesmesi zayifti (alakasiz chunk'lar donuyordu).
MODEL_ADI = "paraphrase-multilingual-mpnet-base-v2"


def chunklari_kaydet(parcalar: list[str], koleksiyon) -> None:
    """Chunk'lari embed edip verilen ChromaDB koleksiyonuna kaydeder."""
    model = SentenceTransformer(MODEL_ADI)
    embeddingler = model.encode(parcalar).tolist()
    idler = [f"chunk_{i}" for i in range(len(parcalar))]

    koleksiyon.add(ids=idler, embeddings=embeddingler, documents=parcalar)


if __name__ == "__main__":
    metin = pdf_metni_cikar(r"datasheets/ornek.pdf")
    parcalar = metni_parcala(metin)

    # Veri diske kalici kaydedilsin diye PersistentClient kullanildi.
    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_or_create_collection("datasheet_chunks")

    chunklari_kaydet(parcalar, koleksiyon)
    print(f"{koleksiyon.count()} chunk ChromaDB'ye kaydedildi.")
