"""
Metin chunk'larini embedding vektorlerine cevirip ChromaDB'ye kaydetme.
Amac: RAG akisinda benzerlik aramasi yapabilmek icin chunk'lari kalici
bir vektor veritabaninda saklamak.
"""
import glob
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
# mpnet modelinden e5'e gecildi: buyuk/cok konulu datasheet'lerde (85 chunk)
# tablo/hex icerikli chunk'lar duz anlatim cumlelerine gore dusuk puanlanip
# top-5'e giremiyordu (gercek chroma_db + embedding testiyle olculdu, rank
# 10-49). e5 modeli 6 test sorusunun 4'unu top-5'e sokuyor.
MODEL_ADI = "intfloat/multilingual-e5-base"

# Tum PDF'ler bu klasorde toplanir, script klasoru tarayip hepsini isler.
DATASHEET_KLASORU = "./datasheets"


def pdf_islendi_mi(koleksiyon, dosya_adi: str) -> bool:
    """Verilen dosya adina ait chunk koleksiyonda var mi kontrol eder.

    Script birden fazla kez calistirilabilsin diye (klasore yeni PDF
    eklendikce) zaten islenmis PDF'ler tekrar embed edilip zaman
    kaybettirmesin ve duplicate chunk olusmasin.
    """
    sonuc = koleksiyon.get(where={"kaynak": dosya_adi}, limit=1)
    return len(sonuc["ids"]) > 0


def pdf_isle(pdf_yolu: str) -> tuple[list[str], list[dict]]:
    """Tek bir PDF'i okuyup temizlenmis chunk'lara ve metadata'larina cevirir."""
    dosya_adi = os.path.basename(pdf_yolu)
    sayfalar = pdf_metni_cikar(pdf_yolu)

    # Tum sayfalar [PAGE_N] isaretleriyle tek metinde birlestirilip chunk'lama
    # dokuman genelinde yapiliyor: bir konu/tablo iki sayfaya yayilsa bile
    # sayfa sinirinda zorla kesilmiyor. Sayfa numarasi, chunk icindeki
    # isaretlerden sonradan cikariliyor (tek sayfa "10", aralik "10-11").
    birlesik = birlesik_metin_olustur(sayfalar)
    ham_parcalar = metni_parcala(birlesik)

    parcalar = [isaretleri_temizle(p) for p in ham_parcalar]
    metadata_listesi = [
        {"sayfa": sayfa_araligi_bul(p), "kaynak": dosya_adi} for p in ham_parcalar
    ]
    return parcalar, metadata_listesi


def chunklari_kaydet(
    parcalar: list[str], metadata_listesi: list[dict], koleksiyon, model, id_onek: str
) -> None:
    """Chunk'lari embed edip verilen ChromaDB koleksiyonuna metadata'lariyla kaydeder.

    id_onek chunk id'lerinin basina eklenir (PDF dosya adindan turetilir).
    Onek olmasa iki farkli PDF de "chunk_0, chunk_1, ..." uretip birbirinin
    id'sinin ustune yazardi; onek ile her PDF'in id'leri kendine ozel olur.
    """
    # e5 modeli "passage: " onekiyle egitildi - dokuman parcalari icin bu onek
    # gerekli, aksi halde embedding kalitesi dusuyor (modelin kendi kurali).
    embeddingler = model.encode(["passage: " + p for p in parcalar]).tolist()
    idler = [f"{id_onek}_chunk_{i}" for i in range(len(parcalar))]

    koleksiyon.add(ids=idler, embeddings=embeddingler, documents=parcalar, metadatas=metadata_listesi)


def datasheet_sil(koleksiyon, dosya_adi: str) -> None:
    """Verilen PDF'e ait chunk'lari ChromaDB'den ve dosyayi datasheets/ klasorunden siler.

    Ikisi birden silinmezse tutarsizlik olur: sadece chunk silinirse
    "Verileri yenile" dosyayi tekrar bulup embed eder, sadece dosya silinirse
    ChromaDB'de artik var olmayan PDF'e ait "hayalet" chunk'lar kalir.
    """
    koleksiyon.delete(where={"kaynak": dosya_adi})
    dosya_yolu = os.path.join(DATASHEET_KLASORU, dosya_adi)
    if os.path.exists(dosya_yolu):
        os.remove(dosya_yolu)


if __name__ == "__main__":
    # Veri diske kalici kaydedilsin diye PersistentClient kullanildi.
    client = chromadb.PersistentClient(path="./chroma_db")
    # cosine mesafe: L2'nin aksine vektor uzunlugunu degil yonunu (anlamsal
    # benzerligi) olcuyor, mesafe skorlari da 0-2 araligina sikisip yorumlanabilir oluyor.
    koleksiyon = client.get_or_create_collection(
        "datasheet_chunks", metadata={"hnsw:space": "cosine"}
    )
    model = SentenceTransformer(MODEL_ADI)

    # Klasor repoda .gitkeep ile geliyor ama silinmis/tasinmis olabilir -
    # yoksa glob patlamaz ama asagidaki "bulunamadi" mesaji kafa karistirir.
    os.makedirs(DATASHEET_KLASORU, exist_ok=True)

    pdf_yollari = sorted(glob.glob(os.path.join(DATASHEET_KLASORU, "*.pdf")))
    if not pdf_yollari:
        print(f"{DATASHEET_KLASORU} klasorunde PDF bulunamadi.")

    for pdf_yolu in pdf_yollari:
        dosya_adi = os.path.basename(pdf_yolu)

        if pdf_islendi_mi(koleksiyon, dosya_adi):
            print(f"[ATLANDI] {dosya_adi} zaten islenmis.")
            continue

        parcalar, metadata_listesi = pdf_isle(pdf_yolu)
        if not parcalar:
            # Taranmis/resimli PDF'lerde pdfplumber metin cikaramayabiliyor.
            # Bos chunk listesiyle embed cagirmak ChromaDB'de hataya yol acip
            # tum batch'i durdurur, o yuzden burada atlayip devam ediyoruz.
            print(f"[HATA] {dosya_adi}: metin cikarilamadi (taranmis/resimli PDF olabilir), atlaniyor.")
            continue

        id_onek = os.path.splitext(dosya_adi)[0]
        chunklari_kaydet(parcalar, metadata_listesi, koleksiyon, model, id_onek)
        print(f"[EKLENDI] {dosya_adi}: {len(parcalar)} chunk kaydedildi.")

    print(f"Toplam {koleksiyon.count()} chunk ChromaDB'de.")
