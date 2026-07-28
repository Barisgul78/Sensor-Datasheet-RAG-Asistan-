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

# Dinamik top-k ayarlari: sabit n_sonuc yerine mesafe esigine gore degisken
# sayida chunk donduruluyor, dogru chunk sabit siranin disinda kalirsa
# (orn. 9. veya 10. sirada) kaybolmasin diye.
PER_KAYNAK_K = 5  # her PDF'ten ayri ayri cekilecek en yakin chunk sayisi
# Sabit bir mesafe esigi (orn. 0.55) sorudan soruya degisen mesafe dagilimina
# uymuyordu - bazi sorularda en yakin chunk 0.14, bazisinda 0.30 civarinda
# olabiliyor, sabit esik ya hicbir sey elemiyor ya da alakali chunk'i eliyordu.
# Bunun yerine MARJ, en yakin chunk'in mesafesine goreceli bir pay ekliyor.
MARJ = 0.03  # en yakin chunk'in mesafesine eklenecek pay (dusuk = siki elenir)
MIN_CHUNK = 20 # esik hic chunk gecirmezse yine de en yakin bu kadari alinir
MAX_CHUNK = 25  # esigi gecen chunk cok fazlaysa baglam sismesin diye bu kadara kirpilir

# Takip sorularinda ("onun besleme voltaji kac?" gibi) onceki soru-cevabi
# modele gostermek icin son kac mesaj prompt'a eklenecek (2 tur = 4 mesaj).
# Retrieval'a dahil edilmiyor, sadece Gemma'nin gordugu prompt'a ekleniyor.
SOHBET_GECMISI_UZUNLUGU = 4


def kaynak_listesi_al(koleksiyon) -> list[str]:
    """Koleksiyondaki tum benzersiz PDF (kaynak) adlarini dondurur."""
    tum_metadatalar = koleksiyon.get(include=["metadatas"])["metadatas"]
    return sorted({meta["kaynak"] for meta in tum_metadatalar})


def alakali_chunklari_bul(soru: str, koleksiyon, model: SentenceTransformer):
    """Soruyu embed edip ChromaDB'de mesafe esigine gore degisken sayida chunk dondurur.

    Tek ortak havuz yerine her PDF'ten ayri ayri en yakin PER_KAYNAK_K chunk
    cekilip birlestiriliyor. Aksi halde chunk sayisi fazla olan bir PDF (orn.
    85 chunk'lik bir manuel) ortak havuzun buyuk kismini kaplayip chunk sayisi
    az olan bir PDF'in (orn. 7 chunk'lik bir datasheet) tek alakali chunk'ini
    disarida birakabiliyor - bu gercekten yasandi ve dogru cevap kayboluyordu.
    Birlestirilen havuz mesafeye gore siralanip esik/MIN_CHUNK/MAX_CHUNK
    mantigi ayni sekilde uygulanir.
    """
    # e5 modeli "query: " onekiyle egitildi - passage onekiyle simetrik,
    # olmadan embedding kalitesi dusuyor (modelin kendi kurali).
    soru_embedding = model.encode(["query: " + soru]).tolist()

    tum_chunklar, tum_metadatalar, tum_distanceler = [], [], []
    for kaynak in kaynak_listesi_al(koleksiyon):
        sonuc = koleksiyon.query(
            query_embeddings=soru_embedding, n_results=PER_KAYNAK_K, where={"kaynak": kaynak}
        )
        tum_chunklar.extend(sonuc["documents"][0])
        tum_metadatalar.extend(sonuc["metadatas"][0])
        tum_distanceler.extend(sonuc["distances"][0])

    sirali = sorted(zip(tum_distanceler, tum_chunklar, tum_metadatalar), key=lambda x: x[0])
    distanceler = [d for d, _, _ in sirali]
    chunklar = [c for _, c, _ in sirali]
    metadatalar = [m for _, _, m in sirali]

    # Esik, en yakin chunk'in mesafesine goreceli (en_yakin + MARJ). Esik
    # hicbir chunk'i gecirmezse (olamaz normalde, en yakin chunk her zaman
    # kendi esigini gecer) yine de MIN_CHUNK kadari aliniyor guvenlik icin.
    en_yakin = distanceler[0]
    esik_altinda_sayisi = sum(1 for d in distanceler if d <= en_yakin + MARJ)
    kesim = esik_altinda_sayisi if esik_altinda_sayisi > 0 else MIN_CHUNK
    kesim = min(kesim, MAX_CHUNK, len(distanceler))

    return chunklar[:kesim], metadatalar[:kesim], distanceler[:kesim]


def cevap_uret(
    soru: str,
    chunklar: list[str],
    metadatalar: list[dict],
    gemini_client,
    gecmis: list[dict] | None = None,
) -> str:
    """Chunk'lardan kaynak etiketli baglam olusturup Gemma'ya gonderir, cevap metnini dondurur.

    gecmis verilirse (onceki {"rol", "icerik"} mesajlari), takip sorularinda
    ("onun calisma sicakligi kac?" gibi) model onceki turu de goz onunde
    bulundurabilsin diye prompt'a eklenir. Retrieval'i etkilemez.
    """
    # Her chunk "Kaynak N (dosya.pdf, Sayfa X)" etiketiyle veriliyor ki model
    # hangi bilginin hangi PDF'ten geldigini ayirt edebilsin ve birden fazla
    # kaynagi/PDF'i birlikte degerlendirebilsin.
    baglam = "\n\n".join(
        f"Kaynak {i + 1} ({meta['kaynak']}, Sayfa {meta['sayfa']}):\n{chunk}"
        for i, (chunk, meta) in enumerate(zip(chunklar, metadatalar))
    )

    gecmis_blogu = ""
    if gecmis:
        son_gecmis = gecmis[-SOHBET_GECMISI_UZUNLUGU:]
        gecmis_metni = "\n".join(
            f"{'Kullanici' if m['rol'] == 'user' else 'Asistan'}: {m['icerik']}"
            for m in son_gecmis
        )
        gecmis_blogu = f"""Onceki konusma (baglam icin, yeni soruyu buna gore degerlendir):
{gecmis_metni}

"""

    prompt = f"""Asagidaki kaynaklari kullanarak soruyu yanitla. Cevap birden
fazla kaynaktan gelen bilgiyi birlestirmeyi gerektirebilir; tum kaynaklari
dikkatlice incele ve ilgili tum bilgiyi cevaba dahil et. Bir tabloda birden
fazla ornek/satir varsa, hangisinin soruyla eslestigini acikca belirt.

Farkli cumle/bolumlerdeki bilgileri sebep-sonuc veya baglacla ("bu nedenle",
"bu yuzden") birlestirme - kaynakta acikca yazmiyorsa baglantiyi kurma. Ayni
konuda birden fazla farkli sayisal esik varsa, bunlari ayri ayri sun; hicbirini
digerinin sebebi/sonucu gibi sunma veya birlestirip yeni bir aralik turetme.
Kaynakta hic gecmeyen sayi/deger/esik uretme veya var olan sayilari birlestirip
yeni bir sonuc turetme. Kaynakta yoksa "bu bilgi kaynaklarda yok" de.

Cevap icinde "Kaynak 1", "Kaynak 14" gibi numarali etiketlere ASLA yer verme -
bunlar sadece asagidaki baglami sana ayirt ettirmek icin ic kullanim
etiketleridir, kullaniciya gosterilmiyor. Bir kaynaktan bahsetmen gerekirse
PDF dosya adini kullan (orn. "GS+7CO datasheet'ine gore...").

{gecmis_blogu}{baglam}

Soru: {soru}"""

    response = gemini_client.models.generate_content(
        model=GEMMA_MODEL_ADI,
        contents=prompt,
    )
    return response.text


if __name__ == "__main__":
    # Windows konsolu (cp1254 vb.) datasheet'teki bazi ozel unicode
    # karakterleri basarken cokebiliyordu, o yuzden utf-8'e zorlaniyor.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_collection("datasheet_chunks")

    model = SentenceTransformer(MODEL_ADI)
    gemini_client = genai.Client(api_key=API_KEY)

    soru = input("Sorunuzu yazin: ")

    chunklar, metadatalar, distanceler = alakali_chunklari_bul(soru, koleksiyon, model)
    print("BULUNAN CHUNKLAR (pdf, sayfa, mesafe):")
    for meta, dist in zip(metadatalar, distanceler):
        print(f"  [{meta['kaynak']}] Sayfa {meta['sayfa']} - mesafe {dist:.4f}")

    cevap = cevap_uret(soru, chunklar, metadatalar, gemini_client)
    print("\nCevap:", cevap)
