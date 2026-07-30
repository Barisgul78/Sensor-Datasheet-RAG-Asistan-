"""
RAG sorgu akisi: kullanicidan soru alir, ChromaDB'de en alakali chunk'lari
bulur, bunlari baglam olarak Gemini API'ye gonderip cevap alir.
"""
import sys

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from embed_kaydet import MODEL_ADI
from llm_istemci import api_keyleri_al, metin_uret

# .env dosyasindaki degiskenleri ortam degiskenlerine yukler
load_dotenv()

if not api_keyleri_al():
    raise SystemExit(
        "HATA: GOOGLE_API_KEY bulunamadi.\n"
        "Proje kokune .env dosyasi olustur, icine sunu yaz:\n"
        "GOOGLE_API_KEY=senin-key-in"
    )

# UI'da gosterilen ad -> API'ye gonderilen gercek model adi. Ilk eleman
# varsayilan/tercih edilen model, geri kalani sirayla yedek olarak denenir.
# Not: "gemma-4-31b-a4b-it" API'de yok (404 doner), gercek ad "gemma-4-31b-it" -
# bu adla canli test edildi, sorunsuz calisiyor.
MODELLER = {
    "gemma-4-26b-a4b-it": "Gemma 4 26B",
    "gemma-4-31b-it": "Gemma 4 31B",
}
VARSAYILAN_MODEL = next(iter(MODELLER))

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

    # Koleksiyon bos olabilir (orn. tum datasheet'ler arayuzden silinmis; silme
    # chunk'lari temizler ama koleksiyonun kendisini kaldirmaz). O durumda
    # dongu hic calismaz, tum_distanceler bos kalir ve asagidaki
    # distanceler[0] IndexError atardi. Bos uclu donuluyor, cagiran taraf
    # "hic chunk bulunamadi" durumunu kendi ele aliyor.
    if not tum_distanceler:
        return [], [], []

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
    model_adi: str = VARSAYILAN_MODEL,
    gecmis: list[dict] | None = None,
    tercih_edilen_key_index: int | None = None,
) -> tuple[str, str, list[str]]:
    """Chunk'lardan kaynak etiketli baglam olusturup Gemma'ya gonderir, (cevap, kullanilan_model, olaylar) dondurur.

    gecmis verilirse (onceki {"rol", "icerik"} mesajlari), takip sorularinda
    ("onun calisma sicakligi kac?" gibi) model onceki turu de goz onunde
    bulundurabilsin diye prompt'a eklenir. Retrieval'i etkilemez.

    model_adi ile secilen model veya API key hata verirse, llm_istemci
    MODELLER'daki diger key/modelleri sirayla dener; olaylar listesi bu
    denemelerden hangilerinin basarisiz oldugunu aciklar (bos ise ilk
    denemede basarili olunmus demektir), kullanilan_model ise cevabi
    gercekte hangi modelin urettigini soyler. tercih_edilen_key_index
    verilirse, .env'deki key'ler arasinda o key ilk denenir (fallback
    yine calisir, sadece deneme sirasini degistirir).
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

    yedekler = [m for m in MODELLER if m != model_adi]
    return metin_uret(
        prompt, model_adi, yedek_modeller=yedekler,
        tercih_edilen_key_index=tercih_edilen_key_index,
    )


if __name__ == "__main__":
    # Windows konsolu (cp1254 vb.) datasheet'teki bazi ozel unicode
    # karakterleri basarken cokebiliyordu, o yuzden utf-8'e zorlaniyor.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_collection("datasheet_chunks")

    model = SentenceTransformer(MODEL_ADI)

    soru = input("Sorunuzu yazin: ")

    chunklar, metadatalar, distanceler = alakali_chunklari_bul(soru, koleksiyon, model)
    print("BULUNAN CHUNKLAR (pdf, sayfa, mesafe):")
    for meta, dist in zip(metadatalar, distanceler):
        print(f"  [{meta['kaynak']}] Sayfa {meta['sayfa']} - mesafe {dist:.4f}")

    cevap, kullanilan_model, olaylar = cevap_uret(soru, chunklar, metadatalar)
    for olay in olaylar:
        print("UYARI:", olay)
    print(f"\nCevap ({kullanilan_model}):", cevap)
