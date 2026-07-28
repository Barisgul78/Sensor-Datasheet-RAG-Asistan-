"""
Streamlit web arayuzu: sohbet tarzinda soru-cevap, sidebar'da yuklu
datasheet listesi ve yeni PDF ekleme kutusu.
"""
import glob
import os
import re

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from embed_kaydet import (
    DATASHEET_KLASORU,
    MODEL_ADI,
    chunklari_kaydet,
    datasheet_sil,
    pdf_isle,
    pdf_islendi_mi,
)
from rag_sorgu import (
    GEMMA_MODEL_ADI,
    MARJ,
    PER_KAYNAK_K,
    alakali_chunklari_bul,
    cevap_uret,
    kaynak_listesi_al,
)

load_dotenv()
API_KEY = os.environ.get("GOOGLE_API_KEY")

st.set_page_config(page_title="Sensör Datasheet RAG Asistanı", layout="wide")

# Model "bu bilgi kaynaklarda yok" cumlesini her zaman ayni sekilde kurmuyor
# ("bulunmamaktadir", "bulunamamaktadir" gibi varyantlar da kullanabiliyor).
# Tek sabit string yerine bu kaliplari da yakalayan bir regex kullaniliyor,
# aksi halde uyari kutusu yerine alakasiz kaynak listesi gosteriliyordu.
YOK_KALIBI = re.compile(r"kaynaklar\w*\s+(yok|bulunmamaktad[ıi]r|bulunamamaktad[ıi]r|mevcut değil)", re.IGNORECASE)


@st.cache_resource
def kaynaklari_yukle():
    """ChromaDB koleksiyonunu, embedding modelini ve Gemini client'i bir kere yukler.

    Streamlit her etkilesimde script'i bastan calistirdigi icin, agir
    kaynaklarin (model, DB baglantisi) tekrar tekrar yuklenmemesi icin
    cache'leniyor.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_collection("datasheet_chunks")
    model = SentenceTransformer(MODEL_ADI)
    gemini_client = genai.Client(api_key=API_KEY)
    return koleksiyon, model, gemini_client


def yuklenen_pdfi_kaydet(uploaded_file) -> str:
    """Yuklenen PDF'i datasheets/ klasorune yazar, kaydedilen yolu dondurur.

    Otomatik embed yapmiyor: embed islemi model inference gerektirdigi icin
    yavas, bu yuzden kullanici embed_kaydet.py'yi ayrica calistiriyor.
    """
    hedef_yol = os.path.join(DATASHEET_KLASORU, uploaded_file.name)
    with open(hedef_yol, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return hedef_yol


def chunk_sayisi_al(koleksiyon, kaynak: str) -> int:
    """Verilen PDF'e ait ChromaDB'deki chunk sayisini dondurur."""
    return len(koleksiyon.get(where={"kaynak": kaynak})["ids"])


def yeni_pdfleri_isle(koleksiyon, model) -> list[str]:
    """datasheets/ klasorundeki henuz embed edilmemis PDF'leri isleyip koleksiyona ekler.

    embed_kaydet.py'yi ayri bir process olarak calistirmak yerine ayni
    Streamlit process'inin cache'lenmis koleksiyon/model nesnelerini kullanir.
    Boylece iki ayri process'in ayni chroma_db'ye erisip birbirinin cache'ini
    bayatlatmasi (ve "Error finding id" hatasi) hic olusmaz.
    """
    atlanan = []
    pdf_yollari = sorted(glob.glob(os.path.join(DATASHEET_KLASORU, "*.pdf")))
    for pdf_yolu in pdf_yollari:
        dosya_adi = os.path.basename(pdf_yolu)
        if pdf_islendi_mi(koleksiyon, dosya_adi):
            continue

        parcalar, metadata_listesi = pdf_isle(pdf_yolu)
        if not parcalar:
            atlanan.append(dosya_adi)
            continue

        id_onek = os.path.splitext(dosya_adi)[0]
        chunklari_kaydet(parcalar, metadata_listesi, koleksiyon, model, id_onek)
    return atlanan


if not API_KEY:
    st.error("GOOGLE_API_KEY bulunamadı. Proje köküne .env dosyası oluşturup içine "
              "GOOGLE_API_KEY=senin-key-in yazmalısın.")
    st.stop()

try:
    koleksiyon, model, gemini_client = kaynaklari_yukle()
except Exception:
    st.error("ChromaDB koleksiyonu bulunamadı. Önce `python embed_kaydet.py` "
              "çalıştırılıp PDF'ler işlenmeli.")
    st.stop()

if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []
if "silinecek_dosya" not in st.session_state:
    st.session_state.silinecek_dosya = None

with st.sidebar:
    st.markdown("**Sensör Datasheet RAG**")
    st.caption("Stajyer Projesi · POC")
    st.divider()

    st.subheader("Yeni datasheet ekle")
    yuklenen = st.file_uploader("PDF yükle", type="pdf", label_visibility="collapsed")
    if yuklenen is not None:
        yuklenen_pdfi_kaydet(yuklenen)
        st.info(f"'{yuklenen.name}' kaydedildi. Embedlemek için "
                 "'🔄 Verileri yenile' butonuna basın.")

    if st.button("🔄 Verileri yenile"):
        with st.spinner("Yeni PDF'ler embedleniyor..."):
            atlanan = yeni_pdfleri_isle(koleksiyon, model)
        for dosya_adi in atlanan:
            st.warning(f"{dosya_adi}: metin çıkarılamadı (taranmış/resimli PDF "
                        "olabilir), atlandı.")
        # st.rerun() gerekmiyor: script zaten devam edip asagidaki datasheet
        # listesini ayni calisma icinde guncel veriyle basiyor.
    st.divider()

    kaynaklar = kaynak_listesi_al(koleksiyon)
    st.subheader(f"Yüklü datasheet'ler ({len(kaynaklar)})")
    for kaynak in kaynaklar:
        with st.container(border=True):
            sol, sag = st.columns([5, 1])
            with sol:
                st.markdown(f"**{kaynak}**")
                st.caption(f"{chunk_sayisi_al(koleksiyon, kaynak)} chunk")
            with sag:
                if st.button("×", key=f"sil_{kaynak}"):
                    st.session_state.silinecek_dosya = kaynak
                    st.rerun()

            # Onay adimi: yanlislikla tiklamaya karsi, silme direkt
            # calismiyor, once "emin misin" sorulup ayri butonla onaylatiliyor.
            if st.session_state.silinecek_dosya == kaynak:
                st.warning(f"'{kaynak}' silinsin mi? Bu işlem geri alınamaz.")
                onay, vazgec = st.columns(2)
                with onay:
                    if st.button("Evet, sil", key=f"onay_{kaynak}"):
                        datasheet_sil(koleksiyon, kaynak)
                        st.session_state.silinecek_dosya = None
                        st.rerun()
                with vazgec:
                    if st.button("Vazgeç", key=f"vazgec_{kaynak}"):
                        st.session_state.silinecek_dosya = None
                        st.rerun()
    st.divider()

    st.subheader("Ayarlar")
    st.caption(f"Model: **{GEMMA_MODEL_ADI}**")
    st.caption("Vektör DB: **ChromaDB**")
    st.caption(f"Getirilen chunk: **Dinamik** (PDF başına en fazla {PER_KAYNAK_K}, "
                f"mesafe payı en yakın + {MARJ})")

    st.caption("v0.1 · production-ready değil, prototip")

st.title("Sensör Datasheet Asistanı")
st.caption("Yüklü datasheet'lere dayanarak doğal dilde soru sorun. Cevaplar yalnızca "
            "yüklenen dokümanlardaki bilgiye dayanır.")

for mesaj in st.session_state.mesajlar:
    with st.chat_message(mesaj["rol"]):
        st.markdown(mesaj["icerik"])
        if mesaj.get("en_yakin"):
            st.caption("🎯 Muhtemel kaynak: " + ", ".join(mesaj["en_yakin"]))
        if mesaj.get("kaynaklar"):
            with st.expander(f"📎 Kaynaklar ({len(mesaj['kaynaklar'])})"):
                for kaynak in mesaj["kaynaklar"]:
                    st.caption(f"**{kaynak['dosya']}** · sayfa {kaynak['sayfa']}")
        if mesaj.get("uyari"):
            st.warning("Bu bilgi yüklenen datasheet'lerde bulunamadı.")

soru = st.chat_input("Sensör hakkında bir soru sorun (örn. \"LMP91000'in besleme voltajı nedir?\")")

if soru:
    # Yeni soru eklenmeden onceki gecmis ayri alinir - yoksa cevap_uret'e
    # gonderilen gecmise anlik soru da karisip tekrar etmis olur. Son kac
    # mesajin kullanilacagina cevap_uret kendi icinde karar veriyor.
    onceki_gecmis = list(st.session_state.mesajlar)
    st.session_state.mesajlar.append({"rol": "user", "icerik": soru})
    with st.chat_message("user"):
        st.markdown(soru)

    with st.chat_message("assistant"):
        with st.spinner("Yanıt hazırlanıyor..."):
            chunklar, metadatalar, distanceler = alakali_chunklari_bul(soru, koleksiyon, model)
            cevap = cevap_uret(soru, chunklar, metadatalar, gemini_client, gecmis=onceki_gecmis)

        st.markdown(cevap)

        # Model "kaynaklarda yok" derse kaynak kutusu yerine uyari gosteriliyor.
        uyari = bool(YOK_KALIBI.search(cevap))
        yeni_mesaj = {"rol": "assistant", "icerik": cevap, "uyari": uyari}

        if uyari:
            st.warning("Bu bilgi yüklenen datasheet'lerde bulunamadı.")
        else:
            # metadatalar mesafeye gore artan sirada geldigi icin ilk farkli
            # 3 dosya adi, cevaba en cok katki veren kaynaklari gosteriyor.
            en_yakin_dosyalar = []
            for meta in metadatalar:
                if meta["kaynak"] not in en_yakin_dosyalar:
                    en_yakin_dosyalar.append(meta["kaynak"])
                if len(en_yakin_dosyalar) == 3:
                    break
            yeni_mesaj["en_yakin"] = en_yakin_dosyalar
            st.caption("🎯 Muhtemel kaynak: " + ", ".join(en_yakin_dosyalar))

            # Her chunk (dolayisiyla her meta) ayri satir basmak yerine ayni
            # dosyanin farkli sayfalarini tek satirda birlestiriyoruz -
            # expander basligindaki sayi chunk sayisi degil benzersiz dosya sayisi olsun.
            kaynak_sayfalari = {}
            for meta in metadatalar:
                kaynak_sayfalari.setdefault(meta["kaynak"], set()).add(meta["sayfa"])

            kaynaklar_listesi = [
                {
                    "dosya": dosya,
                    "sayfa": ", ".join(
                        sorted(sayfalar, key=lambda s: int(s.split("-")[0]) if s != "?" else 9999)
                    ),
                }
                for dosya, sayfalar in kaynak_sayfalari.items()
            ]
            yeni_mesaj["kaynaklar"] = kaynaklar_listesi
            with st.expander(f"📎 Kaynaklar ({len(kaynaklar_listesi)})"):
                for kaynak in kaynaklar_listesi:
                    st.caption(f"**{kaynak['dosya']}** · sayfa {kaynak['sayfa']}")

    st.session_state.mesajlar.append(yeni_mesaj)
