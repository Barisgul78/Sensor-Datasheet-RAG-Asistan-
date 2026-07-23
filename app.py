"""
Streamlit web arayuzu: kullanicidan soru alir, RAG akisini (rag_sorgu.py)
calistirip cevabi ve kullanilan kaynaklari ekranda gosterir.
"""
import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from embed_kaydet import MODEL_ADI
from rag_sorgu import alakali_chunklari_bul, cevap_uret

load_dotenv()
API_KEY = os.environ.get("GOOGLE_API_KEY")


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


st.title("Sensör Datasheet RAG Asistanı")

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

soru = st.text_input("Sorunuzu yazın:")

if st.button("Sor") and soru:
    with st.spinner("Yanıt hazırlanıyor..."):
        chunklar, metadatalar, distanceler = alakali_chunklari_bul(soru, koleksiyon, model)
        cevap = cevap_uret(soru, chunklar, metadatalar, gemini_client)

    st.subheader("Cevap")
    st.markdown(cevap)

    with st.expander("Kullanılan kaynaklar"):
        for meta, dist in zip(metadatalar, distanceler):
            st.write(f"[{meta['kaynak']}] Sayfa {meta['sayfa']} - mesafe {dist:.4f}")
