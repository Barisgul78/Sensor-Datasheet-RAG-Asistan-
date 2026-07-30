"""
Streamlit web arayuzu: sohbet tarzinda soru-cevap, sidebar'da yuklu
datasheet listesi ve yeni PDF ekleme kutusu.
"""
import glob
import os
import re
from datetime import datetime

import chromadb
import streamlit as st
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from embed_kaydet import (
    DATASHEET_KLASORU,
    MODEL_ADI,
    chunklari_kaydet,
    datasheet_sil,
    pdf_isle,
    pdf_islendi_mi,
)
from geri_bildirim import ETIKETLER, geri_bildirim_kaydet
from llm_istemci import api_keyleri_al
from rag_sorgu import (
    MARJ,
    MODELLER,
    PER_KAYNAK_K,
    VARSAYILAN_MODEL,
    alakali_chunklari_bul,
    cevap_uret,
    kaynak_listesi_al,
)
from sohbet_gecmisi import sohbet_kaydet, sohbet_listesi_al, sohbet_sil, sohbet_yukle

# override=True: .env'de key degistirilip sadece soru sorularak (process
# yeniden baslatilmadan) rerun tetiklendiginde de yeni degerler okunsun -
# aksi halde eski, process baslarken yuklenmis key'ler kullanilmaya devam eder.
load_dotenv(override=True)

st.set_page_config(page_title="Sensör Datasheet RAG Asistanı", layout="wide")

# Sidebar dikey flex yapiliyor ki footer (v0.1 ...) icerik ne kadar uzun
# olursa olsun en alta yapissin - mockup'taki gibi.
st.markdown(
    """
    <style>
    /* Streamlit'in ana icerik alani ustte varsayilan olarak buyuk bir bosluk
       birakiyor (~6rem); baslik daha yukarida gorunsun diye kucultuluyor.
       Not: bu testid Streamlit surumune gore degisiyor (1.60.0'da
       "stMainBlockContainer" - eski surumlerde "stAppViewBlockContainer"
       idi, bu yuzden ilk denemede hic etki etmemisti). */
    div[data-testid="stMainBlockContainer"] {
        padding-top: 1rem;
    }

    section[data-testid="stSidebar"] > div:first-child {
        display: flex;
        flex-direction: column;
        min-height: 100vh;
    }
    div[data-testid="stSidebarUserContent"] {
        display: flex;
        flex-direction: column;
        flex: 1;
    }
    .sidebar-footer {
        margin-top: auto;
    }

    /* Bos sohbet ekrani: ikon + baslik + aciklama + oneri etiketleri ortalaniyor.
       Streamlit'in kendi eleman sarmalayicilari (stMarkdown, stCaption vb.)
       text-align:left'i miras alinandan daha yuksek oncelikle set ediyor,
       bu yuzden sadece ust container'a degil tum alt elemanlara da
       text-align:center uygulamak gerekiyor. */
    .st-key-bos_ekran, .st-key-bos_ekran * {
        text-align: center;
    }
    .st-key-bos_ekran {
        margin-top: 48px;
    }
    .st-key-bos_ekran_ikon {
        font-size: 40px;
        opacity: 0.6;
    }

    /* Sohbet gecmisi listesi: butonlar varsayilan olarak ortali metin
       kullaniyor, liste gorunumu icin sola yaslamak gerekiyor. */
    .st-key-sohbet_listesi button {
        justify-content: flex-start;
    }

    /* Datasheet paneli (st.dialog) sagdan acilan tam yukseklik panele donusuyor.
       [data-testid="stDialog"] aslinda tam ekran kaplayan, iceriği flex ile
       ortalayan overlay'in kendisi; gercek panel onun tek alt elemani.
       Bu yuzden overlay'i saga yasliyoruz, alt elemani da tam yukseklik
       yapiyoruz. Streamlit'in ic DOM'una bagli - surum yukseltmesinde
       bozulursa dialog varsayilan olarak ortada acilir, islevsellik kaybolmaz. */
    div[data-testid="stDialog"] {
        justify-content: flex-end;
        align-items: stretch;
        padding: 0;
    }
    div[data-testid="stDialog"] > div {
        width: 440px;
        max-width: 90vw;
        height: 100vh;
        max-height: 100vh;
        margin: 0;
        border-radius: 0;
        overflow-y: auto;
        border-left: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: -24px 0 60px rgba(0, 0, 0, 0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Model "bu bilgi kaynaklarda yok" cumlesini her zaman ayni sekilde kurmuyor
# ("bulunmamaktadir", "bulunamamaktadir" gibi varyantlar da kullanabiliyor).
# Tek sabit string yerine bu kaliplari da yakalayan bir regex kullaniliyor,
# aksi halde uyari kutusu yerine alakasiz kaynak listesi gosteriliyordu.
YOK_KALIBI = re.compile(r"kaynaklar\w*\s+(yok|bulunmamaktad[ıi]r|bulunamamaktad[ıi]r|mevcut değil)", re.IGNORECASE)


@st.cache_resource
def kaynaklari_yukle():
    """ChromaDB koleksiyonunu ve embedding modelini bir kere yukler.

    Streamlit her etkilesimde script'i bastan calistirdigi icin, agir
    kaynaklarin (model, DB baglantisi) tekrar tekrar yuklenmemesi icin
    cache'leniyor. Gemini client burada degil, llm_istemci icinde key
    basina cache'leniyor - cunku key/model fallback denemesi calisma
    zamaninda hangi client'in kullanilacagina kendisi karar veriyor.
    """
    client = chromadb.PersistentClient(path="./chroma_db")
    koleksiyon = client.get_collection("datasheet_chunks")
    model = SentenceTransformer(MODEL_ADI)
    return koleksiyon, model


def yuklenen_pdfi_kaydet(uploaded_file) -> str:
    """Yuklenen PDF'i datasheets/ klasorune yazar, kaydedilen yolu dondurur.

    Otomatik embed yapmiyor: embed islemi model inference gerektirdigi icin
    yavas, bu yuzden kullanici embed_kaydet.py'yi ayrica calistiriyor.
    """
    # Klasor repoda .gitkeep ile geliyor ama silinmis/tasinmis olabilir -
    # yoksa open() FileNotFoundError atar.
    os.makedirs(DATASHEET_KLASORU, exist_ok=True)
    hedef_yol = os.path.join(DATASHEET_KLASORU, uploaded_file.name)
    with open(hedef_yol, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return hedef_yol


def chunk_sayisi_al(koleksiyon, kaynak: str) -> int:
    """Verilen PDF'e ait ChromaDB'deki chunk sayisini dondurur."""
    return len(koleksiyon.get(where={"kaynak": kaynak})["ids"])


def yeni_sohbet_id() -> str:
    """Yeni bir sohbet icin zaman damgali id uretir.

    Dosya adi olarak kullanildigi icin siralanabilir olmasi yeterli -
    sohbet_listesi_al() bu id'ye gore yeniden eskiye siraliyor.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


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


@st.dialog("Yüklü datasheet'ler", width="small")
def datasheet_drawer(koleksiyon):
    """Yuklu datasheet listesini modal pencerede gosterir.

    st.dialog kullaniliyor: mockup'taki sagdan acilan panelin Streamlit'teki
    en yakin native karsiligi. Dialog icinde st.rerun(scope="fragment")
    calistigi icin silme sonrasi pencere kapanmadan liste yenileniyor.
    """
    kaynaklar = kaynak_listesi_al(koleksiyon)
    for kaynak in kaynaklar:
        with st.container(border=True):
            ikon, orta, sag = st.columns([1, 5, 1], vertical_alignment="center")
            with ikon:
                st.markdown(":blue[:material/description:]")
            with orta:
                st.markdown(f"**{kaynak}**")
                st.caption(f"{chunk_sayisi_al(koleksiyon, kaynak)} chunk")
            with sag:
                if st.button("", icon=":material/close:", type="tertiary", key=f"sil_{kaynak}"):
                    st.session_state.silinecek_dosya = kaynak
                    st.rerun(scope="fragment")

            # Onay adimi: yanlislikla tiklamaya karsi, silme direkt
            # calismiyor, once "emin misin" sorulup ayri butonla onaylatiliyor.
            if st.session_state.silinecek_dosya == kaynak:
                st.warning(f"'{kaynak}' silinsin mi? Bu işlem geri alınamaz.")
                onay, vazgec = st.columns(2)
                with onay:
                    if st.button("Evet, sil", key=f"onay_{kaynak}"):
                        datasheet_sil(koleksiyon, kaynak)
                        st.session_state.silinecek_dosya = None
                        st.rerun(scope="fragment")
                with vazgec:
                    if st.button("Vazgeç", key=f"vazgec_{kaynak}"):
                        st.session_state.silinecek_dosya = None
                        st.rerun(scope="fragment")


def geri_bildirim_bloklari(mesaj: dict, indeks: int) -> None:
    """Bir assistant mesajinin altina begeni/begenmeme arayuzunu basar.

    Uc durum: (a) daha once oy verilmisse sadece ozet caption gosterilir -
    st.feedback() baslangic degeri almadigi icin verilmis bir oyu tekrar
    dolu gostermenin yolu yok, bu yuzden tek seferlik kabul ediliyor;
    (b) hic oy yoksa thumbs widget'i gosterilir; (c) az once begenilmedi
    ise etiket+not formu acilir. Begeni (up) sadece mesaja isaretlenir,
    log dosyasina yazilmaz - sadece begenmeme (down) teshis icin loglanir.
    """
    verilen = mesaj.get("geri_bildirim")
    if verilen:
        if verilen["puan"] == "up":
            st.caption("👍 Beğenildi")
        else:
            ozet = f"👎 {verilen['etiket']}"
            if verilen.get("not"):
                ozet += f" · \"{verilen['not']}\""
            st.caption(ozet)
        return

    if st.session_state.geri_bildirim_formu == indeks:
        with st.container(border=True):
            etiket = st.radio("Sorun ne?", ETIKETLER, key=f"fb_etiket_{indeks}")
            not_metni = st.text_input(
                "Kısa açıklama (opsiyonel)",
                key=f"fb_not_{indeks}",
                placeholder="örn. H2S değerini CO datasheet'inden almış",
            )
            gonder, vazgec = st.columns(2)
            with gonder:
                if st.button("Gönder", key=f"fb_gonder_{indeks}"):
                    onceki = st.session_state.mesajlar[indeks - 1] if indeks > 0 else None
                    soru = onceki["icerik"] if onceki and onceki["rol"] == "user" else ""
                    geri_bildirim_kaydet(
                        soru=soru, cevap=mesaj["icerik"], model=mesaj.get("model", ""),
                        etiket=etiket, not_metni=not_metni,
                        chunk_bilgi=mesaj.get("chunk_bilgi", []),
                        sohbet_id=st.session_state.sohbet_id,
                    )
                    mesaj["geri_bildirim"] = {"puan": "down", "etiket": etiket, "not": not_metni}
                    sohbet_kaydet(st.session_state.sohbet_id, st.session_state.mesajlar)
                    st.session_state.geri_bildirim_formu = None
                    st.rerun()
            with vazgec:
                if st.button("Vazgeç", key=f"fb_vazgec_{indeks}"):
                    st.session_state.geri_bildirim_formu = None
                    st.rerun()
        return

    oy = st.feedback("thumbs", key=f"fb_{st.session_state.sohbet_id}_{indeks}")
    if oy == 1:
        mesaj["geri_bildirim"] = {"puan": "up"}
        sohbet_kaydet(st.session_state.sohbet_id, st.session_state.mesajlar)
        st.toast("Teşekkürler, kaydedildi.")
        st.rerun()
    elif oy == 0:
        st.session_state.geri_bildirim_formu = indeks
        st.rerun()


bulunan_key_sayisi = len(api_keyleri_al())
if bulunan_key_sayisi == 0:
    st.error("GOOGLE_API_KEY bulunamadı. Proje köküne .env dosyası oluşturup içine "
              "GOOGLE_API_KEY=senin-key-in yazmalısın. Birden fazla key eklemek "
              "istersen GOOGLE_API_KEY_2, GOOGLE_API_KEY_3 diye devam edebilirsin.")
    st.stop()

try:
    koleksiyon, model = kaynaklari_yukle()
except Exception:
    st.error("ChromaDB koleksiyonu bulunamadı. Önce `python embed_kaydet.py` "
              "çalıştırılıp PDF'ler işlenmeli.")
    st.stop()

if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = []
if "silinecek_dosya" not in st.session_state:
    st.session_state.silinecek_dosya = None
if "sohbet_id" not in st.session_state:
    st.session_state.sohbet_id = yeni_sohbet_id()
if "silinecek_sohbet" not in st.session_state:
    st.session_state.silinecek_sohbet = None
if "geri_bildirim_formu" not in st.session_state:
    st.session_state.geri_bildirim_formu = None
if "secili_model" not in st.session_state:
    st.session_state.secili_model = VARSAYILAN_MODEL
if "tercih_edilen_key" not in st.session_state:
    st.session_state.tercih_edilen_key = 1

with st.sidebar:
    st.markdown("### Sensör Datasheet RAG")
    st.markdown(":gray-badge[Stajyer Projesi · POC]")
    st.divider()

    st.caption("**YENİ DATASHEET EKLE**")
    yuklenen = st.file_uploader("PDF yükle", type="pdf", label_visibility="collapsed")
    if yuklenen is not None:
        yuklenen_pdfi_kaydet(yuklenen)
        st.info(f"'{yuklenen.name}' kaydedildi. Embedlemek için "
                 "'Verileri yenile' butonuna basın.")

    if st.button("Verileri yenile", icon=":material/refresh:"):
        with st.spinner("Yeni PDF'ler embedleniyor..."):
            atlanan = yeni_pdfleri_isle(koleksiyon, model)
        for dosya_adi in atlanan:
            st.warning(f"{dosya_adi}: metin çıkarılamadı (taranmış/resimli PDF "
                        "olabilir), atlandı.")
        # st.rerun() gerekmiyor: script zaten devam edip asagidaki datasheet
        # listesini ayni calisma icinde guncel veriyle basiyor.
    st.divider()

    st.caption("**SOHBETLER**")
    if st.button("Yeni sohbet", icon=":material/add:", use_container_width=True):
        if st.session_state.mesajlar:
            sohbet_kaydet(st.session_state.sohbet_id, st.session_state.mesajlar)
        st.session_state.mesajlar = []
        st.session_state.sohbet_id = yeni_sohbet_id()
        st.rerun()

    sohbetler = sohbet_listesi_al()
    if not sohbetler:
        st.caption("Henüz kayıtlı sohbet yok.")
    else:
        # Sabit yukseklikli kaydirma alani: sohbet sayisi arttikca sidebar'in
        # geri kalani (AYARLAR, footer) asagi itilmesin diye.
        with st.container(height=220, key="sohbet_listesi"):
            for sohbet in sohbetler:
                aktif = sohbet["id"] == st.session_state.sohbet_id
                baslik_kol, sil_kol = st.columns([5, 1], vertical_alignment="center")
                with baslik_kol:
                    if st.button(sohbet["baslik"], key=f"sohbet_{sohbet['id']}",
                                 type="secondary" if aktif else "tertiary",
                                 use_container_width=True):
                        # Baska sohbete gecmeden once mevcut sohbet (bos degilse) kaydediliyor,
                        # yoksa uzerine yazilmamis son mesajlar kaybolur.
                        if st.session_state.mesajlar and not aktif:
                            sohbet_kaydet(st.session_state.sohbet_id, st.session_state.mesajlar)
                        st.session_state.mesajlar = sohbet_yukle(sohbet["id"])
                        st.session_state.sohbet_id = sohbet["id"]
                        st.rerun()
                with sil_kol:
                    if st.button("", icon=":material/close:", type="tertiary",
                                 key=f"sohbet_sil_{sohbet['id']}"):
                        st.session_state.silinecek_sohbet = sohbet["id"]
                        st.rerun()

                # Datasheet silmedeki iki adimli onay deseniyle ayni: yanlislikla
                # tiklamaya karsi ayri bir "emin misin" adimi var.
                if st.session_state.silinecek_sohbet == sohbet["id"]:
                    st.warning(f"'{sohbet['baslik']}' silinsin mi? Bu işlem geri alınamaz.")
                    onay, vazgec = st.columns(2)
                    with onay:
                        if st.button("Evet, sil", key=f"sohbet_onay_{sohbet['id']}"):
                            sohbet_sil(sohbet["id"])
                            if aktif:
                                st.session_state.mesajlar = []
                                st.session_state.sohbet_id = yeni_sohbet_id()
                            st.session_state.silinecek_sohbet = None
                            st.rerun()
                    with vazgec:
                        if st.button("Vazgeç", key=f"sohbet_vazgec_{sohbet['id']}"):
                            st.session_state.silinecek_sohbet = None
                            st.rerun()
    st.divider()

    st.caption("**AYARLAR**")
    st.caption("Model")
    st.selectbox(
        "Model", options=list(MODELLER), format_func=lambda m: MODELLER[m],
        key="secili_model", label_visibility="collapsed",
    )
    yedek_modeller = [ad for ad in MODELLER if ad != st.session_state.secili_model]
    yedek_metni = ", ".join(MODELLER[m] for m in yedek_modeller) or "yok"
    st.caption(f"Hata olursa denenecek: **{yedek_metni}** · "
               f"**{bulunan_key_sayisi}** API key bulundu")

    if bulunan_key_sayisi > 1:
        # Tek key varken secilecek bir sey olmadigi icin gosterilmiyor.
        # Secilen key basarisiz olursa fallback yine calisir, sadece
        # deneme sirasini degistiriyor.
        st.caption("Once denenecek key")
        st.selectbox(
            "Once denenecek key", options=list(range(1, bulunan_key_sayisi + 1)),
            format_func=lambda i: f"Key {i}", key="tercih_edilen_key",
            label_visibility="collapsed",
        )
    st.caption("Vektör DB: **ChromaDB**")
    st.caption(f"Getirilen chunk: **Dinamik** (PDF başına en fazla {PER_KAYNAK_K}, "
                f"mesafe payı en yakın + {MARJ})")

    st.markdown('<div class="sidebar-footer"></div>', unsafe_allow_html=True)
    st.caption("v0.1 · production-ready değil, prototip")

with st.container(key="ust_baslik"):
    ust_sol, ust_sag = st.columns([6, 1.4], vertical_alignment="center")
    with ust_sol:
        st.title("Sensör Datasheet Asistanı")
    with ust_sag:
        kaynak_sayisi = len(kaynak_listesi_al(koleksiyon))
        if st.button(f"Datasheet'ler ({kaynak_sayisi})",
                     icon=":material/description:", use_container_width=True):
            datasheet_drawer(koleksiyon)

    st.caption("Yüklü datasheet'lere dayanarak doğal dilde soru sorun. Cevaplar yalnızca "
                "yüklenen dokümanlardaki bilgiye dayanır.")

# chat_input burada cagriliyor ama ekranda hep en altta sabit kalir - kod
# icindeki sirasi gorsel konumunu etkilemiyor. Erken cagirmamizin sebebi:
# kullanici tam bu calismada soru sormussa (soru dolu) bos ekran banner'ini
# gostermemek. Aksi halde banner, henuz mesajlar listesine eklenmemis yeni
# soru-cevapla ayni ekranda ust uste gorunuyordu.
# Hic datasheet yoksa soru kutusu kapatiliyor: sorgu bos bir koleksiyona
# gidip hicbir chunk bulamaz, modele bos baglamla gitmek de kaynaksiz
# (uydurma) cevap riski demek. Hata gosterip duzeltmek yerine sorunun
# sorulmasini bastan engelliyoruz, placeholder da ne yapilmasi gerektigini
# soyluyor.
datasheet_yok = kaynak_sayisi == 0
soru = st.chat_input(
    "Önce sol panelden bir datasheet ekleyin" if datasheet_yok
    else "Sensör hakkında bir soru sorun (örn. \"Çıkış tipi nedir?\")",
    disabled=datasheet_yok,
)

# Sohbet mesajlari sabit yukseklikli, kendi ic kaydirma cubuguna sahip bir
# kutuya alindi (st.container(height=...) - Streamlit'in resmi/desteklenen
# ozelligi, DOM'a bagli bir CSS hack degil). Boylece yukaridaki baslik +
# Datasheet'ler butonu + asagidaki soru kutusu hep goruntude kalir, sadece
# mesajlarin oldugu ic kutu kayar. Onceki deneme (position:sticky ile
# basligi sabitlemek) Streamlit'in ic DOM yapisinda ise yaramadi.
with st.container(height=650, key="sohbet_alani"):
    if not st.session_state.mesajlar and not soru:
        # st.container(key=...) Streamlit tarafindan otomatik olarak
        # "st-key-<key>" CSS sinifi alir - ortalama stilini oradan veriyoruz,
        # ham HTML icine ikon kisayolu gommekten kaciniyoruz (markdown motoru
        # ham HTML bloklari icindeki ":material/..." kisayollarini her zaman
        # islemeyebilir).
        bos, orta_bos, sag_bos = st.columns([1, 2, 1])
        with orta_bos:
            with st.container(key="bos_ekran"):
                with st.container(key="bos_ekran_ikon"):
                    st.markdown(":material/chat_bubble:")
                st.markdown("**Henüz bir soru sorulmadı**")
                st.caption("Yüklenen datasheet'ler hakkında aşağıdan bir soru yazarak başlayın.")
                # Ornekler yuklu datasheet setiyle uyumlu olmali - LMP91000/
                # TMP117 gibi sette olmayan bir sensor sorulursa ilk deneme
                # "bilgi bulunamadi" doner. Datasheet seti degisirse bu ucu
                # de guncelle.
                st.markdown(
                    ":gray-badge[Çıkış tipi nedir?] "
                    ":gray-badge[Çalışma sıcaklığı aralığı nedir?] "
                    ":gray-badge[Beklenen ömrü nedir?]"
                )

    for indeks, mesaj in enumerate(st.session_state.mesajlar):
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
            if mesaj.get("model"):
                # .get() ile okunuyor: bu alan eklenmeden once kaydedilmis eski
                # sohbetlerde yok, hata vermeden sessizce atlanmali.
                st.caption(f"🤖 {MODELLER.get(mesaj['model'], mesaj['model'])}")
            if mesaj["rol"] == "assistant":
                geri_bildirim_bloklari(mesaj, indeks)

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

                # Guvenlik agi: normalde yukaridaki disabled chat_input buraya
                # gelinmesini engelliyor, ama datasheet silme dialog icinde
                # st.rerun(scope="fragment") ile yapiliyor - o rerun ana
                # script'i (dolayisiyla disabled hesabini) yeniden calistirmaz.
                # Chunk gelmediyse modele hic gitmiyoruz: bos baglamla cagirmak
                # modelin kendi genel bilgisinden cevap uretmesine yol acar.
                if not chunklar:
                    st.warning("Yüklü datasheet yok. Sol panelden bir PDF ekleyip "
                               "'Verileri yenile' butonuna basın.")
                    st.session_state.mesajlar.pop()  # soru geri alinir, sonra tekrar sorulabilsin
                    st.stop()

                try:
                    cevap, kullanilan_model, olaylar = cevap_uret(
                        soru, chunklar, metadatalar,
                        model_adi=st.session_state.secili_model, gecmis=onceki_gecmis,
                        tercih_edilen_key_index=st.session_state.tercih_edilen_key,
                    )
                except RuntimeError as e:
                    # Secili model ve tum yedekler + tum key'ler basarisiz oldu -
                    # kullaniciya cokme yerine anlasilir bir hata gosteriliyor.
                    st.error(f"Yanıt alınamadı, tüm model/API key denemeleri başarısız oldu: {e}")
                    st.session_state.mesajlar.pop()  # eklenen soru geri alinir, tekrar denenebilsin
                    st.stop()

            # Fallback devreye girdiyse (olaylar bos degilse) kullaniciya
            # gorunur sekilde bildiriliyor - hangi key/modelin neden basarisiz
            # oldugu, sonra hangisine gecildigi.
            for olay in olaylar:
                st.toast(olay, icon="⚠️")

            st.markdown(cevap)

            # Model "kaynaklarda yok" derse kaynak kutusu yerine uyari gosteriliyor.
            uyari = bool(YOK_KALIBI.search(cevap))
            yeni_mesaj = {"rol": "assistant", "icerik": cevap, "uyari": uyari, "model": kullanilan_model}
            # chunk_bilgi, geri bildirim (dislike) teshisinde kullanilir: hangi
            # dosya/sayfadan hangi mesafeyle chunk geldigi. uyari/else ayriminda
            # ortak - "kaynaklarda yok" cevaplari da bu bilgiyle teshis edilebilsin.
            yeni_mesaj["chunk_bilgi"] = [
                {"dosya": meta["kaynak"], "sayfa": meta["sayfa"], "mesafe": round(dist, 4)}
                for meta, dist in zip(metadatalar, distanceler)
            ]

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

            st.caption(f"🤖 {MODELLER.get(kullanilan_model, kullanilan_model)}")

            # yeni_mesaj, geri_bildirim_bloklari onun icindeki alanlari (orn.
            # gonderilince "geri_bildirim") mutasyona ugratabilsin diye
            # widget cizilmeden once listeye eklenir - aksi halde "Gonder"
            # tiklandiginda henuz listede olmayan bir mesaji kaydetmeye
            # calisirdik.
            st.session_state.mesajlar.append(yeni_mesaj)
            geri_bildirim_bloklari(yeni_mesaj, len(st.session_state.mesajlar) - 1)

        # Her turdan sonra sohbetin tamami diske yazilir - boylece sayfa
        # yenilense veya uygulama yeniden baslasa da gecmis kaybolmaz.
        sohbet_kaydet(st.session_state.sohbet_id, st.session_state.mesajlar)
