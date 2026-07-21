"""
PDF datasheet dosyalarindan metin cikarma.
Amac: RAG sistemine gecmeden once, PDF'lerin tum sayfalarindaki metni
tek bir string olarak elde etmek.
"""
import re

import pdfplumber

# Chunk icine gomulen sayfa isareti. Metin birlestirilirken her sayfanin
# basina eklenir, chunk'lama sonrasi hangi sayfa(lar)dan geldigini bulmak
# icin kullanilir; embedding/LLM'e giden asil metinden temizlenir.
SAYFA_ISARETI = re.compile(r"\[PAGE_(\d+)\]")

# Cumle sonu (. ! ?) + bosluk sonrasi cumle sinirlarina gore bolme.
CUMLE_SINIRI = re.compile(r"(?<=[.!?])\s+")


def pdf_metni_cikar(pdf_yolu: str) -> list[tuple[int, str]]:
    """PDF dosyasindaki her sayfanin metnini (sayfa_no, metin) ciftleri olarak dondurur.

    Sayfa numarasi, chunk'lara metadata olarak eklenebilmesi icin korunuyor.
    """
    sayfalar = []
    with pdfplumber.open(pdf_yolu) as pdf:
        for i, sayfa in enumerate(pdf.pages, start=1):
            sayfa_metni = sayfa.extract_text()
            if sayfa_metni:
                sayfalar.append((i, sayfa_metni))
    return sayfalar


def birlesik_metin_olustur(sayfalar: list[tuple[int, str]]) -> str:
    """Tum sayfalari [PAGE_N] isaretleriyle tek bir metinde birlestirir.

    Isaret sayfa basina degil, HER cumlenin basina eklenir - aksi halde bir
    sayfa birden fazla chunk'a bolunduginde ortadaki/sondaki chunk'larda hic
    isaret kalmaz, sayfa numarasi kaybolur. Boylece bir konu/tablo iki
    sayfaya yayilsa bile chunk'lama sayfa sinirina takilmadan tum dokuman
    uzerinde yapilabilir.
    """
    parcalar = []
    for sayfa_no, sayfa_metni in sayfalar:
        for cumle in CUMLE_SINIRI.split(sayfa_metni.strip()):
            if cumle:
                parcalar.append(f"[PAGE_{sayfa_no}] {cumle}")
    return " ".join(parcalar)


def metni_parcala(metin: str, hedef_uzunluk: int = 1000, ortusme_cumle_sayisi: int = 2) -> list[str]:
    """Metni cumle sinirlarina gore, birbiriyle ortusen parcalara boler.

    Sabit karakter kesimi yerine cumle bazli bolme kullaniliyor ki chunk
    ortasindan bir cumle kesilmesin. Overlap de cumle bazinda: her yeni
    chunk, bir onceki chunk'in son birkac cumlesiyle baslar.
    """
    cumleler = [c for c in CUMLE_SINIRI.split(metin.strip()) if c]

    parcalar = []
    mevcut = []
    mevcut_uzunluk = 0

    for cumle in cumleler:
        mevcut.append(cumle)
        mevcut_uzunluk += len(cumle)
        if mevcut_uzunluk >= hedef_uzunluk:
            parcalar.append(" ".join(mevcut))
            mevcut = mevcut[-ortusme_cumle_sayisi:]
            mevcut_uzunluk = sum(len(c) for c in mevcut)

    if mevcut:
        parcalar.append(" ".join(mevcut))

    return parcalar


def sayfa_araligi_bul(chunk: str) -> str:
    """Chunk icindeki [PAGE_N] isaretlerinden chunk'in ait oldugu sayfa(lar)i bulur.

    Chunk tek sayfadan geliyorsa "10", birden fazla sayfaya yayiliyorsa
    "10-11" formatinda doner.
    """
    sayfalar = [int(s) for s in SAYFA_ISARETI.findall(chunk)]
    if not sayfalar:
        return "?"
    ilk, son = min(sayfalar), max(sayfalar)
    return str(ilk) if ilk == son else f"{ilk}-{son}"


def isaretleri_temizle(chunk: str) -> str:
    """[PAGE_N] isaretlerini chunk metninden siler.

    Isaretler sadece sayfa metadata'si cikarmak icin var; embedding/LLM'e
    giden asil metinde gereksiz gurultu olarak kalmamali.
    """
    return SAYFA_ISARETI.sub("", chunk).strip()


if __name__ == "__main__":
    sayfalar = pdf_metni_cikar(r"datasheets/ornek.pdf")
    print(f"{len(sayfalar)} sayfa okundu. Ilk sayfa:")
    print(sayfalar[0][1][:500])

    birlesik = birlesik_metin_olustur(sayfalar)
    parcalar = metni_parcala(birlesik)
    print(f"{len(parcalar)} chunk olusturuldu.")
    print("Ilk chunk'in sayfa araligi:", sayfa_araligi_bul(parcalar[0]))
    print(isaretleri_temizle(parcalar[0])[:500])