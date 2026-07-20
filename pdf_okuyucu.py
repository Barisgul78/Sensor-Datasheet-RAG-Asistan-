"""
PDF datasheet dosyalarindan metin cikarma.
Amac: RAG sistemine gecmeden once, PDF'lerin tum sayfalarindaki metni
tek bir string olarak elde etmek.
"""
import pdfplumber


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


def metni_parcala(metin: str, parca_uzunlugu: int = 1000, ortusme: int = 150) -> list[str]:
    """Metni sabit uzunlukta, birbiriyle ortusen parcalara boler."""
    parcalar = []
    baslangic = 0
    while baslangic < len(metin):
        bitis = baslangic + parca_uzunlugu
        parcalar.append(metin[baslangic:bitis])
        baslangic += parca_uzunlugu - ortusme
    return parcalar


if __name__ == "__main__":
    sayfalar = pdf_metni_cikar(r"datasheets/ornek.pdf")
    print(f"{len(sayfalar)} sayfa okundu. Ilk sayfa:")
    print(sayfalar[0][1][:500])

    parcalar = metni_parcala(sayfalar[0][1])
    print(len(parcalar))
    print(parcalar[1])