"""
PDF datasheet dosyalarindan metin cikarma.
Amac: RAG sistemine gecmeden once, PDF'lerin tum sayfalarindaki metni
tek bir string olarak elde etmek.
"""
import pdfplumber


def pdf_metni_cikar(pdf_yolu: str) -> str:
    """PDF dosyasindaki tum sayfalarin metnini okuyup tek bir string olarak dondurur."""
    sayfa_metinleri = []
    with pdfplumber.open(pdf_yolu) as pdf:
        for sayfa in pdf.pages:
            sayfa_metni = sayfa.extract_text()
            if sayfa_metni:
                sayfa_metinleri.append(sayfa_metni)
    return "\n".join(sayfa_metinleri)


def metni_parcala(metin: str, parca_uzunlugu: int = 500, ortusme: int = 50) -> list[str]:
    """Metni sabit uzunlukta, birbiriyle ortusen parcalara boler."""
    parcalar = []
    baslangic = 0
    while baslangic < len(metin):
        bitis = baslangic + parca_uzunlugu
        parcalar.append(metin[baslangic:bitis])
        baslangic += parca_uzunlugu - ortusme
    return parcalar


if __name__ == "__main__":
    metin = pdf_metni_cikar(r"datasheets/ornek.pdf")
    print(metin[:500])

    parcalar = metni_parcala(metin)
    print(len(parcalar))
    print(parcalar[1])  # 0-128 arasında değer alıyor.