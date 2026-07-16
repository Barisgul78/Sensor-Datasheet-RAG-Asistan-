"""
PDF datasheet dosyalarindan metin cikarma.
Amac: RAG sistemine gecmeden once, PDF'lerin tum sayfalarindaki metni
tek bir string olarak elde etmek.
"""
import pdfplumber


def pdf_metni_cikar(pdf_yolu: str) -> str:
    """PDF dosyasindaki tum sayfalarin metnini okuyup tek bir string olarak dondurur."""
    tum_metin = ""
    with pdfplumber.open(pdf_yolu) as pdf:
        for sayfa in pdf.pages:
            sayfa_metni = sayfa.extract_text()
            if sayfa_metni:
                tum_metin += sayfa_metni + "\n"
    return tum_metin;

from pdf_okuyucu import pdf_metni_cikar
metin = pdf_metni_cikar(r"datasheets/ornek.pdf")
print(metin[:500])