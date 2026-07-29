"""
Cevap begeni/begenmeme geri bildirimini diske yazan basit JSONL katmani.

Neden JSONL (satir basina bir JSON), tek buyuk JSON dizisi degil: her kayit
append edilir, dosyanin tamami okunup yeniden yazilmaz; yarim yazilmis bir
satir digerlerini bozmaz. sohbet_gecmisi.py'deki bozuk dosya toleransiyla
ayni mantik. Sadece begenilmeyen (dislike) cevaplar loglanir - begenilenler
icin ayrica LLM cagrisi veya dosya kaydi yapilmaz.
"""
import json
from datetime import datetime

GERI_BILDIRIM_DOSYASI = "geri_bildirim.jsonl"

# Radio secenekleri: kullanici hangi tur hata oldugunu isaretler. 10-20 kayit
# biriktiginde bu etiketlere gore gruplanip Claude'a "ortak sebep ne" diye
# sorulabilir.
ETIKETLER = [
    "Yanlış datasheet'ten cevapladı",
    "Eksik / yarım cevap",
    "Uydurma bilgi (kaynakta yok)",
    "Alakasız cevap",
    "Kaynakta var ama 'bulunamadı' dedi",
    "Diğer",
]


def geri_bildirim_kaydet(
    soru: str,
    cevap: str,
    model: str,
    etiket: str,
    not_metni: str,
    chunk_bilgi: list[dict],
    sohbet_id: str,
) -> None:
    """Begenilmeyen bir cevabin teshis kaydini geri_bildirim.jsonl'e ekler.

    chunk_bilgi, cevabi ureten tum chunk'larin (dosya, sayfa, mesafe)
    listesidir - chunk metinleri dahil edilmez, dosya kucuk kalsin diye.
    Mesafe dagilimina bakarak dogru chunk'in hic gelmedigi (retrieval hatasi)
    ile chunk gelip modelin onu yanlis kullandigi (uretim hatasi) durumlari
    sonradan ayirt edilebilir.
    """
    kayit = {
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "sohbet_id": sohbet_id,
        "soru": soru,
        "cevap": cevap,
        "model": model,
        "etiket": etiket,
        "not": not_metni,
        "chunk_bilgi": chunk_bilgi,
    }
    with open(GERI_BILDIRIM_DOSYASI, "a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
