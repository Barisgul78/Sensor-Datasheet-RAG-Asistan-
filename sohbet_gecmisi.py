"""
Sohbet gecmisini diske kaydedip geri okuyan basit JSON katmani.

Neden JSON dosyasi: sohbetler kucuk ve az sayida oldugu icin ayri bir
veritabani kurmaya gerek yok. Her sohbet kendi dosyasinda durdugu icin
silme = dosya silme, listeleme = klasoru okuma. Streamlit'e bagimli
degil, boylece tek basina test edilebilir.
"""
import json
import os

GECMIS_KLASORU = "chat_gecmisi"
BASLIK_UZUNLUGU = 40


def _dosya_yolu(sohbet_id: str) -> str:
    """Sohbet id'sinden JSON dosya yolunu uretir."""
    return os.path.join(GECMIS_KLASORU, f"{sohbet_id}.json")


def baslik_uret(mesajlar: list[dict]) -> str:
    """Ilk kullanici sorusundan kisa bir sohbet basligi cikarir.

    Claude'daki gibi listede sorunun kendisi gorunsun diye ilk soru
    kirpiliyor; hic soru yoksa gecici bir isim donuyor.
    """
    for mesaj in mesajlar:
        if mesaj["rol"] == "user":
            metin = mesaj["icerik"].strip().replace("\n", " ")
            if len(metin) > BASLIK_UZUNLUGU:
                return metin[:BASLIK_UZUNLUGU].rstrip() + "..."
            return metin
    return "Yeni sohbet"


def sohbet_kaydet(sohbet_id: str, mesajlar: list[dict]) -> None:
    """Sohbetin tamamini JSON dosyasina yazar (varsa uzerine yazar).

    Her turda dosyanin tamami yeniden yaziliyor: mesaj sayisi az oldugu
    icin maliyeti onemsiz, karsiliginda "araya ekleme" mantigi gerekmiyor.
    Bos sohbet (hic mesaj yok) diske yazilmaz, yoksa liste bos kayitlarla
    dolar.
    """
    if not mesajlar:
        return

    os.makedirs(GECMIS_KLASORU, exist_ok=True)
    veri = {
        "id": sohbet_id,
        "baslik": baslik_uret(mesajlar),
        "mesajlar": mesajlar,
    }
    with open(_dosya_yolu(sohbet_id), "w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)


def sohbet_listesi_al() -> list[dict]:
    """Kayitli sohbetleri yeniden eskiye siralayarak dondurur.

    Her kayit icin sadece id ve baslik dondurulur - liste ciziminde
    mesaj icerigine ihtiyac yok, tum dosyalari komple okumak gereksiz
    olurdu ama dosyalar kucuk oldugu icin basitlik adina json.load
    kullaniliyor. Siralama dosya adindaki zaman damgasina gore yapiliyor.
    """
    if not os.path.isdir(GECMIS_KLASORU):
        return []

    sohbetler = []
    for dosya_adi in sorted(os.listdir(GECMIS_KLASORU), reverse=True):
        if not dosya_adi.endswith(".json"):
            continue
        yol = os.path.join(GECMIS_KLASORU, dosya_adi)
        try:
            with open(yol, encoding="utf-8") as f:
                veri = json.load(f)
        except (json.JSONDecodeError, OSError):
            # Bozuk/yarim yazilmis dosya tum listeyi cokertmesin.
            continue
        sohbetler.append({"id": veri["id"], "baslik": veri["baslik"]})
    return sohbetler


def sohbet_yukle(sohbet_id: str) -> list[dict]:
    """Verilen sohbetin mesaj listesini dondurur, yoksa/bozuksa bos liste.

    sohbet_listesi_al() ile ayni bozuk-dosya toleransi: yazma sirasinda
    kesilen bir dosya (orn. uygulama zorla kapatilirsa) gecersiz JSON
    birakabilir. Liste bu durumu zaten atlayip gosteriyordu ama o an
    onbellekte duran eski bir sohbete tiklanirsa buradaki json.load
    yakalanmadan patlayip tum uygulamayi cokertiyordu.
    """
    yol = _dosya_yolu(sohbet_id)
    if not os.path.exists(yol):
        return []
    try:
        with open(yol, encoding="utf-8") as f:
            return json.load(f)["mesajlar"]
    except (json.JSONDecodeError, OSError):
        return []


def sohbet_sil(sohbet_id: str) -> None:
    """Sohbet dosyasini diskten siler."""
    yol = _dosya_yolu(sohbet_id)
    if os.path.exists(yol):
        os.remove(yol)
