"""
Gemini/Gemma API cagrilarini API key ve model fallback ile saran katman.

Neden ayri dosya: rag_sorgu.py prompt kurmaya, app.py arayuze odaklanmali.
Key/model deneme sirasi, hata yakalama ve client cache'leme burada toplaniyor
ki iki yerde de tekrar etmesin.
"""
import os

from google import genai

# Client nesneleri her cagrida yeniden kurulmasin diye key basina cache'leniyor.
# Ayni process icinde ayni key defalarca kullaniliyor (her soru-cevapta).
_CLIENT_ONBELLEK: dict[str, genai.Client] = {}


def api_keyleri_al() -> list[str]:
    """GOOGLE_API_KEY, GOOGLE_API_KEY_2, GOOGLE_API_KEY_3... sirasiyla okur.

    Kac tane key oldugu koda gomulmuyor - numarali degisken bulunamayana
    kadar devam ediliyor, boylece .env'e yeni key eklemek kod degisikligi
    gerektirmiyor. Ilk key eski adiyla (GOOGLE_API_KEY) kaliyor ki
    embed_kaydet.py gibi tek key bekleyen yerler etkilenmesin.
    """
    keyler = []
    ilk = os.environ.get("GOOGLE_API_KEY")
    if ilk:
        keyler.append(ilk.strip())

    sira = 2
    while True:
        key = os.environ.get(f"GOOGLE_API_KEY_{sira}")
        if not key:
            break
        keyler.append(key.strip())
        sira += 1

    return keyler


def _client_al(api_key: str) -> genai.Client:
    """Verilen key icin cache'lenmis Client dondurur, yoksa olusturur."""
    if api_key not in _CLIENT_ONBELLEK:
        _CLIENT_ONBELLEK[api_key] = genai.Client(api_key=api_key)
    return _CLIENT_ONBELLEK[api_key]


def _key_sirasini_duzenle(
    keyler: list[str], tercih_edilen_key_index: int | None
) -> list[tuple[int, str]]:
    """(orijinal 1-tabanli sira, key) ciftlerini, tercih edilen key basta olacak sekilde dondurur.

    Orijinal sira (.env'deki GOOGLE_API_KEY=1, GOOGLE_API_KEY_2=2 ...)
    her key ile birlikte tasiniyor ki deneme sirasi degise de hata
    mesajlarinda "key 2 basarisiz" dendiginde bu gercekten .env'deki
    2. key anlamina gelsin - aksi halde model fallback mesajinda
    duzelttigimiz "yanlis seye isaret etme" sorunu burada da olurdu.
    """
    etiketli = list(enumerate(keyler, start=1))
    if tercih_edilen_key_index and 1 <= tercih_edilen_key_index <= len(etiketli):
        tercih = next(e for e in etiketli if e[0] == tercih_edilen_key_index)
        digerleri = [e for e in etiketli if e[0] != tercih_edilen_key_index]
        return [tercih] + digerleri
    return etiketli


def metin_uret(
    prompt: str,
    model_adi: str,
    yedek_modeller: list[str] | None = None,
    tercih_edilen_key_index: int | None = None,
) -> tuple[str, str, list[str]]:
    """Prompt'u modele gonderir; key veya model hata verirse sirayla digerini dener.

    Deneme sirasi once key, sonra model: secili model icin tum key'ler
    denenir, hepsi basarisizsa yedek_modeller listesindeki bir sonraki
    modele gecilir, onun icin de yine tum key'ler denenir. Boylece kota
    hatasi (key'e ozgu) key tukenmeden modele kaydirilmis olmuyor.

    tercih_edilen_key_index verilirse (1-tabanli, .env sirasina gore),
    o key ilk denenir; digerleri orijinal sirayla arkadan gelir. Sadece
    deneme sirasini degistirir, fallback'i kaldirmaz - tercih edilen key
    de basarisiz olursa digerlerine yine sirayla dusulur.

    Donen (metin, kullanilan_model, olaylar) uclusundeki olaylar, hangi
    key/model denemelerinin basarisiz oldugunu aciklayan insan-okunur
    satirlardir (key'in kendisi hicbir zaman yazilmaz, sadece .env'deki
    orijinal sira numarasi). kullanilan_model, cevabi gercekte ureten
    modelin adidir - fallback olmadiysa model_adi ile ayni olur.

    Bir modelin key'leri arasinda gecerken ("key 1 basarisiz -> key 2
    deneniyor" gibi) tek tek mesaj basiliyor, cunku bu gercekten key'e
    ozgu bir sorun olabilir (orn. o key'in kotasi bitmis). Ama bir modelin
    TUM key'leri de basarisiz olursa, aslinda sorun buyuk ihtimalle
    modelin kendisinde (orn. gecersiz model adi) - her key ayni hatayi
    aldigi icin N tane "key basarisiz" mesaji yerine tek, modeli hedef
    alan bir ozet mesaj basiliyor. Aksi halde kullanici "key'lerde sorun
    var" saniyor, oysa sorun modelde (bu tam olarak yasandi).
    """
    keyler_ham = api_keyleri_al()
    if not keyler_ham:
        raise RuntimeError("Hicbir GOOGLE_API_KEY bulunamadi (.env dosyasini kontrol et).")

    keyler = _key_sirasini_duzenle(keyler_ham, tercih_edilen_key_index)
    denenecek_modeller = [model_adi] + [m for m in (yedek_modeller or []) if m != model_adi]

    olaylar = []
    son_hata = None
    for model_sirasi, model in enumerate(denenecek_modeller):
        model_gecici_olaylar = []
        for sira_no, (orijinal_index, key) in enumerate(keyler):
            try:
                client = _client_al(key)
                response = client.models.generate_content(model=model, contents=prompt)
                olaylar.extend(model_gecici_olaylar)
                return response.text, model, olaylar
            except Exception as e:
                son_hata = e
                if sira_no < len(keyler) - 1:
                    sonraki_orijinal, _ = keyler[sira_no + 1]
                    model_gecici_olaylar.append(
                        f"{model} / key {orijinal_index} basarisiz: {e} -> key {sonraki_orijinal} deneniyor"
                    )

        # Bu modelin tum key'leri basarisiz oldu; yukaridaki tek-tek
        # mesajlar (basarili bir key bulunamadigi icin) atlaniyor, yerine
        # tek bir "model calismadi" ozeti ekleniyor.
        if model_sirasi + 1 < len(denenecek_modeller):
            sonraki_model = denenecek_modeller[model_sirasi + 1]
            olaylar.append(
                f"{model} modeli çalışmadı ({len(keyler)} key de aynı hatayı verdi: {son_hata}) "
                f"-> {sonraki_model} modeline geçiliyor"
            )

    raise RuntimeError(f"Tum key/model denemeleri basarisiz oldu. Son hata: {son_hata}")
