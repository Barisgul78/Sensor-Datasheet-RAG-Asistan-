"""
Google AI Studio API'sine Gemma modeli ile basit soru gönderip cevap alma denemesi.
Amac: RAG sistemine gecmeden once API baglantisinin calistigini dogrulamak.
"""
import os
from dotenv import load_dotenv
from google import genai

# .env dosyasindaki degiskenleri ortam degiskenlerine yukler
load_dotenv()

# API key .env dosyasindan okunuyor (kod icine yazilmiyor, guvenlik icin)
API_KEY = os.environ.get("GOOGLE_API_KEY")

if not API_KEY:
    raise SystemExit(
        "HATA: GOOGLE_API_KEY bulunamadi.\n"
        "Proje kokune .env dosyasi olustur, icine sunu yaz:\n"
        "GOOGLE_API_KEY=senin-key-in"
    )

# Gemma 3 modelleri Gemini API'den kaldirildi, yerine Gemma 4 ailesi geldi.
# gemma-4-31b-it (31B dense) Google tarafinda sik 500 INTERNAL hatasi veriyor (bilinen sorun),
# bu yuzden daha kucuk "gemma-4-26b-a4b-it" (MoE) modeli kullaniliyor.
MODEL_ADI = "gemma-4-26b-a4b-it"

client = genai.Client(api_key=API_KEY)

request = "Karbon monoksit sensorlerinin calisma prensibi nedir?"

response= client.models.generate_content(
    model=MODEL_ADI,
    contents=request,
    
)

print("Soru:", request)
print("Cevap:", response.text)
