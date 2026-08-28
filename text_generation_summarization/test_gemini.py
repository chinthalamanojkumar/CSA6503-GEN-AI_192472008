import os
from dotenv import load_dotenv
from google import genai

# Load .env
load_dotenv(override=True)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("GEMINI_API_KEY not found")
    exit()

# Gemini client
client = genai.Client(api_key=api_key)

print("========================================")
print("             GEMINI AI")
print("========================================")
print("API       : Google Gemini")
print("Model     : gemini-2.5-flash")
print("API Key   :", api_key[:8] + "********")
print("========================================")

prompt = "Write a simple 4-line poem about my college."

temperatures = [0, 0.5, 1]

for temperature in temperatures:

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config={
            "temperature": temperature
        }
    )

    print("\n==============================")
    print("API: Gemini")
    print("Temperature:", temperature)
    print("==============================")
    print(response.text)