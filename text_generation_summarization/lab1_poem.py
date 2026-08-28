import os
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
gemini_key = os.getenv("AIzaAQ.Ab8RN6I1jP9YD21IGOLJWXI7zu84FZW8wRvnN0f2G-mbKFrzyA")

prompt = "Write a simple 4-line poem about my college."

temperatures = [0, 0.5, 1]

# ==========================================
# GROQ
# ==========================================

print("\n========================================")
print("             GROQ AI")
print("========================================")
print("API       : Groq")
print("Model     : llama-3.3-70b-versatile")
print("API Key   :", groq_key[:8] + "********")
print("========================================")

groq_client = Groq(api_key=groq_key)

for temperature in temperatures:

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=temperature
    )

    print("\n==============================")
    print("API: Groq")
    print("Temperature:", temperature)
    print("==============================")
    print(response.choices[0].message.content)


# ==========================================
# GEMINI
# ==========================================

print("\n\n========================================")
print("             GEMINI AI")
print("========================================")
print("API       : Google Gemini")
print("Model     : gemini-2.5-flash")
print("API Key   :", gemini_key[:8] + "********")
print("========================================")

gemini_client = genai.Client(api_key=gemini_key)

for temperature in temperatures:

    response = gemini_client.models.generate_content(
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