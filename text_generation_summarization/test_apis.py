import os
from dotenv import load_dotenv
from groq import Groq
from google import genai

load_dotenv()

# =========================
# GROQ TEST
# =========================

print("Testing Groq...")

groq_client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

groq_response = groq_client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": "Say Hello from Groq in one sentence."
        }
    ]
)

print("Groq Response:")
print(groq_response.choices[0].message.content)


# =========================
# GEMINI TEST
# =========================

print("\nTesting Gemini...")

gemini_client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

gemini_response = gemini_client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Say Hello from Gemini in one sentence."
)

print("Gemini Response:")
print(gemini_response.text)