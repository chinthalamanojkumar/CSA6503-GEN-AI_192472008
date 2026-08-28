import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env file
load_dotenv()

# Create Groq client
client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


# Function to generate response
def generate_response(prompt):
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=300
    )

    return response.choices[0].message.content


# ==========================================
# TASK
# ==========================================

task = "Explain the advantages of Artificial Intelligence."


# ==========================================
# PROMPT 1 - BASIC PROMPT
# ==========================================

prompt1 = """
Explain the advantages of Artificial Intelligence.
"""


# ==========================================
# PROMPT 2 - DETAILED PROMPT
# ==========================================

prompt2 = """
Explain the advantages of Artificial Intelligence.

Provide a clear and simple explanation suitable for an engineering student.
Include at least five important advantages.
"""


# ==========================================
# PROMPT 3 - STRUCTURED PROMPT
# ==========================================

prompt3 = """
Task: Explain the advantages of Artificial Intelligence.

Requirements:
1. Use simple and clear language.
2. Provide exactly five advantages.
3. Explain each advantage in one or two sentences.
4. Use numbered points.
5. Keep the response concise and relevant.

Generate the answer now.
"""


# ==========================================
# GENERATE RESPONSES
# ==========================================

print("\nGenerating Response for Prompt 1...")
response1 = generate_response(prompt1)

print("Generating Response for Prompt 2...")
response2 = generate_response(prompt2)

print("Generating Response for Prompt 3...")
response3 = generate_response(prompt3)


# ==========================================
# DISPLAY RESPONSES
# ==========================================

print("\n" + "=" * 60)
print("PROMPT 1 - BASIC PROMPT")
print("=" * 60)
print(response1)

print("\n" + "=" * 60)
print("PROMPT 2 - DETAILED PROMPT")
print("=" * 60)
print(response2)

print("\n" + "=" * 60)
print("PROMPT 3 - STRUCTURED AND REFINED PROMPT")
print("=" * 60)
print(response3)

print("\n" + "=" * 60)
print("PROMPT EVALUATION AND COMPARISON COMPLETED")
print("=" * 60)