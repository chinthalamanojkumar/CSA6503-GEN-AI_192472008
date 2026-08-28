import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env file
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

# Create Groq client
client = Groq(api_key=api_key)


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
# SAME TASK FOR ALL PROMPTING METHODS
# ==========================================

task = "Explain the concept of Artificial Intelligence in simple words."


# ==========================================
# 1. ZERO-SHOT PROMPT
# ==========================================

zero_shot_prompt = task


# ==========================================
# 2. ONE-SHOT PROMPT
# ==========================================

one_shot_prompt = """
Example:

Question: What is Machine Learning?

Answer: Machine Learning is a branch of Artificial Intelligence that enables computers to learn from data and improve their performance.

Now answer the following question in a similar simple style:

Question: What is Artificial Intelligence?
"""


# ==========================================
# 3. FEW-SHOT PROMPT
# ==========================================

few_shot_prompt = """
Example 1:

Question: What is Machine Learning?

Answer: Machine Learning is a branch of Artificial Intelligence that allows computers to learn from data.

Example 2:

Question: What is Deep Learning?

Answer: Deep Learning is a type of Machine Learning that uses neural networks with multiple layers.

Example 3:

Question: What is Natural Language Processing?

Answer: Natural Language Processing is a technology that helps computers understand and process human language.

Now answer the following question in the same simple style:

Question: What is Artificial Intelligence?
"""


# ==========================================
# GENERATE RESPONSES
# ==========================================

print("\nGenerating Zero-shot response...")
zero_shot_response = generate_response(zero_shot_prompt)

print("Generating One-shot response...")
one_shot_response = generate_response(one_shot_prompt)

print("Generating Few-shot response...")
few_shot_response = generate_response(few_shot_prompt)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 60)
print("ZERO-SHOT RESPONSE")
print("=" * 60)
print(zero_shot_response)

print("\n" + "=" * 60)
print("ONE-SHOT RESPONSE")
print("=" * 60)
print(one_shot_response)

print("\n" + "=" * 60)
print("FEW-SHOT RESPONSE")
print("=" * 60)
print(few_shot_response)

print("\n" + "=" * 60)
print("COMPARATIVE ANALYSIS COMPLETED")
print("=" * 60)