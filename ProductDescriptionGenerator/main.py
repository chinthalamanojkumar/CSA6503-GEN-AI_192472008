import os
from datetime import datetime
from dotenv import load_dotenv
from groq import Groq

# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("ERROR: GROQ_API_KEY not found in .env")
    exit()

client = Groq(api_key=api_key)


# ============================================================
# GENERATE PRODUCT DESCRIPTION
# ============================================================

def generate_description():

    print("\n" + "=" * 60)
    print("             PRODUCT INFORMATION")
    print("=" * 60)

    product_name = input("Enter product name: ").strip()
    category = input("Enter product category: ").strip()
    features = input("Enter key features: ").strip()
    target_audience = input("Enter target audience: ").strip()

    # --------------------------------------------------------
    # TONE
    # --------------------------------------------------------

    print("\nSelect Description Tone:")
    print("1. Professional")
    print("2. Friendly")
    print("3. Marketing")

    tone_choice = input("Enter tone (1-3): ").strip()

    if tone_choice == "1":
        tone = "Professional"

    elif tone_choice == "2":
        tone = "Friendly"

    elif tone_choice == "3":
        tone = "Marketing"

    else:
        print("Invalid choice. Using Professional tone.")
        tone = "Professional"

    # --------------------------------------------------------
    # LENGTH
    # --------------------------------------------------------

    print("\nSelect Description Length:")
    print("1. Short")
    print("2. Medium")
    print("3. Long")

    length_choice = input("Enter length (1-3): ").strip()

    if length_choice == "1":
        length = "Short"

    elif length_choice == "2":
        length = "Medium"

    elif length_choice == "3":
        length = "Long"

    else:
        print("Invalid choice. Using Medium length.")
        length = "Medium"

    # --------------------------------------------------------
    # PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are a professional marketing copywriter.

Create an attractive and professional product description using ONLY
the information provided by the user.

Product Name: {product_name}
Category: {category}
Key Features: {features}
Target Audience: {target_audience}

Tone: {tone}
Description Length: {length}

Generate:

1. Product Title
2. Short Description
3. Key Features
4. Benefits
5. Target Audience
6. Marketing Line

IMPORTANT RULES:

- Use ONLY the information provided by the user.
- Do NOT invent product specifications.
- Do NOT invent battery hours or battery capacity.
- Do NOT invent prices or discounts.
- Do NOT invent product dimensions or weight.
- Do NOT invent warranty information.
- Do NOT invent certifications.
- Do NOT invent materials.
- Do NOT invent technical features.
- Do NOT invent performance numbers.
- Do NOT claim features that were not provided.
- If some information is missing, describe the product generally.
- Never create fake numbers or specifications.
- Keep the language clear and attractive.
- Use a {tone.lower()} tone.
- Make the description {length.lower()} in length.
- Make it suitable for an e-commerce website.
"""

    # --------------------------------------------------------
    # GROQ API REQUEST
    # --------------------------------------------------------

    try:

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7
        )

        description = response.choices[0].message.content

        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        print("\n" + "=" * 60)
        print("           GENERATED PRODUCT DESCRIPTION")
        print("=" * 60)

        print(description)

        # ----------------------------------------------------
        # SAVE RESULT
        # ----------------------------------------------------

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"product_description_{timestamp}.txt"

        with open(filename, "w", encoding="utf-8") as file:

            file.write("PRODUCT DESCRIPTION\n")
            file.write("=" * 60 + "\n\n")

            file.write(f"Product Name: {product_name}\n")
            file.write(f"Category: {category}\n")
            file.write(f"Key Features: {features}\n")
            file.write(f"Target Audience: {target_audience}\n")
            file.write(f"Tone: {tone}\n")
            file.write(f"Length: {length}\n\n")

            file.write("=" * 60 + "\n\n")

            file.write(description)

        print("\n" + "=" * 60)
        print("Description saved successfully!")
        print(f"File: {filename}")
        print("=" * 60)

    except Exception as e:

        print("\nERROR: Unable to generate description.")
        print(f"Details: {e}")


# ============================================================
# MAIN MENU
# ============================================================

while True:

    print("\n")
    print("=" * 60)
    print("        PRODUCT DESCRIPTION GENERATOR")
    print("=" * 60)

    print("1. Generate Product Description")
    print("2. Exit")

    print("=" * 60)

    choice = input("Enter your choice (1 or 2): ").strip()

    if choice == "1":

        generate_description()

    elif choice == "2":

        print("\nThank you for using Product Description Generator!")
        print("Program closed successfully.")
        break

    else:

        print("\nInvalid choice!")
        print("Please enter 1 or 2.")