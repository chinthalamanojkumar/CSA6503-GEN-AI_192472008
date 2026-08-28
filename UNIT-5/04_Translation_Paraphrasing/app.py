import streamlit as st
import ollama

st.set_page_config(
    page_title="Translation and Paraphrasing",
    page_icon="🌐"
)

st.title("🌐 Translation and Paraphrasing")
st.write("Use Llama 3.2 locally through Ollama.")

operation = st.selectbox(
    "Select an operation:",
    ["Translation", "Paraphrasing"]
)

text = st.text_area(
    "Enter your text:",
    height=180,
    placeholder="Enter the text you want to process..."
)

if operation == "Translation":
    language = st.selectbox(
        "Translate to:",
        ["Tamil", "Hindi", "English", "French", "German"]
    )

if st.button("Process Text"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:

        if operation == "Translation":
            prompt = f"""
Translate the following text into {language}.
Give only the translated text.

Text:
{text}
"""

        else:
            prompt = f"""
Paraphrase the following text.
Keep the original meaning but use different words and sentence structure.
Give only the paraphrased text.

Text:
{text}
"""

        with st.spinner("Processing..."):

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

        st.subheader("Result")
        st.write(response["message"]["content"])