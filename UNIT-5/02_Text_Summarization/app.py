import streamlit as st
import ollama

st.set_page_config(
    page_title="Local LLM Text Summarizer",
    page_icon="📝"
)

st.title("📝 Local LLM Text Summarizer")
st.write("Summarize text using Llama 3.2 running locally through Ollama.")

text = st.text_area(
    "Enter the text you want to summarize:",
    height=250,
    placeholder="Paste a paragraph or article here..."
)

if st.button("Summarize"):

    if text.strip() == "":
        st.warning("Please enter some text.")

    else:
        prompt = f"""
Summarize the following text clearly and concisely.
Keep the important points and avoid unnecessary details.

Text:
{text}
"""

        with st.spinner("Generating summary..."):

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

        st.subheader("Summary")
        st.write(response["message"]["content"])