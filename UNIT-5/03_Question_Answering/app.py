import streamlit as st
import ollama

st.set_page_config(
    page_title="Local LLM Question Answering",
    page_icon="❓"
)

st.title("❓ Local LLM Question Answering")
st.write("Ask questions using Llama 3.2 running locally through Ollama.")

question = st.text_input(
    "Enter your question:",
    placeholder="Example: What is machine learning?"
)

if st.button("Get Answer"):

    if question.strip() == "":
        st.warning("Please enter a question.")

    else:
        with st.spinner("Generating answer..."):

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            )

        st.subheader("Answer")
        st.write(response["message"]["content"])