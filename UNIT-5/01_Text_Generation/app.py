import streamlit as st
import ollama

# Page configuration
st.set_page_config(
    page_title="Local LLM Text Generator",
    page_icon="🤖"
)

# Application title
st.title("🤖 Local LLM Text Generator")
st.write("Generate text using Llama 3.2 running locally through Ollama.")

# User input
prompt = st.text_area(
    "Enter your prompt:",
    placeholder="Example: Write a short paragraph about Artificial Intelligence."
)

# Generate button
if st.button("Generate Text"):

    if prompt.strip() == "":
        st.warning("Please enter a prompt.")

    else:
        with st.spinner("Generating response..."):

            response = ollama.chat(
                model="llama3.2",
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

        # Display generated text
        st.subheader("Generated Text")
        st.write(response["message"]["content"])