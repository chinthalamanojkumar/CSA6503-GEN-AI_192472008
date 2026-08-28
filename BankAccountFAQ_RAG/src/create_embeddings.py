from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# PDF path
pdf_path = "data/sbi_service_charges.pdf"

# Step 1: Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("PDF loaded successfully!")
print("Number of pages:", len(documents))

# Step 2: Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print("Number of chunks:", len(chunks))

# Step 3: Load embedding model
print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")

# Step 4: Create embeddings for the first chunk
test_embedding = embeddings.embed_query(chunks[0].page_content)

print("\nEmbedding created successfully!")
print("Embedding dimensions:", len(test_embedding))

# Display first few values
print("\nFirst 10 embedding values:")
print(test_embedding[:10])