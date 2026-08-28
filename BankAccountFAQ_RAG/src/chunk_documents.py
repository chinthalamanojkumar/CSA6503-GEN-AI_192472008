from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# PDF path
pdf_path = "data/sbi_service_charges.pdf"

# Load PDF
loader = PyPDFLoader(pdf_path)
documents = loader.load()

print("PDF loaded successfully!")
print("Number of pages:", len(documents))

# Create text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

# Split documents into chunks
chunks = text_splitter.split_documents(documents)

print("\nChunking completed successfully!")
print("Number of chunks:", len(chunks))

# Display first 3 chunks
print("\n===== SAMPLE CHUNKS =====")

for i, chunk in enumerate(chunks[:3]):
    print(f"\n--- Chunk {i + 1} ---")
    print("Page:", chunk.metadata.get("page", "Unknown"))
    print("Content:")
    print(chunk.page_content[:500])
    print("=" * 60)