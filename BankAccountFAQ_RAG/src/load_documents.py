from langchain_community.document_loaders import PyPDFLoader

pdf_path = "data/sbi_service_charges.pdf"

loader = PyPDFLoader(pdf_path)

documents = loader.load()

print("PDF loaded successfully!")
print("Number of pages:", len(documents))

print("\nFirst page preview:")
print(documents[0].page_content[:1000])