# Stack Overflow-Style Question Search — FAISS vs ChromaDB

This project satisfies the assignment requirements:
- 200+ programming-question text records
- Same sentence-embedding model for both databases
- Same embeddings indexed in FAISS and ChromaDB
- At least 10 semantic queries
- Top-k = 5
- Indexing time, average query latency, relevance/score, and storage footprint
- Top-5 comparison for 3 queries
- Special case: same bug described with an error message vs plain English
- Final recommendation

## Quick run in VS Code

1. Open this folder in VS Code.
2. Open Terminal.
3. Create/activate a virtual environment:
   - Windows: `python -m venv venv`
   - PowerShell: `venv\Scripts\Activate.ps1`
4. Install packages:
   `pip install -r requirements.txt`
5. Run:
   `python src/main.py`

The script automatically generates 240 Stack Overflow-style programming questions, embeds them using `all-MiniLM-L6-v2`, builds both FAISS and ChromaDB indexes, runs 10 queries plus the special-case pair, benchmarks them, and saves CSV/JSON reports in `results/`.

Internet is required the first time because the embedding model is downloaded.
