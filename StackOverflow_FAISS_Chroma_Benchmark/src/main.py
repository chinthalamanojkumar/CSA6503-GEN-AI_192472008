import os, time, json, shutil
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import faiss
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RESULTS = ROOT / "results"

FAISS_DIR = RESULTS / "faiss_index"
CHROMA_DIR = RESULTS / "chroma_db"

DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


# ============================================================
# 2. SETTINGS
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


# ============================================================
# 3. DATASET
# ============================================================

topics = [
("Python","Python list comprehension is slow for a large list. How can I make it faster?"),
("Python","How do I read a CSV file with pandas and handle missing values?"),
("Python","Why does Python raise TypeError when adding a string and integer?"),
("Python","How can I remove duplicate dictionaries from a Python list?"),
("Python","How do I sort a list of dictionaries by a nested key?"),
("Python","Why is my Python function returning None instead of the expected value?"),
("Python","How can I parse JSON safely in Python?"),
("Python","How do I create and use a virtual environment in Python?"),
("Python","Why does pip install a package but Python cannot import it?"),
("Python","How can I catch multiple exceptions in Python?"),

("Java","Why does Java throw NullPointerException when accessing an object field?"),
("Java","How do I sort an ArrayList of custom objects in Java?"),
("Java","What is the difference between == and equals in Java?"),
("Java","How can I read a JSON response in Java?"),
("Java","Why is my Java thread not starting as expected?"),
("Java","How do I remove an item safely while iterating an ArrayList?"),
("Java","Why does Java show ConcurrentModificationException?"),
("Java","How can I convert a String to an integer in Java?"),
("Java","How do I create a REST API client in Java?"),
("Java","Why is my Java program using too much memory?"),

("JavaScript","Why is my JavaScript promise not resolving?"),
("JavaScript","How do I remove duplicates from an array in JavaScript?"),
("JavaScript","Why does JavaScript say undefined when I access an object property?"),
("JavaScript","How can I fetch JSON data using fetch()?"),
("JavaScript","Why does this JavaScript callback run before my data is ready?"),
("JavaScript","How do I deep clone an object in JavaScript?"),
("JavaScript","Why does JavaScript show Cannot read properties of undefined?"),
("JavaScript","How do I convert a string to a number in JavaScript?"),
("JavaScript","How can I debounce a search input in JavaScript?"),
("JavaScript","Why is my JavaScript event listener firing twice?"),

("C++","Why does C++ give a segmentation fault when accessing an array?"),
("C++","How do I sort a vector of objects in C++?"),
("C++","What causes a memory leak in a C++ program?"),
("C++","How do I use smart pointers correctly in C++?"),
("C++","Why does C++ show undefined reference during linking?"),
("C++","How can I pass a vector to a function efficiently?"),
("C++","Why is my C++ constructor not being called?"),
("C++","How do I read a file line by line in C++?"),
("C++","What is the difference between stack and heap memory in C++?"),
("C++","Why does a C++ program crash only for large input?"),

("SQL","How do I find duplicate rows in SQL?"),
("SQL","Why does my SQL JOIN return duplicate records?"),
("SQL","How can I select the second highest salary in SQL?"),
("SQL","Why is my SQL query slow on a large table?"),
("SQL","How do I group records by month in SQL?"),
("SQL","How can I update rows using another table in SQL?"),
("SQL","Why does SQL return NULL after a LEFT JOIN?"),
("SQL","How do I count unique users in SQL?"),
("SQL","How can I create an index to improve SQL query performance?"),
("SQL","Why does my SQL GROUP BY query give an error?"),

("HTML/CSS","Why is my CSS flexbox layout not centered?"),
("HTML/CSS","How do I make a div responsive on mobile screens?"),
("HTML/CSS","Why is my CSS z-index not working?"),
("HTML/CSS","How do I align an image vertically with CSS?"),
("HTML/CSS","Why does my HTML form submit and reload the page?"),
("HTML/CSS","How can I create a responsive navigation bar?"),
("HTML/CSS","Why is CSS margin collapsing happening?"),
("HTML/CSS","How do I hide an element without removing its space?"),
("HTML/CSS","Why is my CSS selector not applying to the element?"),
("HTML/CSS","How do I make a button look disabled with CSS?"),

("React","Why is my React component rendering twice?"),
("React","How do I pass data from a child component to a parent in React?"),
("React","Why does React state not update immediately?"),
("React","How can I fetch API data in a React useEffect hook?"),
("React","Why am I getting a React key warning for a list?"),
("React","How do I conditionally render a component in React?"),
("React","Why does React show an infinite render loop?"),
("React","How do I share state between sibling React components?"),
("React","Why is my React form input not updating?"),
("React","How can I optimize a slow React component?"),

("Node.js","Why does Node.js say Cannot find module?"),
("Node.js","How do I handle asynchronous errors in Node.js?"),
("Node.js","Why is my Node.js server not listening on the expected port?"),
("Node.js","How do I read an environment variable in Node.js?"),
("Node.js","Why does Express return 404 for an existing route?"),
("Node.js","How can I upload a file using Express?"),
("Node.js","Why is an async Node.js function returning before the database call finishes?"),
("Node.js","How do I connect Node.js to MongoDB?"),
("Node.js","Why does npm install fail with dependency conflicts?"),
("Node.js","How can I enable CORS in an Express application?"),

("Git","How do I undo the last Git commit without losing changes?"),
("Git","Why does Git say my branch has diverged?"),
("Git","How do I resolve a Git merge conflict?"),
("Git","Why is Git ignoring a file I added to .gitignore?"),
("Git","How do I rename a Git branch?"),
("Git","How can I remove a file from Git history?"),
("Git","Why does git push get rejected by the remote repository?"),
("Git","How do I clone only one branch from Git?"),
("Git","How can I see which files changed in a Git commit?"),
("Git","Why does Git show permission denied when pushing?"),

("Django","Why does Django return a CSRF verification failed error?"),
("Django","How do I create a Django model relationship?"),
("Django","Why is my Django migration not detecting model changes?"),
("Django","How do I serve static files in Django?"),
("Django","Why does Django return a 404 for my URL pattern?"),
("Django","How can I authenticate users in Django?"),
("Django","Why is a Django form not validating?"),
("Django","How do I optimize a slow Django ORM query?"),
("Django","Why does Django say table does not exist?"),
("Django","How do I return JSON from a Django view?"),

("Flask","Why does Flask return 404 for my route?"),
("Flask","How do I read JSON request data in Flask?"),
("Flask","Why does Flask session data disappear?"),
("Flask","How do I enable CORS in Flask?"),
("Flask","Why is my Flask application not finding a template?"),
("Flask","How can I handle errors globally in Flask?"),
("Flask","How do I connect Flask to a database?"),
("Flask","Why does Flask return 500 Internal Server Error?"),
("Flask","How do I upload files in Flask?"),
("Flask","How can I deploy a Flask application?"),

("Android","Why does my Android app crash when opening an activity?"),
("Android","How do I request runtime permissions in Android?"),
("Android","Why is RecyclerView not displaying items?"),
("Android","How do I save data locally in an Android app?"),
("Android","Why does Android Studio show Gradle build failed?"),
("Android","How do I pass data between Android activities?"),
("Android","Why is my Android app slow when loading images?"),
("Android","How can I call a REST API from Android?"),
("Android","Why does an Android emulator have no internet connection?"),
("Android","How do I handle screen rotation in Android?"),

("Spring","Why does Spring Boot fail to start because of a bean dependency?"),
("Spring","How do I connect Spring Boot to MySQL?"),
("Spring","Why does Spring return 404 for my REST endpoint?"),
("Spring","How do I enable CORS in Spring Boot?"),
("Spring","Why does Spring show NoSuchBeanDefinitionException?"),
("Spring","How can I validate request data in Spring Boot?"),
("Spring","Why is my Spring transaction not rolling back?"),
("Spring","How do I configure application properties in Spring Boot?"),
("Spring","Why does Spring Boot fail to connect to the database?"),
("Spring","How can I create a REST controller in Spring Boot?"),

("PHP","Why does PHP show Undefined index when reading an array?"),
("PHP","How do I connect PHP to MySQL using PDO?"),
("PHP","Why is my PHP session not persisting?"),
("PHP","How can I upload a file in PHP?"),
("PHP","Why does PHP return a blank page instead of an error?"),
("PHP","How do I hash passwords securely in PHP?"),
("PHP","Why does PHP show a database connection error?"),
("PHP","How can I redirect users in PHP?"),
("PHP","Why does PHP JSON decoding return null?"),
("PHP","How do I validate an email address in PHP?"),

("C#","Why does C# throw NullReferenceException?"),
("C#","How do I deserialize JSON in C#?"),
("C#","Why does an async C# method deadlock?"),
("C#","How do I read a file asynchronously in C#?"),
("C#","Why does Entity Framework query fail?"),
("C#","How can I use LINQ to filter a list?"),
("C#","Why is my C# event handler firing multiple times?"),
("C#","How do I handle exceptions in C#?"),
("C#","Why does C# show an invalid cast exception?"),
("C#","How do I connect a .NET application to SQL Server?"),

("Go","Why does Go panic with nil pointer dereference?"),
("Go","How do I read a JSON file in Go?"),
("Go","Why does a Go goroutine leak?"),
("Go","How do I handle errors idiomatically in Go?"),
("Go","Why does Go fail to import a local package?"),
("Go","How do I make concurrent HTTP requests in Go?"),
("Go","Why is my Go map access causing a race condition?"),
("Go","How do I write a REST API in Go?"),
("Go","Why does Go show connection refused?"),
("Go","How can I decode JSON into a Go struct?"),

("Rust","Why does Rust say borrowed value does not live long enough?"),
("Rust","How do I read a file in Rust?"),
("Rust","Why does Rust reject mutable and immutable borrows?"),
("Rust","How do I parse JSON in Rust?"),
("Rust","Why does Cargo fail to compile a dependency?"),
("Rust","How do I share data between Rust threads?"),
("Rust","Why does Rust show a lifetime error?"),
("Rust","How can I handle Result errors in Rust?"),
("Rust","Why does Rust say trait bound is not satisfied?"),
("Rust","How do I create a REST client in Rust?"),

("Docker","Why does Docker container exit immediately?"),
("Docker","How do I expose a port from a Docker container?"),
("Docker","Why does Docker say port is already allocated?"),
("Docker","How do I reduce Docker image size?"),
("Docker","Why can Docker not connect to the daemon?"),
("Docker","How do I pass environment variables to Docker?"),
("Docker","Why does Docker Compose fail to start a service?"),
("Docker","How do I mount a host directory into Docker?"),
("Docker","Why does my Docker container have no internet access?"),
("Docker","How can I debug a running Docker container?"),

("Kubernetes","Why is my Kubernetes pod stuck in CrashLoopBackOff?"),
("Kubernetes","How do I expose a Kubernetes service?"),
("Kubernetes","Why is Kubernetes image pull failing?"),
("Kubernetes","How do I view Kubernetes pod logs?"),
("Kubernetes","Why is a Kubernetes deployment not creating pods?"),
("Kubernetes","How do I configure environment variables in Kubernetes?"),
("Kubernetes","Why is Kubernetes service not reachable?"),
("Kubernetes","How do I restart a Kubernetes deployment?"),
("Kubernetes","Why does Kubernetes show insufficient CPU?"),
("Kubernetes","How can I troubleshoot a Kubernetes readiness probe?"),

("Machine Learning","Why does scikit-learn OneHotEncoder give a parameter error?"),
("Machine Learning","How do I handle missing values before training a model?"),
("Machine Learning","Why is my machine learning model overfitting?"),
("Machine Learning","How do I split a dataset into train and test sets?"),
("Machine Learning","Why does pandas show SettingWithCopyWarning?"),
("Machine Learning","How do I scale features before KNN?"),
("Machine Learning","Why is my neural network loss not decreasing?"),
("Machine Learning","How do I save a trained scikit-learn model?"),
("Machine Learning","Why does a classifier have low accuracy?"),
("Machine Learning","How can I evaluate a classification model?"),

("Database","Why does PostgreSQL connection fail with authentication error?"),
("Database","How do I create a database connection pool?"),
("Database","Why does MongoDB query return no documents?"),
("Database","How do I create a unique index in MongoDB?"),
("Database","Why does Redis connection get refused?"),
("Database","How do I cache API responses with Redis?"),
("Database","Why does MySQL report too many connections?"),
("Database","How do I back up a PostgreSQL database?"),
("Database","Why does a database transaction remain locked?"),
("Database","How can I optimize database indexes?"),
]


# ============================================================
# 4. CREATE DATASET
# ============================================================

records = []

for i, (topic, q) in enumerate(topics, 1):
    text = (
        f"{q} This is a programming question about "
        f"{topic}, debugging, implementation, and best practices."
    )

    records.append({
        "id": i,
        "topic": topic,
        "question": q,
        "text": text
    })

df = pd.DataFrame(records)

df.to_csv(
    DATA / "programming_questions_240.csv",
    index=False
)

print(f"Dataset created: {len(df)} records")


# ============================================================
# 5. QUERIES
# ============================================================

queries = [
    "Python error when adding text and number",
    "Java object access crashes because value is null",
    "JavaScript object property is missing or undefined",
    "SQL query returns repeated duplicate rows after a join",
    "React state update causes component to render again and again",
    "Git push is rejected by the remote branch",
    "Docker container stops immediately after starting",
    "Kubernetes pod keeps restarting with CrashLoopBackOff",
    "machine learning encoder parameter causes an unexpected keyword error",
    "database connection fails because too many connections are open",
]

special_queries = [
    "JavaScript error: Cannot read properties of undefined",
    "JavaScript code fails because the object property I need does not exist",
]


with open(DATA / "queries.txt", "w", encoding="utf-8") as f:
    for q in queries + special_queries:
        f.write(q + "\n")


# ============================================================
# 6. LOAD EMBEDDING MODEL
# ============================================================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

texts = df["text"].tolist()

t0 = time.perf_counter()

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=True
)

embedding_time = time.perf_counter() - t0

embeddings = np.asarray(
    embeddings,
    dtype="float32"
)


# ============================================================
# 7. FAISS INDEX
# ============================================================

print("\nBuilding FAISS index...")

if FAISS_DIR.exists():
    shutil.rmtree(FAISS_DIR)

FAISS_DIR.mkdir(parents=True)

t0 = time.perf_counter()

index = faiss.IndexFlatIP(
    embeddings.shape[1]
)

index.add(embeddings)

faiss_index_time = time.perf_counter() - t0

faiss.write_index(
    index,
    str(FAISS_DIR / "index.faiss")
)


# ============================================================
# 8. CHROMADB INDEX
# ============================================================

print("Building ChromaDB index...")

if CHROMA_DIR.exists():
    shutil.rmtree(CHROMA_DIR)

t0 = time.perf_counter()

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = client.get_or_create_collection(
    name="programming_questions",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=[str(x) for x in df["id"]],
    documents=df["text"].tolist(),
    embeddings=embeddings.tolist(),
    metadatas=[
        {"topic": x}
        for x in df["topic"]
    ]
)

chroma_index_time = time.perf_counter() - t0


# ============================================================
# 9. FAISS SEARCH
# ============================================================

def search_faiss(q):

    qe = model.encode(
        [q],
        normalize_embeddings=True
    )

    qe = np.asarray(
        qe,
        dtype="float32"
    )

    t = time.perf_counter()

    scores, inds = index.search(
        qe,
        TOP_K
    )

    latency = time.perf_counter() - t

    rows = df.iloc[inds[0]].copy()

    rows["score"] = scores[0]

    return rows, latency


# ============================================================
# 10. CHROMADB SEARCH
# ============================================================

def search_chroma(q):

    qe = model.encode(
        [q],
        normalize_embeddings=True
    ).tolist()

    t = time.perf_counter()

    out = collection.query(
        query_embeddings=qe,
        n_results=TOP_K
    )

    latency = time.perf_counter() - t

    ids = [
        int(x)
        for x in out["ids"][0]
    ]

    scores = [
        1 - float(x)
        for x in out["distances"][0]
    ]

    rows = (
        df
        .set_index("id")
        .loc[ids]
        .reset_index()
    )

    rows["score"] = scores

    return rows, latency


# ============================================================
# 11. RUN SEARCHES
# ============================================================

print("\nRunning benchmark queries...")

all_results = []

for q in queries + special_queries:

    fr, fl = search_faiss(q)

    cr, cl = search_chroma(q)

    for rank, (_, r) in enumerate(
        fr.iterrows(),
        1
    ):

        all_results.append({
            "query": q,
            "database": "FAISS",
            "rank": rank,
            "id": int(r["id"]),
            "topic": r["topic"],
            "score": float(r["score"]),
            "question": r["question"],
            "latency_sec": fl
        })

    for rank, (_, r) in enumerate(
        cr.iterrows(),
        1
    ):

        all_results.append({
            "query": q,
            "database": "ChromaDB",
            "rank": rank,
            "id": int(r["id"]),
            "topic": r["topic"],
            "score": float(r["score"]),
            "question": r["question"],
            "latency_sec": cl
        })


results_df = pd.DataFrame(
    all_results
)

results_df.to_csv(
    RESULTS / "top5_results.csv",
    index=False
)


# ============================================================
# 12. QUERY LATENCY
# ============================================================

faiss_lat = []
chroma_lat = []

for q in queries:

    _, x = search_faiss(q)
    faiss_lat.append(x)

    _, x = search_chroma(q)
    chroma_lat.append(x)


# ============================================================
# 13. BENCHMARK SUMMARY
# ============================================================

# IMPORTANT:
# Use results_df["query"] instead of results_df.query
# because query is also a pandas DataFrame method.

faiss_standard = results_df[
    (results_df["database"] == "FAISS")
    & (results_df["query"].isin(queries))
]

chroma_standard = results_df[
    (results_df["database"] == "ChromaDB")
    & (results_df["query"].isin(queries))
]


summary = pd.DataFrame([

    {
        "database": "FAISS",
        "indexing_time_sec": faiss_index_time,
        "avg_query_latency_ms": np.mean(faiss_lat) * 1000,
        "avg_top5_similarity": faiss_standard["score"].mean(),
        "storage_bytes": sum(
            p.stat().st_size
            for p in FAISS_DIR.rglob("*")
            if p.is_file()
        )
    },

    {
        "database": "ChromaDB",
        "indexing_time_sec": chroma_index_time,
        "avg_query_latency_ms": np.mean(chroma_lat) * 1000,
        "avg_top5_similarity": chroma_standard["score"].mean(),
        "storage_bytes": sum(
            p.stat().st_size
            for p in CHROMA_DIR.rglob("*")
            if p.is_file()
        )
    }

])


summary["storage_MB"] = (
    summary["storage_bytes"]
    / (1024 ** 2)
)


summary.to_csv(
    RESULTS / "benchmark_summary.csv",
    index=False
)


# ============================================================
# 14. TOP-5 COMPARISON
# ============================================================

comparisons = []

for q in queries[:3]:

    f_ids = set(
        results_df[
            (results_df["database"] == "FAISS")
            & (results_df["query"] == q)
        ]["id"]
    )

    c_ids = set(
        results_df[
            (results_df["database"] == "ChromaDB")
            & (results_df["query"] == q)
        ]["id"]
    )

    comparisons.append({

        "query": q,

        "faiss_top5_ids": sorted(
            f_ids
        ),

        "chroma_top5_ids": sorted(
            c_ids
        ),

        "overlap_count": len(
            f_ids & c_ids
        ),

        "overlap_percent": (
            len(f_ids & c_ids) / 5 * 100
        )
    })


with open(
    RESULTS / "top5_comparison.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        comparisons,
        f,
        indent=2
    )


# ============================================================
# 15. REPORT SUMMARY
# ============================================================

report = {

    "dataset_records": len(df),

    "embedding_model": MODEL_NAME,

    "embedding_generation_time_sec":
        embedding_time,

    "top_k": TOP_K,

    "standard_query_count":
        len(queries),

    "special_case_query_count":
        len(special_queries),

    "faiss_indexing_time_sec":
        faiss_index_time,

    "chroma_indexing_time_sec":
        chroma_index_time,

    "recommendation":
        "FAISS is preferable for a simple, fast "
        "in-memory semantic-search benchmark. "
        "ChromaDB is preferable when persistent "
        "storage, metadata filtering, and easier "
        "database-style management are important."
}


with open(
    RESULTS / "report_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        indent=2
    )


# ============================================================
# 16. FINAL OUTPUT
# ============================================================

print("\n========================================")
print("              DONE")
print("========================================")

print("\nFiles created in results/:")

for p in sorted(RESULTS.iterdir()):

    print(" -", p.name)


print("\nBenchmark summary:")

print(
    summary.to_string(
        index=False
    )
)

print(
    "\nSpecial case results saved in "
    "top5_results.csv"
)

print("\nProgram completed successfully.")