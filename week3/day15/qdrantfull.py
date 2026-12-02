
# ============================================================
# PART 1 — IMPORTS AND ENVIRONMENT
# ============================================================

import os
import json
from pathlib import Path

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PayloadSchemaType,
)
from sentence_transformers import SentenceTransformer
from groq import Groq


# Load .env from the same directory as this Python file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Validate environment variables
if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in .env")


# ============================================================
# PART 2 — CONNECT TO QDRANT
# ============================================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    timeout=30,
)

print("Connected to Qdrant Cloud!")


# ============================================================
# PART 3 — CREATE QDRANT COLLECTION
# ============================================================

COLLECTION_NAME = "knowledge_filter"
EMBEDDING_SIZE = 384

# Create collection only if it doesn't already exist
if not client.collection_exists(COLLECTION_NAME):

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_SIZE,
            distance=Distance.COSINE,
        ),
    )

    print(f"Created collection: {COLLECTION_NAME}")

    # Create index for category metadata filtering
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="category",
        field_schema=PayloadSchemaType.KEYWORD,
    )

else:
    print(f"Collection already exists: {COLLECTION_NAME}")

print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")


# ============================================================
# PART 4 — LOAD KNOWLEDGE
# ============================================================

KNOWLEDGE_FILE = BASE_DIR / "knowledge.json"

if not KNOWLEDGE_FILE.exists():
    raise FileNotFoundError(
        f"knowledge.json not found at: {KNOWLEDGE_FILE}"
    )

with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

if not documents:
    raise ValueError("knowledge.json is empty")

# Validate document structure
for index, document in enumerate(documents):
    if "text" not in document:
        raise ValueError(f"Document {index} is missing the 'text' field")

print(f"Loaded {len(documents)} knowledge documents")


# ============================================================
# PART 5 — CREATE EMBEDDINGS
# ============================================================

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model ready!")

texts = [document["text"] for document in documents]

embeddings = model.encode(
    texts,
    show_progress_bar=True,
    convert_to_numpy=True,
)

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {embeddings.shape[1]}")


# ============================================================
# PART 6 — CREATE QDRANT POINTS
# ============================================================

points = []

for index, document in enumerate(documents):

    point = PointStruct(
        id=index + 1,
        vector=embeddings[index].tolist(),
        payload=document,
    )

    points.append(point)


# ============================================================
# PART 7 — UPLOAD TO QDRANT
# ============================================================

client.upsert(
    collection_name=COLLECTION_NAME,
    points=points,
    wait=True,
)

print(f"Uploaded/updated {len(points)} documents in Qdrant!")


# ============================================================
# PART 8 — SEARCH FUNCTIONS
# ============================================================

def search(query, top_k=3):

    query_vector = model.encode(
        query,
        convert_to_numpy=True,
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    ).points

    return results


def search_with_filter(query, query_filter=None, top_k=3):

    query_vector = model.encode(
        query,
        convert_to_numpy=True,
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter,
    ).points

    return results


# ============================================================
# PART 9 — EXAMPLE METADATA FILTER
# ============================================================

reimbursement_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="reimbursement"),
        )
    ]
)

# Example of filtered search:
# Use a reimbursement-related question with this filter.
#
# filtered_results = search_with_filter(
#     "How do I claim travel expenses?",
#     query_filter=reimbursement_filter,
#     top_k=3,
# )


# ============================================================
# PART 10 — CONNECT TO GROQ
# ============================================================

groq_client = Groq(
    api_key=GROQ_API_KEY,
)


# ============================================================
# PART 11 — ASK THE LLM
# ============================================================

def ask_llm(question, context):

    prompt = f"""
You are an assistant answering questions using knowledge documents.

Rules:
- Answer using only the provided context.
- Do not invent facts, policies, or numbers.
- If the answer is not available in the context,
  say: "I don't know based on the provided information."
- Give a clear and concise answer.

Context:
{context}

Question:
{question}
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        temperature=0,
    )

    return response.choices[0].message.content or "No answer generated."


# ============================================================
# PART 12 — COMPLETE RAG PIPELINE
# ============================================================

def run_rag(question, top_k=3, query_filter=None):

    print(f"\nQuestion: {question}")

    # Retrieve documents
    if query_filter is None:
        results = search(question, top_k=top_k)
    else:
        results = search_with_filter(
            question,
            query_filter=query_filter,
            top_k=top_k,
        )

    # Handle no search results
    if not results:
        print("\nNo relevant documents found.")
        return

    # Display retrieved documents
    print("\nRetrieved context:")

    for index, result in enumerate(results, start=1):
        print(f"\nDocument {index} | Score: {result.score:.4f}")
        print(result.payload.get("text", ""))

    # Extract context for LLM
    context = "\n\n".join(
        result.payload.get("text", "")
        for result in results
    )

    if not context.strip():
        print("\nRetrieved documents contain no text.")
        return

    # Generate answer
    answer = ask_llm(question, context)

    print("\nFinal Answer:")
    print(answer)


# ============================================================
# PART 13 — RUN
# ============================================================

if __name__ == "__main__":

    question = "How many vacation days do I get?"

    # Use normal semantic search for vacation question.
    # Do NOT apply reimbursement filter to a vacation question.
    run_rag(
        question=question,
        top_k=3,
    )

    # To test filtered search instead, uncomment below:
    #
    # run_rag(
    #     question="How do I claim travel expenses?",
    #     top_k=3,
    #     query_filter=reimbursement_filter,
    # )
