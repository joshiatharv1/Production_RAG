import tempfile
import chromadb
import shutil
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

load_dotenv()

# OpenAI embedding model used by LangChain Chroma
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

# Raw ChromaDB client
chroma_client = chromadb.Client()


# -------------------------------
# Method 1: Raw ChromaDB
# -------------------------------
def simple_storage():
    collection_name = "test_collection"
    collection = chroma_client.get_or_create_collection(collection_name)

    documents = [
        {"id": "doc1", "text": "Hello, World"},
        {"id": "doc2", "text": "How are you today?"},
        {"id": "doc3", "text": "Goodbye see you later!"},
    ]

    # Insert documents into ChromaDB
    # ChromaDB will automatically create embeddings using its default embedding model
    for doc in documents:
        collection.upsert(
            ids=[doc["id"]],
            documents=[doc["text"]]
        )

    query_text = "Hello, World"

    # Query similar documents
    results = collection.query(
        query_texts=[query_text],
        n_results=3,
        include=["documents", "distances", "embeddings"]
    )

    print("\nRaw ChromaDB Results:")
    print(results)


# -------------------------------
# Sample documents for LangChain
# -------------------------------
SAMPLE_DOCS = [
    Document(
        page_content="A vector store acts as a storage warehouse for vector embeddings.",
        metadata={
            "source": "DocA-Perfect",
            "topic": "Vector Databases"
        }
    ),

    Document(
        page_content="RAG systems fetch external knowledge before generating responses.",
        metadata={
            "source": "DocB-Medium",
            "topic": "RAG"
        }
    ),

    Document(
        page_content="Transformers use self-attention mechanisms to process sequences efficiently.",
        metadata={
            "source": "DocC-High",
            "topic": "Transformers"
        }
    ),

    Document(
        page_content="Embeddings convert text into numerical vector representations.",
        metadata={
            "source": "DocD-Important",
            "topic": "Embeddings"
        }
    ),

    Document(
        page_content="LangChain helps developers build applications powered by large language models.",
        metadata={
            "source": "DocE-Good",
            "topic": "LangChain"
        }
    ),

    Document(
        page_content="Chunking splits large documents into smaller pieces for better retrieval.",
        metadata={
            "source": "DocF-Good",
            "topic": "Chunking"
        }
    ),

    Document(
        page_content="Cosine similarity measures the angle between two vectors.",
        metadata={
            "source": "DocG-Math",
            "topic": "Similarity Search"
        }
    ),

    Document(
        page_content="Fine-tuning adjusts model weights on task-specific datasets.",
        metadata={
            "source": "DocH-Training",
            "topic": "Fine Tuning"
        }
    ),

    Document(
        page_content="Large Language Models predict the next token in a sequence.",
        metadata={
            "source": "DocI-Core",
            "topic": "LLMs"
        }
    ),

    Document(
        page_content="Metadata filtering allows searching documents by categories or tags.",
        metadata={
            "source": "DocJ-Useful",
            "topic": "Metadata"
        }
    ),

    Document(
        page_content="Hybrid search combines keyword search with vector similarity search.",
        metadata={
            "source": "DocK-Advanced",
            "topic": "Hybrid Search"
        }
    ),

    Document(
        page_content="Retrievers are components that fetch relevant documents for question answering.",
        metadata={
            "source": "DocL-Retrieval",
            "topic": "Retrievers"
        }
    ),
]


# -------------------------------
# Method 2: LangChain + Chroma
# -------------------------------
persist_dir = "./chroma_langchain_db"
def chroma_basics():
    # Temporary directory means the vector DB exists only while this function runs
        # Create a Chroma vector store from LangChain documents
        vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=embedding_model,
            persist_directory=persist_dir
        )
        query = "What is a vector store?"
        # Search for similar documents
        results = vectorstore.similarity_search(query, k=3)

        print(f"\nTop 2 results for query: '{query}'")

        for i, doc in enumerate(results):
            print(
                f"Result {i + 1}: {doc.page_content} "
                f"(Source: {doc.metadata['source']})"
            )

def metadata_filtering():
     query="What databases are available?"
     if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)
     vectorstore = Chroma.from_documents(
            documents=SAMPLE_DOCS,
            embedding=embedding_model,
            persist_directory=persist_dir
        )
     results=vectorstore.similarity_search(query=query, k=5)
     print(f"Results WITHOUT metadata filtering for query '{query}")
     for i, doc in enumerate(results):
          print(f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})")
     filter_criteria={"topic": "RAG"}
     filtered_results=vectorstore.similarity_search(query=query, k=5, filter=filter_criteria)
     print(f"Results WITH metadata filtering for query '{query}")
     for i, doc in enumerate(filtered_results):
          print(f"Result {i+1}: {doc.page_content} (Source: {doc.metadata['source']})")

if __name__ == "__main__":
    # simple_storage()
    # chroma_basics()
    metadata_filtering()