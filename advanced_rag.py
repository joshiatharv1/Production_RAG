"""
Contextual Compression Retriever Demo
Retrieves full chunks first, then compresses them to only query-relevant parts.
"""

import os
from dotenv import load_dotenv

from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from langchain_classic.retrievers import EnsembleRetriever
from lan
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers.contextual_compression import (
    ContextualCompressionRetriever
)

from langchain.retrievers.document_compressors import (
    LLMChainExtractor
)
load_dotenv()


document = """
# LLM Application Frameworks

LangChain is a framework for building applications powered by large language models.
It provides tools for chains, agents, memory, retrievers, prompt templates, and integrations
with vector databases.

LlamaIndex is another framework used for building LLM applications. It focuses heavily on
connecting private or external data sources to language models through indexes and retrieval.

Haystack is a framework for building search systems, question-answering applications,
and retrieval-augmented generation pipelines.

# Vector Databases

Vector databases store embeddings and allow similarity search. Examples include Chroma,
Pinecone, Weaviate, and FAISS.

# Observability

LangSmith provides observability, tracing, debugging, and evaluation tools for LLM applications.

# Deployment

LLM applications can be deployed using Docker, Kubernetes, serverless platforms, or cloud services.
"""


def create_base_vectorstore():
    """Create chunks, embeddings, and store them in Chroma."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_text(document)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name="contextual_compression_demo"
    )

    return vectorstore


def demo_contextual_compression():
    """Contextual Compression retrieves only the relevant parts."""

    print("=" * 60)
    print("CONTEXTUAL COMPRESSION RETRIEVER")
    print("Extracts only query-relevant content from retrieved documents")

    vectorstore = create_base_vectorstore()

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    compressor = LLMChainExtractor.from_llm(llm)

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=vectorstore.as_retriever(
            search_kwargs={"k": 4}
        )
    )

    query = "What frameworks exist for building LLM applications?"

    print(f"\nQuery: {query}")

    # Without compression
    base_docs = vectorstore.as_retriever(
        search_kwargs={"k": 2}
    ).invoke(query)

    print("\n--- WITHOUT Compression: Full Retrieved Chunks ---")
    for i, doc in enumerate(base_docs, start=1):
        print(f"\nDocument {i}")
        print(f"Length: {len(doc.page_content)} chars")
        print(f"Content:\n{doc.page_content}")

    # With compression
    compressed_docs = compression_retriever.invoke(query)

    print("\n--- WITH Compression: Query-Relevant Extracted Content ---")
    for i, doc in enumerate(compressed_docs, start=1):
        print(f"\nCompressed Document {i}")
        print(f"Length: {len(doc.page_content)} chars")
        print(f"Content:\n{doc.page_content}")


if __name__ == "__main__":
    demo_contextual_compression()