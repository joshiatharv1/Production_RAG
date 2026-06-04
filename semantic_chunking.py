from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv
load_dotenv()
embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
document="""
# Authentication Guide
## OAuth2 Authentication
The OAuth 2.0 authorization framework enables a third-party
application to obtain limited access to an HTTP service, either on
behalf of a resource owner by orchestrating an approval interaction
between the resource owner and the HTTP service, or by allowing the
third-party application to obtain access on its own behalf.

## Rate Limiting
Rate limiting is a strategy for limiting network traffic. It puts a cap on how often someone can repeat an action within a certain timeframe  for instance, trying to log in to an account. Rate limiting can help stop certain kinds of malicious bot activity. It can also reduce strain on web servers. However, rate limiting is not a complete solution for managing bot activity.

## Error Handling
Error handling is a crucial part of working with APIs. When an API encounters an issue, such as invalid input data or missing resources, it can lead to errors. It is essential that these errors are correctly handled and clearly presented to the client or end-user.
The API lifecycle involves both the API’s producer and consumer. The API producer works on the server side and is responsible for API design and development. The API consumer, on the other hand, works on the client side and is responsible for integrating the API into various systems that end-users interact with. Errors can occur at any stage of this process. These errors, if not handled properly, can lead to downtime, bad user experiences, and lost money and time.

## Webhooks
A webhook is a lightweight, event-driven communication that automatically sends data between applications via HTTP. Triggered by specific events, webhooks automate communication between application programming interfaces (APIs) and can be used to activate workflows, such as in GitOps environments.
Because webhooks can connect event sources to automation solutions, they are 1 way to launch event-driven automation to perform IT actions when a specified event occurs
"""

recursive_splitter=RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=50,
    separators=['\n\n', '\n', '.', ' ']
)

recursive_chunks=recursive_splitter.split_text(document)
print(f"Recursive chunks: {len(recursive_chunks)}")
for i, chunk in enumerate(recursive_chunks):
    print(f"\\n --- Chunk {i+1} ({len(chunk)} chars) ---")
    print(chunk[:100]+"..." if len(chunk)>100 else chunk)

semantic_chunker = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=90
)
# Break at 90 percentile similarity
semantic_chunks = semantic_chunker.split_text(document)

print(f"\nSemantic Chunks: {len(semantic_chunks)}")
for i, chunk in enumerate(semantic_chunks):
    print(f"\n--- Semantic Chunk {i + 1} ({len(chunk)} chars) ---")
    print(chunk[:100] + "..." if len(chunk) > 100 else chunk)


recursive_vectorStore = Chroma.from_texts(
    recursive_chunks,
    embeddings,
    collection_name="recursive_chunks_test"
)

semantic_vectorStore = Chroma.from_texts(
    semantic_chunks,
    embeddings,
    collection_name="semantic_chunks_test"
)

queries = [
    "What does OAuth 2.0 do?",
    "How does rate limiting help?",
    "What happens if the errors are not handled properly?",
    "How to launch event driven automations?"
]


def test_retrieval(query, vectorStore, name):
    results = vectorStore.similarity_search(query, k=1)

    print(f"\n{'=' * 80}")
    print(f"{name} Retrieval")
    print(f"Query: {query}")
    print(f"{'-' * 80}")

    if not results:
        print("No results found.")
        return None

    retrieved_text = results[0].page_content

    print(f"Retrieved Chunk Preview:")
    print(retrieved_text[:300] + "..." if len(retrieved_text) > 300 else retrieved_text)

    return retrieved_text


for query in queries:
    print(f"\n\n{'#' * 100}")
    print(f"QUERY: {query}")
    print(f"{'#' * 100}")

    recursive_result = test_retrieval(
        query,
        recursive_vectorStore,
        "Recursive Chunking"
    )

    semantic_result = test_retrieval(
        query,
        semantic_vectorStore,
        "Semantic Chunking"
    )