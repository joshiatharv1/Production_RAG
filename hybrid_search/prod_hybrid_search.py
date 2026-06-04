from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from dotenv import load_dotenv

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

documents = [
    Document(
        page_content="""
        Authentication failures may occur when an access token expires.
        Users receiving AUTH-401 should log in again to obtain a fresh token.
        OAuth 2.0 and SAML authentication are supported.
        """,
        metadata={"type": "Auth"}
    ),
    Document(
        page_content="""
        Error Code AUTH-403 indicates that the user is authenticated but does
        not have sufficient permissions to access the requested resource.
        """,
        metadata={"type": "Error Code"}
    ),
    Document(
        page_content="""
        Error Code API-500 indicates an unexpected internal server error.
        Administrators should inspect server logs and restart the service if needed.
        """,
        metadata={"type": "Error Code"}
    ),
    Document(
        page_content="""
        Configuration settings can be modified through the admin dashboard.
        The MAX_LOGIN_ATTEMPTS property controls account lockout behavior.
        Changes require a service restart to take effect.
        """,
        metadata={"type": "Config"}
    ),
    Document(
        page_content="""
        The application complies with WCAG 2.1 AA accessibility guidelines.
        All images require alternative text and keyboard navigation is fully supported.
        """,
        metadata={"type": "Compliance"}
    ),
    Document(
        page_content="""
        Acronym Reference:
        SSO = Single Sign-On
        MFA = Multi-Factor Authentication
        RBAC = Role-Based Access Control
        JWT = JSON Web Token
        """,
        metadata={"type": "Auth"}
    )
]

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    collection_name="hybrid_test"
)

vector_retriever = vector_store.as_retriever(search_kwargs={"k": 3})

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 3

ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

def test_query(query, name, retriever):
    results = retriever.invoke(query)

    print(f"\n{name} - Query: '{query}'")
    for i, doc in enumerate(results[:3]):
        preview = doc.page_content.strip()[:100]
        print(f"{i + 1}. [{doc.metadata['type']}] {preview}")

    return results

test_queries = [
    "WCAG 2.1 Specifications?",
    "AUTH-403 error",
    "How to control lockout behaviour",
    "When does authentication failure occur?"
]

for query in test_queries:
    test_query(query, "VECTOR", vector_retriever)
    test_query(query, "BM25", bm25_retriever)
    test_query(query, "HYBRID", ensemble_retriever)