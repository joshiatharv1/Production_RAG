from langchain_openai.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv
import numpy as np
load_dotenv()
embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
def basic_embeddings():
    text="What is Machine Learning?"
    single_embeddings=embeddings.embed_query(text)
    print(f"Vector Dimensions: {len(single_embeddings)}")
    print(f"First 5 Values: {single_embeddings[:5]}")
    print(f"Vector Norm: {np.linalg.norm(single_embeddings):.4f}")

def batch_embeddings():
    text=[
        "What is Machine Learning",
        "Explain the concept of Machine Learning",
        "How Does Neural Network Work ?"
    ]
    batch_embeddings=embeddings.embed_documents(text)
    for i, emb in enumerate(batch_embeddings):
        print(f"Text {i+1}- Vector Dimensions: {len(emb)}")
        print(f"Text {i+1} - First 5 Values: {emb[:5]}")
        print(f"Text {i+1} - Vecotr Norm: {np.linalg.norm(emb):.4f}")

def similarity_search():
    docs=[
        "Python is programming language",
        "Javascript is used for web developement",
        "Machine learning enables AI Applications",
        "Deep Learning uses nueral network",
        "Cats are popular pets",
    ]
    query="What programming language exist"
    # embed documents and query
    doc_vectors=embeddings.embed_documents(docs)
    query_vector=embeddings.embed_query(query)

    def cosine_similarity(vec1, vec2):
        return np.dot(vec1,vec2)/(np.linalg.norm(vec1)*np.linalg.norm(vec2))
    
    similarities=[
        cosine_similarity(query_vector, doc)
        for doc_vec in doc_vectors]

    # rank documents by similarity
    ranked_documents=sorted(zip(docs, similarities), key=lambda x:x[1], reverse=True)

    print(f"Query: {query}\n")
    print(f"Ranked by similarity")
    for doc, score in ranked_documents:
        print(f"{score:.4f}: {doc}")


if __name__=="__main__":
    # basic_embeddings()
    # batch_embeddings()
    similarity_search()