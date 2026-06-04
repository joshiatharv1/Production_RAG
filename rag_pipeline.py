from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from typing import List
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import tempfile
load_dotenv
embeddings_model=OpenAIEmbeddings(model="text-embedding-3-small")
with open("./docs/langchain_knowledge_base.md", mode="r", encoding="utf-8") as f:
    KNOWLEDGE_BASE=f.read()


def create_kb():
    # "Create Vector Store from the Knowledge Base"
    # Chunking
    splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    doc=Document(page_content=KNOWLEDGE_BASE, metadata={"source": "langchain_knowledge_base.md"})
    chunks=splitter.split_documents([doc])

    # Vector Store: 
    vector_store=Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings_model,
        persist_directory=tempfile.mkdtemp(),
    )
    return vector_store

def basic_rag_system():
    vector_store=create_kb()
    retriever=vector_store.as_retriever(search_type="similarity", search_kwargs={"k":2})
    llm=init_chat_model(
        model="gpt-4o-mini",
        # To be more determinitic
        temperature=0.2, 
        streaming=False
    )
    # Grounding our LLM
    prompt=ChatPromptTemplate.from_template(
        """Answer the question based on only on the followring context
        {context}
        Questions: {question}
        Answer:Make Sure to Answer in Concise manner. If You dont know then just Say 'I Don't know'"""
    )

    # Format retrieved docs
    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])
    # Rag Chain
    # RunnablePassthrough this will make sure the question is unchanged.
    rag_chain=(
        {"context": retriever |  format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm 
        | StrOutputParser()
    )

    # Test
    questions=[
        "What is LangChain",
        "Who created Langchain"
        "What is Langrapgh used for"
    ]

    print("Basic RAG Chain Demo: \n")
    for q in questions:
        answer=rag_chain.invoke(q)
        print(f"Questions: {q}")
        print(f"A: {answer}\n")

    
if __name__=="__main__":
    basic_rag_system()