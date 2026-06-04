import os
import tempfile
from pathlib import Path
from langchain_community.document_loaders import TextLoader, PyPDFLoader

from dotenv import load_dotenv
load_dotenv()

def load_text_file():
    # Creating a tempory text file for demonstration
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp_file:
        temp_file.write(b"Hello this is a sample text file. \nThis file is used to practice text file loader.")
        temp_file_path=temp_file.name

    try:
        loader=TextLoader(temp_file_path)
        documents=loader.load()
        print(f"Loaded {len(documents)} document(s)")
        print(f"Content Preview {documents[0].page_content[:100]}")
        print(f"Metadata: {documents[0].metadata}")
        # print(documents)
        # for doc in documents:
        #     print(doc.page_content)
                                                                                
    finally:
        os.remove(temp_file_path)

def pdf_loader(pdf_path:str):
    loader=PyPDFLoader(pdf_path)
    documents=loader.load()
    print(f"Loaded {len(documents)} document(s) from PDF")
    for i, doc in enumerate(documents):
        print(f"Document {i+1} Content Preview:{doc.page_content[:1000]}")
        print(f"Metadata: {doc.metadata}")


if __name__=="__main__":
    # load_text_file()
    # web_loader()
    # lazy_loader()
    pdf_loader("./docs/AtharvJoshi_Java.pdf")