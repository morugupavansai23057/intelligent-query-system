from fastapi import FastAPI, Request
from pydantic import BaseModel
import os
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains.question_answering import load_qa_chain
from langchain.llms import OpenAI

app = FastAPI()
documents_path = "documents"

# Load documents
def load_documents():
    texts = []
    for file in os.listdir(documents_path):
        if file.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(documents_path, file))
        elif file.endswith(".docx"):
            loader = Docx2txtLoader(os.path.join(documents_path, file))
        else:
            continue
        texts.extend(loader.load())
    return texts

# Vector index setup
def setup_vectorstore():
    docs = load_documents()
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore

vectorstore = setup_vectorstore()
qa_chain = load_qa_chain(OpenAI(temperature=0), chain_type="stuff")

class Query(BaseModel):
    question: str

@app.post("/api/v1/hackrx/run")
async def query_doc(query: Query):
    docs = vectorstore.similarity_search(query.question, k=5)
    result = qa_chain.run(input_documents=docs, question=query.question)
    return {
        "question": query.question,
        "answer": result,
        "sources": [doc.metadata for doc in docs]
    }
