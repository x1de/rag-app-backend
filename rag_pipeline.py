import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

load_dotenv()       # Load environment variables from .env file

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env")

PERSIST_DIR = "./chroma_db"     # Directory to persist vector store

def get_embeddings():   
    return GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")    

def load_and_chunk_document(file_path: str):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    chunks = []
    for i, doc in enumerate(documents):
        if i == 0:         # Smaller chunk size for first page (metadata)
            splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
        else:
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)    # Larger chunk size for subsequent pages

        page_chunks = splitter.split_documents([doc])   
        chunks.extend(page_chunks)

    return chunks

def create_or_update_vector_store(chunks):
    embeddings = get_embeddings()
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):     # Checks if vector store already exists and is not empty
        db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)   # Loads existing vector store
        db.add_documents(chunks)
    else:
        db = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=PERSIST_DIR)  # Creates new vector store if it doesn't exist
    db.persist()   
    return db

def get_qa_chain():
    embeddings = get_embeddings()
    db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings) 
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)    
    return RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=db.as_retriever())
