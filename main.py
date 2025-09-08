from fastapi import FastAPI, UploadFile, File, HTTPException, status
from rag_pipeline import load_and_chunk_document, create_or_update_vector_store, get_qa_chain, PERSIST_DIR
from models import QueryRequest, QueryResponse
import shutil
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="RAG Chatbot API")

app.add_middleware(     # CORS middleware to allow requests from any origin
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "./uploads"    #  Directory to temporarily store uploaded files
os.makedirs(UPLOAD_DIR, exist_ok=True)  

@app.post("/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)):     
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files uploaded."
        )

    processed_files = []
    failed_files = []

    for file in files:
        try:
            if not file.filename:   # Checks if file has a name
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Uploaded file must have a name."
                )

            file_path = os.path.join(UPLOAD_DIR, file.filename)

            with open(file_path, "wb") as buffer:       # Saves file locally
                shutil.copyfileobj(file.file, buffer)      

            # Process and store in Chroma
            chunks = load_and_chunk_document(file_path)
            create_or_update_vector_store(chunks)
            processed_files.append(file.filename)

        except Exception as e:
            failed_files.append({"file": file.filename, "error": str(e)})

    if not processed_files:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="All file uploads failed.",
        )

    return {
        "message": f"Processed {len(processed_files)} file(s) successfully.",
        "processed": processed_files,
        "failed": failed_files
    }

@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    if not request.query.strip():   # Checks if query is empty
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty."
        )

    if not os.path.exists(PERSIST_DIR) or not os.listdir(PERSIST_DIR):  # Checks if vector store exists and is not empty
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No documents found in the vector database. Please upload files first."
        )

    try:
        qa_chain = get_qa_chain()   
        result = qa_chain.invoke({"query": request.query})  
        return QueryResponse(answer=result["result"])   # Returns the answer from the query

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error while processing query: {str(e)}" 
        )
