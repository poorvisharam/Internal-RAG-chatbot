from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from backend.schemas import QueryRequest, QueryResponse
from backend.rag import get_rag_chain

# --------------------------------------------------
# Load environment variables FIRST
# --------------------------------------------------
load_dotenv()

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(
    title="Enterprise RAG Assistant",
    version="1.0.0"
)

# --------------------------------------------------
# CORS (required for Streamlit / frontend)
# --------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Global RAG chain (initialized at startup)
# --------------------------------------------------
rag_chain = None


@app.on_event("startup")
def startup_event():
    """
    Initialize RAG pipeline once when server starts.
    Prevents reload/multiprocessing issues.
    """
    global rag_chain
    try:
        rag_chain = get_rag_chain()
        print("✅ RAG chain initialized successfully")
    except Exception as e:
        print("❌ Failed to initialize RAG chain:", str(e))
        rag_chain = None


# --------------------------------------------------
# Health check (prevents 404 at /)
# --------------------------------------------------
@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "Enterprise RAG Assistant"
    }


# --------------------------------------------------
# Query endpoint (ALWAYS returns JSON)
# --------------------------------------------------
@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    if rag_chain is None:
        raise HTTPException(
            status_code=500,
            detail="RAG pipeline not initialized"
        )

    try:
        result = rag_chain.invoke(
            request.question
        )
        
        print("DEBUG RESULT:", result)

        # Extract answer safely
        answer = result
        #answer = result.get("answer", "")

        # Extract source documents safely
        #context_docs = result.get("context", [])
        sources = []
        #list({
        #    doc.metadata.get("source", "Unknown")
        #    for doc in context_docs
        #})

        return QueryResponse(
            answer=answer,
            sources=sources
        )

    except Exception as e:
        # 🔴 Always return JSON, never HTML
        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {str(e)}"
        )
