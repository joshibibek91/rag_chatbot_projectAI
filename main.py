import io
import uuid
from typing import Literal

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os
from dotenv import load_dotenv

load_dotenv()  # loads GOOGLE_API_KEY from .env when running locally

# Set GOOGLE_API_KEY as an environment variable in Render dashboard (never hardcode)
if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError("GOOGLE_API_KEY environment variable is not set.")

app = FastAPI(title="Document Q&A API", version="1.0.0")

# Allow all origins during development; restrict to your frontend domain in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store keyed by session_id.
# Each entry holds the FAISS retriever and LLM instance for one uploaded document.
# Sessions live until the server restarts or DELETE /session/{id} is called.
sessions: dict[str, dict] = {}


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    session_id: str
    question: str
    # Full conversation history sent by the frontend so the model has context
    # of all prior turns (enables follow-up questions like "tell me more").
    history: list[ChatMessage] = []


class ChatResponse(BaseModel):
    answer: str


class UploadResponse(BaseModel):
    session_id: str
    filename: str
    chunks: int


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #

@app.post("/upload", response_model=UploadResponse, summary="Upload and index a document")
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a .txt, .csv, or .pdf file, split it into chunks, embed them into
    a FAISS vector store, and return a session_id the frontend must include in
    every subsequent /chat request.
    """
    if not file.filename.endswith((".txt", ".csv", ".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt, .csv, and .pdf files are supported.")

    data = await file.read()

    if file.filename.endswith(".pdf"):
        # Extract selectable text page-by-page; scanned pages return None → ""
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = data.decode("utf-8")

    if not text.strip():
        raise HTTPException(status_code=422, detail="No readable text found in the document.")

    # chunk_overlap=50 prevents context loss at chunk boundaries
    split_docs = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    ).split_documents([Document(page_content=text)])

    embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    retriever = FAISS.from_documents(split_docs, embedding).as_retriever(search_kwargs={"k": 4})

    # temperature=0 keeps answers deterministic and factual
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

    session_id = str(uuid.uuid4())
    sessions[session_id] = {
        "retriever": retriever,
        "llm": llm,
        "filename": file.filename,
    }

    return UploadResponse(session_id=session_id, filename=file.filename, chunks=len(split_docs))


@app.post("/chat", response_model=ChatResponse, summary="Ask a question about the uploaded document")
async def chat(req: ChatRequest):
    """
    Retrieve relevant document chunks for the question, then call the LLM with
    the full conversation history so follow-up questions resolve correctly.
    """
    session = sessions.get(req.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Upload a document first.")

    # Fetch the top-k most relevant chunks for the current question
    docs = session["retriever"].invoke(req.question)
    context = "\n\n".join(d.page_content for d in docs)

    # Build the messages array:
    #   SystemMessage  — retrieved context (grounding; prevents hallucination)
    #   prior turns    — full history so the model resolves pronouns / follow-ups
    #   HumanMessage   — current question
    messages = [SystemMessage(content=f"Answer based only on this context:\n\n{context}")]
    for m in req.history:
        if m.role == "user":
            messages.append(HumanMessage(content=m.content))
        else:
            messages.append(AIMessage(content=m.content))
    messages.append(HumanMessage(content=req.question))

    answer = session["llm"].invoke(messages).content
    return ChatResponse(answer=answer)


@app.delete("/session/{session_id}", summary="Clear a session and free its memory")
async def delete_session(session_id: str):
    """
    Remove the FAISS index and LLM instance for a session.
    Call this when the user clicks 'Clear' in the frontend.
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    del sessions[session_id]
    return {"message": "Session cleared."}


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok", "active_sessions": len(sessions)}
