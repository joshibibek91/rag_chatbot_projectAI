import io
import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
import os

from dotenv import load_dotenv
load_dotenv()  # loads GOOGLE_API_KEY from .env when running locally

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is not set. Add it to your .env file.")
    st.stop()

st.set_page_config(page_title="Document Q&A", layout="centered")
st.title("📄 Document Q&A (Online RAG with Gemini)")

# Render the loaded-file banner before initializing defaults so it appears on
# the very first rerun after indexing (session state already contains the key).
if "loaded_filename" in st.session_state:
    col1, col2 = st.columns([4, 1])
    with col1:
        st.success(f"✅ Loaded: {st.session_state.loaded_filename}")
    with col2:
        if st.button("🗑️ Clear"):
            st.session_state.clear()
            st.rerun()

# Initialize session state keys so later reads never raise KeyError
if "retriever" not in st.session_state:
    st.session_state.retriever = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "loaded_filename" not in st.session_state:
    st.session_state.loaded_filename = None
# messages stores the full chat thread: [{"role": "user"|"assistant", "content": str}]
if "messages" not in st.session_state:
    st.session_state.messages = []

uploaded_file = st.file_uploader("Upload a .txt, .csv, or .pdf file", type=["txt", "csv", "pdf"])

# Re-index only when a new file is uploaded; comparing names avoids re-processing
# the same document on every Streamlit rerun triggered by other interactions.
if uploaded_file and uploaded_file.name != st.session_state.loaded_filename:
    with st.spinner("Indexing document..."):
        try:
            if uploaded_file.name.endswith(".pdf"):
                # Extract text from each page; pages with no selectable text return None
                reader = PdfReader(io.BytesIO(uploaded_file.read()))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                text = uploaded_file.read().decode("utf-8")

            # chunk_overlap=50 ensures sentences cut at a chunk boundary still
            # appear in the neighbouring chunk, preserving local context.
            split_docs = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50
            ).split_documents([Document(page_content=text)])

            embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
            # k=4: retrieve the 4 most semantically similar chunks per query
            st.session_state.retriever = FAISS.from_documents(
                split_docs, embedding
            ).as_retriever(search_kwargs={"k": 4})

            # temperature=0 keeps answers deterministic and factual
            st.session_state.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash-lite", temperature=0
            )

            st.session_state.loaded_filename = uploaded_file.name
            # Clear chat history whenever a new document is loaded
            st.session_state.messages = []
            st.success(f"✅ Indexed {len(split_docs)} chunks from '{uploaded_file.name}'")
        except Exception as e:
            st.error(f"❌ {e}")

# Gate all Q&A UI behind a loaded document; st.stop() prevents the rest of the
# page from rendering so the user sees a clear call-to-action instead of a
# broken input field.
if st.session_state.retriever is None:
    st.warning("👆 Please upload a document first.")
    st.stop()

# Render the full conversation history as chat bubbles (user right, assistant left)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# st.chat_input stays pinned at the bottom and re-renders automatically after each submit
if user_input := st.chat_input("Ask a question about the document..."):
    # Immediately show the user bubble before waiting for the LLM
    with st.chat_message("user"):
        st.write(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Retrieve relevant document chunks for the current question
                docs = st.session_state.retriever.invoke(user_input)
                context = "\n\n".join(d.page_content for d in docs)

                # Build the messages array passed to the LLM:
                #   SystemMessage  — grounding context from the retrieved chunks
                #   HumanMessage / AIMessage pairs — full prior turns so the model
                #     can resolve follow-ups like "tell me more about that"
                #   HumanMessage   — the current question
                history = [SystemMessage(
                    content=f"Answer based only on this context:\n\n{context}"
                )]
                for m in st.session_state.messages[:-1]:  # exclude the just-appended turn
                    if m["role"] == "user":
                        history.append(HumanMessage(content=m["content"]))
                    else:
                        history.append(AIMessage(content=m["content"]))
                history.append(HumanMessage(content=user_input))

                answer = st.session_state.llm.invoke(history).content
                st.write(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"❌ {e}")
