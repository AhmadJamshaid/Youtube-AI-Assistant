import os
import re
import streamlit as st
from dotenv import load_dotenv

# Set page configs
st.set_page_config(
    page_title="YouTube AI Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main {
        background-color: #0f1115;
        color: #e2e8f0;
    }
    
    h1, h2, h3 {
        color: #f8fafc;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    
    .stButton>button {
        background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.2);
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(239, 68, 68, 0.4);
        background: linear-gradient(135deg, #f87171 0%, #dc2626 100%);
        color: white;
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.4);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
    }
</style>
""", unsafe_allow_html=True)

# Imports from LangChain & YouTube API
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

# Initialize cache configurations
os.environ['HF_HOME'] = 'D:/huggingface_cache'
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

# Extract video ID from URL helper
def extract_video_id(url: str) -> str:
    pattern = r"(?:v=|\/embed\/|\/1\/|\/v\/|https:\/\/youtu\.be\/|\/shorts\/|^)([a-zA-Z0-9_-]{11})"
    match = re.search(pattern, url)
    if match:
        return match.group(1)
    return ""

# Cached model resources initialization
@st.cache_resource
def load_llm_and_embeddings():
    # Load model and embedding engines once
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")
    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct", 
        task="text-generation"
    )
    model = ChatHuggingFace(llm=llm)
    return model, embeddings

# Cached transcript/Chroma database construction
@st.cache_resource
def load_and_index_transcript(video_id: str, _embeddings):
    try:
        yt_api = YouTubeTranscriptApi()
        transcript_list = yt_api.fetch(video_id)
        full_text = " ".join(item.text for item in transcript_list)
    except TranscriptsDisabled:
        raise ValueError("Transcripts are disabled/unavailable for this YouTube video.")
    except Exception as e:
        raise ValueError(f"Failed to retrieve transcript: {e}")
        
    if not full_text.strip():
        raise ValueError("Extracted video transcript is empty.")
        
    # Chunk text
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([full_text])
    
    # Store in memory Vector DB
    vector_store = Chroma.from_documents(
        documents=chunks, 
        embedding=_embeddings,
        collection_name=f"youtube_qa_{video_id}"
    )
    return vector_store

# Main layout UI
st.title("🎬 YouTube AI Assistant")
st.markdown("Interact and query any YouTube video's transcript directly using LangChain & RAG.")

# Sidebar for Video URL input
with st.sidebar:
    st.markdown("### 🔗 Video Configuration")
    video_url = st.text_input(
        "YouTube Video Link",
        placeholder="https://www.youtube.com/watch?v=...",
        help="Paste any standard YouTube video URL."
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Engine Status")
    status_container = st.empty()

# Run initialization checks
if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
    st.error("🔑 HUGGINGFACEHUB_API_TOKEN is missing. Please configure it in your `.env` file.")
    st.stop()

# Load base model engines
try:
    with st.spinner("Initializing models..."):
        model, embeddings = load_llm_and_embeddings()
    status_container.success("🤖 Models Loaded Successfully")
except Exception as e:
    st.error(f"Failed to load AI model engines: {e}")
    st.stop()

# Handle Video Indexing
video_id = extract_video_id(video_url) if video_url else ""

if video_id:
    # Handle state management when switching videos
    if "current_video_id" not in st.session_state or st.session_state.current_video_id != video_id:
        st.session_state.current_video_id = video_id
        st.session_state.messages = [] # Clear history on video switch
        st.session_state.is_indexed = False
        
    if not st.session_state.is_indexed:
        try:
            with st.spinner("Fetching transcript & building index..."):
                vector_store = load_and_index_transcript(video_id, embeddings)
            st.session_state.is_indexed = True
            st.toast("✅ Video Indexed Successfully!")
        except Exception as e:
            st.error(f"❌ Indexing Failed: {e}")
            st.stop()
            
    # Retrieve vector store if already indexed
    if st.session_state.is_indexed:
        vector_store = load_and_index_transcript(video_id, embeddings)
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={'k': 4})
        
        # Build RAG Chain
        def format_docs(docs):
            return "\n\n".join([doc.page_content for doc in docs])
            
        prompt = PromptTemplate(
            template="Given the following video transcript chunk context:\n{transcript}\n\nAnswer the question: {query}\nIf you don't find relevant information, explicitly say that you don't know.",
            input_variables=["transcript", "query"]
        )
        
        parser = StrOutputParser()
        
        parallel_chain = RunnableParallel({
            "transcript": retriever | format_docs, 
            "query": RunnablePassthrough()         
        })
        
        rag_chain = parallel_chain | prompt | model | parser
        
        # Display Video Preview in sidebar
        with st.sidebar:
            st.markdown(f"**Loaded Video ID:** `{video_id}`")
            st.image(f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg", use_container_width=True)
            
        # Chat interface window
        st.markdown("### 💬 Chat with the Video")
        
        # Render Chat History
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                
        # Handle chat query inputs
        if user_query := st.chat_input("Ask a question about this video..."):
            with st.chat_message("user"):
                st.write(user_query)
            st.session_state.messages.append({"role": "user", "content": user_query})
            
            with st.chat_message("assistant"):
                with st.spinner("Analyzing transcript..."):
                    try:
                        response = rag_chain.invoke(user_query)
                        st.write(response)
                        st.session_state.messages.append({"role": "assistant", "content": response})
                    except Exception as err:
                        st.error(f"Error querying model: {err}")
else:
    st.info("💡 Please enter a valid YouTube video URL in the sidebar to begin chatting.")
