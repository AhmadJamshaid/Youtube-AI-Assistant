import os
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFaceEndpoint
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from dotenv import load_dotenv

# Set your custom cache path
os.environ['HF_HOME'] = 'D:/huggingface_cache'
load_dotenv()
os.environ["HF_TOKEN"] = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

video_id = "Hob2BgTOIhA"
full_text = ""

# FIXED: Swapped to a highly available, active free-tier serverless endpoint
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct", 
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)

try:
    yt_api = YouTubeTranscriptApi()
    transcript_list = yt_api.fetch(video_id)
    
    # Extract using the proper dot notation properties of modern API response objects
    full_text = " ".join(item.text for item in transcript_list)
    print("Transcript successfully loaded!")
except TranscriptsDisabled:
    full_text = "Transcript disabled for this video."
except Exception as e:
    print(f"An unexpected error occurred pulling transcript: {e}")

# Safeguard check
if not full_text.strip() or full_text.startswith("Transcript disabled"):
    print("❌ Cannot proceed: Transcript text is empty or disabled.")
    exit()

# Slice text safely into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.create_documents([full_text])
print(f"Generated {len(chunks)} text chunks.")

# Initialize embedding engine
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")

# Instantiate and populate the database store
vector_store = Chroma.from_documents(
    documents=chunks, 
    embedding=embedding,
    collection_name="youtube_qa"
)

# Initialize the retriever engine
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={'k': 4})

# Helper function to stitch retriever document blocks together cleanly
# FIXED: Updated syntax to pull object properties properly using dot notation
def format_docs(docs):
    return "\n\n".join([doc.page_content for doc in docs])

# Define Prompt
prompt = PromptTemplate(
    template="Given the following video transcript chunk context:\n{transcript}\n\nAnswer the question: {query}\nIf you don't find relevant information, explicitly say that you don't know.",
    input_variables=["transcript", "query"]
)

# FIXED: Pull text context by executing a direct query return list rather than the retriever engine itself
query_string = "Tell me basically how everyone was killed and how it was related to this video?"
search_results = retriever.invoke(query_string)

# Manual prompt test debug check
check = prompt.invoke({"transcript": format_docs(search_results), "query": query_string})
print("\n--- Prompt Verification Check ---")
print(check.text)

parser = StrOutputParser()

# 7. Complete the LCEL chain structure
# The inputs map straight into your prompt variables 'transcript' and 'query'
Parallel_Chain = RunnableParallel({
    "transcript": retriever | format_docs, 
    "query": RunnablePassthrough()         
})

# Final Chain Assembly
final_result = Parallel_Chain | prompt | model | parser

# 8. Fire the query through the pipeline
print("\n--- Sending Request to Language Model ---")
answer = final_result.invoke(query_string)

print("\n--- Model Evaluation ---")
print(answer)