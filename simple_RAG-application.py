import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# API key setup
load_dotenv()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

# Initialize gemini model
llm = ChatOpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    # Read gemini api using openai sdk
    model="gemini-3.5-flash-lite",
    temperature=0,
)

embedding_model = OpenAIEmbeddings(
    model="gemini-embedding-001",
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    check_embedding_ctx_length=False,
)

# Define a list of documents with content and metadata
documents = [
    Document(
        page_content="My name is John Doe, I am a software engineer with 10 years of experience, I love programming in Python and JavaScript, I have worked on various web development projects.",
        metadata={"source": "personal data"},
    ),
    Document(
        page_content="The island of Maui is known for its beautiful beaches and volcanic landscapes.",
        metadata={"source": "island data"},
    ),
]

# Initialize the vector store using the documents and embedding model
vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
)
