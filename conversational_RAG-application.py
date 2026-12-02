import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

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

# Embedding model setup
embedding_model = OpenAIEmbeddings(
    model="gemini-embedding-001",
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    check_embedding_ctx_length=False,
)

# Setup the PyPDFLoader with the path to the PDF file
loader_pdf = PyPDFLoader("data_3/codeprolk.pdf")
pdf_data = loader_pdf.load()

# print(len(pdf_data)) = 4 Number of pages in the PDF

# Split the pdf into chunks using RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
chunks = text_splitter.split_documents(pdf_data)

# print(len(chunks)) = 20 Number of chunks in the PDF

# Setup the vector store using the documents and embedding model
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
)

# A retriever from the vector store
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 1})

# System prompt for the LLM
system_prompt = """
You are an intelligent chatbot. Answer the following question based on provided context only.
If you don't know the answer, say "I don't know" and do not make up an answer.

Context: {context}
"""
# Create a prompt template for the LLM
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{user_input}"),
    ]
)

# Create RetrievalQA chain using the LLM, retriever, and prompt template
# 1. Create a RetrievalQA chain using the LLM, retriever, and prompt template
qa_chain = create_stuff_documents_chain(llm, prompt)
# 2. Create a RAG chain
rag_chain = create_retrieval_chain(retriever, qa_chain)
