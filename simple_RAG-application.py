import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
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

# Directly query the vector store for similar documents based on a query

# results = vector_store.similarity_search("what about landscapes?")
# for result in results:
#     print(f"Content: {result.page_content}, Metadata: {result.metadata}")

# Use the embedding model to embed the query and then perform a similarity search

# query_embedding = embedding_model.embed_query("what about landscapes?")
# results = vector_store.similarity_search_by_vector(query_embedding)
# for result in results:
#     print(f"Content: {result.page_content}, Metadata: {result.metadata}")

# A retriever from the vector
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 1})
# K is the number of documents to retrieve based on similarity. In this case, we are retrieving the top 1 most similar document.

# Message template for chatbot
message = """
You are an intelligent chatbot. Answer the following question based on provided context only.

{question}

Context:
{context}
"""

# Chat prompt template for the chatbot
prompt = ChatPromptTemplate.from_messages(
    [
        ("human", message),
    ]
)

# Chain the prompt, retriever, and LLM together
chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm
# RunnablePassthrough is used to pass the question directly to the prompt without any modification.

# To test
response = chain.invoke("what about my name?")
print(f"AI: {response.content}")
