import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import (
    create_history_aware_retriever,
    create_retrieval_chain,
)
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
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

# History awareness: To maintain the context of the conversation, we can use a history-aware retriever. This allows the model to consider previous interactions when generating responses. We can implement this by using a memory mechanism that stores past queries and responses.
contextualize_system_prompt = "Using chat history and the latest user question, just reformulate question if needed and otherwise return it as is"
contextualize_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_prompt
)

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
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

# Create RetrievalQA chain using the LLM, retriever, and prompt template
# 1. Create a RetrievalQA chain using the LLM, retriever, and prompt template
qa_chain = create_stuff_documents_chain(llm, prompt)
# 2. Create a RAG chain
rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

# Store the session histories
store = {}


# Get the session history for a specific session_id
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]


# 3. Conversational RAG chain with session history
conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)


def continue_conversation(session_id: str = "001") -> None:
    """Run an interactive chat loop with support for switching session IDs."""
    print(
        f"Active session: '{session_id}'. "
        "Type '/session <id>' to switch sessions, or 'exit'/'quit' to stop."
    )
    while True:
        user_input = input(f"[{session_id}] You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input.lower().startswith("/session"):
            new_id = user_input[len("/session") :].strip()
            if not new_id:
                new_id = input("Enter new session ID: ").strip()
            if new_id:
                session_id = new_id
                print(f"Switched to session: '{session_id}'\n")
            else:
                print("Session ID unchanged.\n")
            continue

        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id": session_id}},
        )
        print(f"Bot: {response['answer']}\n")


if __name__ == "__main__":
    continue_conversation()
