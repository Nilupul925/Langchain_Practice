import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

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

# Prompt template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an intelligent chatbot. Answer the following question."),
        ("user", "{question}"),
    ]
)

# Output Parser(String)
parser = StrOutputParser()

# Chain the prompt, LLM and output parser
chain = prompt | llm | parser
# This sequence is very important

question = "What is generative ai"
response = chain.invoke({"question": question})
print(response)
