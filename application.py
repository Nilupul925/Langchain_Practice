import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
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
        SystemMessage(
            content="You are an intelligent chatbot. Answer the following question."
        ),
        MessagesPlaceholder(variable_name="history"),
        MessagesPlaceholder(variable_name="question"),
        # MessagesPlaceholder want array
    ]
)

# Output Parser(String)
parser = StrOutputParser()

# Conversation history (Array for memory)
history = []

# Chain the prompt, LLM and output parser
chain = prompt | llm | parser
# This sequence is very important

while True:
    question = input("User: ")

    if question != "bye":

        response = chain.invoke(
            {"history": history, "question": [HumanMessage(content=question)]}
        )

        history.extend([HumanMessage(content=question), AIMessage(content=response)])

        print(f"AI: {response}")
    else:
        print("AI: Good Day...")
        break
