import os

os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"

import tiktoken
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Initialize the DirectoryLoader with the path to the directory for text files
loader = DirectoryLoader("data_2", glob="**/*.txt")
data_set = loader.load()

# for data in data_set:
#     print("*" * 50)
#     print(f"===>{data.page_content} \n ===> {data.metadata}\n")
#     print("*" * 50)
###############################################################################################
# Calculate the token count of each document in the data_set
token_counts = [len(data.page_content) for data in data_set]
print(token_counts)  # Character counts

###############################################################################################
# Calculate Token counts using tiktoken
# tokenizer_model = tiktoken.encoding_for_model("gemini-3.5-flash-lite") this is not work b/c tiktoken work with openai model only
# But we can use tiktoken.get_encoding("cl100k_base") to get the encoding for the model for gemini-3.5-flash-lite

# Tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")


# The function to calculate the length of tokens using the tokenizer
def calculate_token_length(text):
    tokens = tokenizer.encode(text)
    token_length = len(tokens)
    return token_length


token_counts = [calculate_token_length(data.page_content) for data in data_set]
print(token_counts)  # Token counts

# ###############################################################################################
# Split the text into chunks using RecursiveCharacterTextSplitter using character length function
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150, chunk_overlap=20, length_function=len
)
chunks = text_splitter.split_text(data_set[0].page_content)
print(len(chunks))  # Number of chunks

# ###############################################################################################
# Split the text into chunks using RecursiveCharacterTextSplitter using tokenizer length function
text_splitter_tokenizer = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=20,
    length_function=calculate_token_length,
    separators=["\n\n", "\n", " ", ""],
)
chunks = text_splitter_tokenizer.split_text(data_set[1].page_content)
print(len(chunks))  # Number of chunks
