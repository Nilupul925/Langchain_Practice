import os

os.environ["UNSTRUCTURED_DISABLE_NOTICE"] = "1"

import tiktoken
from langchain_community.document_loaders import DirectoryLoader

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
