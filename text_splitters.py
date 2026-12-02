from langchain_community.document_loaders import DirectoryLoader

# Initialize the DirectoryLoader with the path to the directory for text files
loader = DirectoryLoader("data_2", glob="**/*.txt")
data_set = loader.load()

# for data in data_set:
#     print("*" * 50)
#     print(f"===>{data.page_content} \n ===> {data.metadata}\n")
#     print("*" * 50)
