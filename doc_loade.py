from langchain_community.document_loaders import DirectoryLoader, TextLoader

# Initialize the TextLoader with the path to the text file
loader = TextLoader("data/example_txt_file.txt")
# Load the text data
txt_data = loader.load()
# txt_data = [Document(page_content='Text content', metadata={'source': 'directory'})]
print(txt_data[0].page_content)

# Initialize the directoryLoader with the path to the directory and a glob pattern for text files
loader_directory = DirectoryLoader("data/txt_folder", glob="**/*.txt")

data_set = loader_directory.load()

for data in data_set:
    print(f"{data.page_content} \n {data.metadata}\n")
