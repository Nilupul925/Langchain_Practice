from langchain_community.document_loaders import (
    DirectoryLoader,
    PyPDFDirectoryLoader,
    PyPDFLoader,
    TextLoader,
)

# Initialize the TextLoader with the path to the text file
loader_txt = TextLoader("data/example_txt_file.txt")
# Load the text data
txt_data = loader_txt.load()
# txt_data = [Document(page_content='Text content', metadata={'source': 'directory'})]
print(txt_data[0].page_content)

# Initialize the directoryLoader with the path to the directory and a glob pattern for text files
loader_directory = DirectoryLoader("data/txt_folder", glob="**/*.txt")
data_set = loader_directory.load()
for data in data_set:
    print(f"{data.page_content} \n {data.metadata}\n")


# Initialize the PyPDFLoader with the path to the PDF file
loader_pdf = PyPDFLoader("data/example_pdf_file.pdf")
pdf_data = loader_pdf.load()
print(pdf_data[0].page_content)

# Initialize the PyPDFDirectoryLoader with the path to the directory containing PDF files
loader_pdf_directory = PyPDFDirectoryLoader("data/pdf_folder")
pdf_directory_data = loader_pdf_directory.load()
for data in pdf_directory_data:
    print(f"{data.page_content} \n {data.metadata}\n")
