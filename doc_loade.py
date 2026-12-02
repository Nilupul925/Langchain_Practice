from langchain_community.document_loaders import (
    BSHTMLLoader,
    CSVLoader,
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
print("*" * 50)
print(txt_data[0].page_content)
print("*" * 50)

# Initialize the directoryLoader with the path to the directory and a glob pattern for text files
loader_directory = DirectoryLoader("data/txt_folder", glob="**/*.txt")
data_set = loader_directory.load()
for data in data_set:
    print("*" * 50)
    print(f"{data.page_content} \n === {data.metadata}\n")
    print("*" * 50)


# Initialize the PyPDFLoader with the path to the PDF file
loader_pdf = PyPDFLoader("data/example_pdf_file.pdf")
pdf_data = loader_pdf.load()
print("*" * 50)
print(pdf_data[0].page_content)
print("*" * 50)

# Initialize the PyPDFDirectoryLoader with the path to the directory containing PDF files
loader_pdf_directory = PyPDFDirectoryLoader("data/pdf_folder")
pdf_directory_data = loader_pdf_directory.load()
for data in pdf_directory_data:
    print("*" * 50)
    print(f"{data.page_content} \n === {data.metadata}\n")
    print("*" * 50)

# Initialize the CSVLoader with the path to the CSV file
loader_csv = CSVLoader("data/example_csv_file.csv")
csv_data = loader_csv.load()
print("*" * 50)
print(csv_data[0].page_content)
print("*" * 50)

# Initialize the BSHTMLLoader with the path to the HTML file
loader_html = BSHTMLLoader("data/example_html_file.html")
html_data = loader_html.load()
print("*" * 50)
print(html_data[0].page_content)
print("*" * 50)
