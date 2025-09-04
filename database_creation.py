import os
import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_community.vectorstores import Chroma, FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a single PDF file"""
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
    except Exception as e:
        print(f"Error reading {pdf_path}: {str(e)}")
    return text

def build_vectorstore(pdf_paths, vectorstore_type="chroma", persist_directory="./vectorstore"):
    embedding_model = "BAAI/bge-small-en-v1.5"
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )

    all_documents = []
    for pdf_path in pdf_paths:
        if not os.path.exists(pdf_path):
            print(f"Warning: {pdf_path} not found")
            continue

        print(f"Processing: {pdf_path}")
        text = extract_text_from_pdf(pdf_path)
        if text.strip():
            doc = Document(
                page_content=text,
                metadata={"source": pdf_path, "filename": os.path.basename(pdf_path)}
            )
            chunks = text_splitter.split_documents([doc])
            all_documents.extend(chunks)

    print(f"Total chunks created: {len(all_documents)}")

    if vectorstore_type == "chroma":
        vectorstore = Chroma.from_documents(
            documents=all_documents,
            embedding=embeddings,
            persist_directory=persist_directory
        )
        vectorstore.persist()
    elif vectorstore_type == "faiss":
        vectorstore = FAISS.from_documents(documents=all_documents, embedding=embeddings)
        os.makedirs(persist_directory, exist_ok=True)
        vectorstore.save_local(persist_directory)
    else:
        raise ValueError("vectorstore_type must be 'chroma' or 'faiss'")

    print("Database built and saved successfully!")

if __name__ == "__main__":
    pdfs = [
        r"C:\Users\user\Downloads\Agents\crewai-demo-main\Multi-AI-Agent-Systems-with-crewAI\Article_Automation\Credit_Card_Fraud_Detection_Model_Based.pdf"
    ]
    build_vectorstore(pdfs, vectorstore_type="chroma", persist_directory="./my_pdf_vectorstore")
