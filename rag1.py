import os
from langchain_chroma import Chroma   # ✅ new import
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


def load_vectorstore(vectorstore_type="chroma", persist_directory="./vectorstore"):
    embedding_model = "BAAI/bge-small-en-v1.5"
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    if vectorstore_type == "chroma":
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
    elif vectorstore_type == "faiss":
        return FAISS.load_local(
            persist_directory,
            embeddings,
            allow_dangerous_deserialization=True
        )
    else:
        raise ValueError("vectorstore_type must be 'chroma' or 'faiss'")


def search_query(query, k=5, vectorstore_type="chroma", persist_directory="./vectorstore"):
    vectorstore = load_vectorstore(vectorstore_type, persist_directory)
    docs = vectorstore.similarity_search(query, k=k)

    print(f"\nTop {k} results for query: '{query}'\n")
    for i, doc in enumerate(docs):
        print(f"{i+1}. Source: {doc.metadata.get('filename', 'N/A')}")
        print(f"   Content: {doc.page_content[:200]}...\n")


if __name__ == "__main__":
    search_query(
        "What is the main topic discussed?",
        k=5,
        vectorstore_type="chroma",
        persist_directory=r"C:\Users\user\Downloads\Agents\Multi_Agent_RAG\my_pdf_vectorstore")