from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os

load_dotenv()

DIRETORIO_DB = "db"

def testar_retriever():
    # Criar embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Carregar vectorstore
    vectorstore = Chroma(
        persist_directory=DIRETORIO_DB,
        embedding_function=embeddings
    )
    
    # Criar retriever com  k=5
    retriever = vectorstore.as_retriever(search_kwargs={'k': 5})

    # Criar retriever com MMR e k=5
    #retriever = vectorstore.as_retriever(search_type='mmr', search_kwargs={'k': 5})

    # Perguntas para testar
    perguntas = [
        "O fornecedor pode se eximir de responsabilidade?",
        "Em que casos o consentimento é obrigatório?"
    ]

    for pergunta in perguntas:
        print(f"\n🔍 Pergunta: {pergunta}")
        print("=" * 50)

        # Buscar documentos relevantes
        docs = retriever.invoke(pergunta)

        for i, doc in enumerate(docs, 1):
            print(f"\n📄 Chunk {i}:")
            print(f"Texto: {doc.page_content[:300]}..." if len(doc.page_content) > 300 else f"Texto: {doc.page_content}")
            print(f"Metadados: {doc.metadata}")
            print("-" * 30)

if __name__ == "__main__":
    testar_retriever()