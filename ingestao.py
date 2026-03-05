from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
from dotenv import load_dotenv

load_dotenv()

CAMINHO_DADOS = "dados"
DIRETORIO_DB = "db"

def ingest():
    documentos = []
    
    arquivos = {
        "CDC_2025.pdf": "cdc",
        "Lei_geral_protecao_dados_pessoais_1ed.pdf": "lgpd"
    }

    for nome_arquivo, fonte in arquivos.items():
        caminho_completo = os.path.join(CAMINHO_DADOS, nome_arquivo)
        
        print(f"Carregando: {caminho_completo}")  # debug
        
        loader = PyPDFLoader(caminho_completo)
        paginas = loader.load()

        for pagina in paginas:
            pagina.metadata["fonte"] = fonte
            documentos.append(pagina)
    
    # 📊 Estatísticas
    total = len(documentos)
    total_cdc = len([doc for doc in documentos if doc.metadata["fonte"] == "cdc"])
    total_lgpd = len([doc for doc in documentos if doc.metadata["fonte"] == "lgpd"])

    print("=== ESTATÍSTICAS ===")
    print(f"Total de documentos carregados: {total}")
    print(f"CDC: {total_cdc}")
    print(f"LGPD: {total_lgpd}")    

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=3000,
        chunk_overlap=800
    )

    chunks = splitter.split_documents(documentos)

    # 🔥 Embeddings locais (sem quota)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DIRETORIO_DB
    )

    print("Ingestão concluída com sucesso!")
    
    return chunks