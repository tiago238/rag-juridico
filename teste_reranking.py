from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import json

load_dotenv()

DIRETORIO_DB = "db"

def recuperar_chunks(pergunta, k=10):
    """Recupera k chunks do vectorstore"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = Chroma(
        persist_directory=DIRETORIO_DB,
        embedding_function=embeddings
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={'k': k})
    docs = retriever.invoke(pergunta)
    
    return docs

def reranking_com_llm(pergunta, docs):
    """Usa o LLM para dar notas de relevância e retorna os 4 melhores"""
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0
    )
    
    # Preparar texto dos chunks
    chunks_text = ""
    for i, doc in enumerate(docs, 1):
        chunks_text += f"\n--- CHUNK {i} ---\n{doc.page_content[:200]}...\n"
    
    # Prompt para reranking
    reranking_prompt = ChatPromptTemplate.from_template("""
    Você é um especialista em classificação de relevância.
    
    Pergunta: {pergunta}
    
    Chunks recuperados:
    {chunks_text}
    
    Avalie cada chunk com uma nota de 0 a 10 indicando sua relevância para responder a pergunta.
    
    Retorne um JSON como o exemplo abaixo, com a nota para cada chunk:
    {{"1": 8, "2": 3, "3": 9, "4": 2, "5": 7, "6": 4, "7": 6, "8": 1, "9": 5, "10": 10}}
    
    Retorne APENAS o JSON, sem explicações adicionais.
    """)
    
    chain = reranking_prompt | llm | StrOutputParser()
    
    resultado = chain.invoke({"pergunta": pergunta, "chunks_text": chunks_text})
    
    # Limpar resposta (remover crase e markdown)
    resultado_limpo = resultado.replace("```json", "").replace("```", "").strip()
    
    # Parsear resultado JSON
    try:
        notas = json.loads(resultado_limpo)
    except json.JSONDecodeError:
        print("❌ Erro ao fazer parse do JSON. Resposta recebida:")
        print(resultado)
        # Retorna os 4 primeiros chunks se falhar
        return docs[:4], {}
    
    # Ordenar chunks por nota e pegar os 4 melhores
    chunks_ordenados = sorted(notas.items(), key=lambda x: x[1], reverse=True)
    melhores_indices = [int(idx) - 1 for idx, score in chunks_ordenados[:4]]
    
    docs_reranked = [docs[i] for i in melhores_indices]
    
    return docs_reranked, notas

def responder_sem_reranking(pergunta):
    """Responde pergunta sem reranking (usando 4 chunks do retriever padrão)"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    vectorstore = Chroma(
        persist_directory=DIRETORIO_DB,
        embedding_function=embeddings
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={'k': 4})
    
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0
    )
    
    prompt = ChatPromptTemplate.from_template("""
    Você é um assistente jurídico.
    Responda apenas com base no contexto abaixo.
    Se não encontrar no contexto, diga que não encontrou na legislação fornecida.

    Contexto:
    {context}

    Pergunta:
    {question}
    """)
    
    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain.invoke(pergunta)

def responder_com_reranking(pergunta):
    """Responde pergunta com reranking"""
    # Recuperar 10 chunks
    docs_10 = recuperar_chunks(pergunta, k=10)
    
    # Reranking com LLM
    docs_4_reranked, notas = reranking_com_llm(pergunta, docs_10)
    
    # Montar contexto com os 4 melhores
    contexto = "\n---\n".join([doc.page_content for doc in docs_4_reranked])
    
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        temperature=0
    )
    
    prompt = ChatPromptTemplate.from_template("""
    Você é um assistente jurídico.
    Responda apenas com base no contexto abaixo.
    Se não encontrar no contexto, diga que não encontrou na legislação fornecida.

    Contexto:
    {contexto}

    Pergunta:
    {pergunta}
    """)
    
    chain = prompt | llm | StrOutputParser()
    
    resposta = chain.invoke({"contexto": contexto, "pergunta": pergunta})
    
    return resposta, docs_4_reranked, notas

def main():
    pergunta = "O fornecedor pode se eximir de responsabilidade?"
    
    print("=" * 80)
    print("🧪 TESTE COMPARATIVO: RERANKING vs SEM RERANKING")
    print("=" * 80)
    print(f"\n❓ Pergunta: {pergunta}\n")
    
    # Resposta SEM reranking
    print("\n" + "=" * 80)
    print("❌ SEM RERANKING (4 chunks do retriever padrão)")
    print("=" * 80)
    resposta_sem = responder_sem_reranking(pergunta)
    print(f"\n📝 Resposta:\n{resposta_sem}")
    
    # Resposta COM reranking
    print("\n\n" + "=" * 80)
    print("✅ COM RERANKING (10 chunks recuperados, 4 melhores selecionados por LLM)")
    print("=" * 80)
    resposta_com, docs_reranked, notas = responder_com_reranking(pergunta)
    
    print(f"\n📊 Notas de Relevância dos 10 chunks:")
    for idx, score in sorted(notas.items(), key=lambda x: int(x[0])):
        print(f"  Chunk {idx}: {score}/10")
    
    print(f"\n🔝 4 Melhores chunks selecionados:")
    for i, doc in enumerate(docs_reranked, 1):
        print(f"\n  Chunk {i}:")
        print(f"    - Fonte: {doc.metadata.get('fonte', 'desconhecida')}")
        print(f"    - Página: {doc.metadata.get('page_label', '?')}")
        print(f"    - Texto: {doc.page_content[:150]}...")
    
    print(f"\n📝 Resposta:\n{resposta_com}")
    
    # Comparação
    print("\n\n" + "=" * 80)
    print("📊 COMPARAÇÃO")
    print("=" * 80)
    print("\n✅ COM RERANKING:")
    print(f"  - Clareza: Contexto selecionado por relevância (4 chunks mais pertinentes)")
    print(f"  - Precisão: Maior, pois LLM filtrou chunks irrelevantes")
    print(f"  - Tamanho: {len('\\n---\\n'.join([doc.page_content for doc in docs_reranked]))} caracteres")
    
    print("\n❌ SEM RERANKING:")
    print(f"  - Clareza: Contexto com possíveis chunks irrelevantes")
    print(f"  - Precisão: Pode incluir informações que distraem da resposta")
    print(f"  - Tamanho: Pode ser maior se houver chunks menos relevantes")

if __name__ == "__main__":
    main()
