import os
from dotenv import load_dotenv
from ingestao import ingest
from rag import criar_rag
load_dotenv()

#"GOOGLE_API_KEY: " + str(os.getenv("GOOGLE_API_KEY"))

if not os.path.exists("db"):
    print("Base não encontrada. Executando ingestão...")
    ingest()

rag = criar_rag()

while True:
    pergunta = input("\nDigite sua pergunta (ou 'sair'): ")

    if pergunta.lower() == "sair":
        break

    resposta = rag.invoke(pergunta)

    print("\nResposta:")
    print(resposta)