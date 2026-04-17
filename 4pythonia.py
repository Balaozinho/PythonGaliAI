# ============================================================
# IMPORTS
# ============================================================
import os
import pandas as pd
from dotenv import load_dotenv
from langchain_community.document_loaders import UnstructuredExcelLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ============================================================
# ETAPA 1 — Carregar e formatar o Excel
# ============================================================
df = pd.read_excel("perguntas_respostas.xlsx", header=None)
df.columns = ["pergunta", "resposta"]

docs_formatados = [
    Document(
        page_content=f"Pergunta: {row['pergunta']}\nResposta: {row['resposta']}",
        metadata={"linha": i + 1, "fonte": "perguntas_respostas.xlsx"}
    )
    for i, row in df.iterrows()
]
print(f"Documentos formatados: {len(docs_formatados)}")

# ============================================================
# ETAPA 2 — Text Splitter
# ============================================================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(docs_formatados)
print(f"Chunks gerados: {len(chunks)}")

# ============================================================
# ETAPA 3 — EmbeddingsV
# ============================================================
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

# ============================================================
# ETAPA 4 — Vector Store (FAISS)
# ============================================================
vector_store = FAISS.from_documents(chunks, embeddings)
vector_store.save_local("minha_vector_store")
print("Vector store salva em disco.")

# ============================================================
# ETAPA 5 — LLM + Prompt
# ============================================================
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_template("""
Você é um assistente prestativo. Responda a pergunta com base
apenas no contexto abaixo. Se a resposta não estiver no contexto,
diga educadamente que não encontrou essa informação.

Contexto:
{context}

Pergunta: {input}
""")

# ============================================================
# ETAPA 6 — Cadeia RAG via LCEL
# ============================================================
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

def formatar_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa_chain = (
    {"context": retriever | formatar_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ============================================================
# ETAPA 7 — Consultar
# ============================================================
pergunta = "O que o grupo Gali é?"
print(f"\nPergunta: {pergunta}")

resposta = qa_chain.invoke(pergunta)
print(f"Resposta: {resposta}")

# ============================================================
# ETAPA 8 — Consultar com fontes (opcional)
# ============================================================
print("\n--- Chunks recuperados como fonte ---")
docs_recuperados = retriever.invoke(pergunta)
for doc in docs_recuperados:
    print(f"  Linha {doc.metadata['linha']}: {doc.page_content[:80]}...")