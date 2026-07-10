#IMPORTANDO AS BIBLIOTECAS NECESSÁRIAS
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


#CONFIGURANDO A ABA DA PÁGINA
st.set_page_config(
    page_title="MINECRAFT AI",
    page_icon="😁",
    layout="centered"
)

#CHAMAR A MINHA API DENTRO DO MEU SCRIPT
load_dotenv()

st.title("1. ENVIE SUA PLANILHA")

#CRIANDO FUNÇÕES AUXILIARES
def carregar_excel(arquivo_excel) -> list[Document]: #Criando uma função para transformar as linhas do excel em Document (LangChain)
    df = pd.read_excel(arquivo_excel, header=None) #criamos um dataframe "tabela"
    df.columns = ["pergunta", "resposta"]

    docs = [
        Document(
            page_content=f"Pergunta: {row['pergunta']}\nResposta: {row['resposta']}",
            metadata={"linha": i + 1, "fonte": arquivo.name}
        )
        for i, row in df.iterrows()
    ]
    return docs

#CRIAMOS A VECTOR STORE
def criar_vector_store(docs: list[Document]) -> FAISS:
    #divide os docs em chunks e depois armazena em uma vector store (FAISS)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    #VOU EMBEDAR TEXTOS PARA NÚMEROS 
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def criar_chain (vector_store: FAISS):
    #MONTAREMOS O RAG (RETRIEVER AUGMENTED GENERATED) -> PROMPT -> LLM -> PARSEAMENTO
    llm = ChatOpenAI (model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template ( """Você é um assistente de IA especialista em tirar dúvidas sobre o Minecraft. 
    Responda exatamente as perguntas conforme o que está documentado no Excel que você tem 
    armazenado na sua vector store. Caso você não saiba, responda que não sabe exclusivamente. 
    Isso vai evitar que você alucine.   
    
    Context: {context}

    Pergunta: {pergunta}

    """)

    retriever = vector_store.as_retriever(search_kwargs={"k": 3}) #estou selecionado as 3 melhores chunks da minha vector store

    #PARSEAMENTO -> FORMATAR A SAÍDA DE DADOS NÃO ESTRUTURADOS 
    def formatar_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs) #OPERADOR TERNÁRIO

    chain = (
        {"context": retriever | formatar_docs, "pergunta": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ============================================================
# ETAPA 1 — UPLOAD DO ARQUIVO
# ============================================================
st.subheader("📂 1. Envie sua planilha")

# st.file_uploader → widget de upload. Retorna None se nada foi enviado.
arquivo = st.file_uploader(
    label="Selecione o arquivo Excel (.xlsx)",
    type=["xlsx"],
    help="A planilha deve ter duas colunas: pergunta e resposta (sem cabeçalho)."
)

# ============================================================
# ETAPA 2 — PROCESSAMENTO (só roda se o arquivo foi enviado)
# ============================================================

# st.session_state → dicionário que PERSISTE entre reruns do Streamlit.
# Usamos ele para guardar a chain depois de criada, evitando reprocessar
# o arquivo toda vez que o usuário digita uma pergunta.

if arquivo is not None:

    if st.button("CARREGAR PLANILHA", type="primary"):

        with st.spinner("Lendo o excel que você fez o upload"):
            docs = carregar_excel(arquivo)
            vector_store = criar_vector_store(docs)
            chain2 = criar_chain(vector_store)

            #vamos configurar a session state 
            st.session_state['chain2'] = chain2
            st.session_state['docs'] = len(docs)
            st.session_state['historico'] = []
        
        #CONFIGUREM UMA MENSAGEM DE QUE A SESSION STATE FOI CARREGADA COM SUCESSO
        st.success("SESSION STATE CARREGADA COM SUCESSO")


# ============================================================
# ETAPA 3 — CHAT (só aparece se já processamos o arquivo)
# ============================================================

if "chain2" in st.session_state:
    st.divider()
    st.subheader("DIGITE A SUA PERGUNTA: ")

    #EXIBE O HISTÓRICO DA CONVERSA
    for msg in st.session_state['historico']:
        with st.chat_message['role']:
            st.markdown(msg['content'])
    
    pergunta = st.chat_input("Digite a sua pergunta")

    if pergunta: 
        with st.chat_message['user']:
            st.markdown(pergunta)

        with st.chat_message['assistant']:
            resposta = st.write_stream(
                st.session_state['chain2'].stream(pergunta)
            )

        #Criando as listas de msg para guardar o histórico de interação entre usuario e o assistant
        st.session_state['historico'].append({"role":"user", "content": pergunta})
        st.session_state['historico'].append({"role":"assistant", "content": resposta}) #memoria do assistant


else:
    # Mensagem de orientação enquanto o arquivo não foi processado
    st.info("⬆️ Envie e processe uma planilha para começar a conversar.")