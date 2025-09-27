from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_ollama.llms import OllamaLLM
from langchain_chroma import Chroma
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain import hub
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import streamlit as st
import tempfile
import os

st.title("ChatPDF")
st.write("---")

# loader = PyPDFLoader("./unsu.pdf")
# pages = loader.load_and_split()
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
st.write("---")

def pdf_to_documents(uploaded_file):
    temp_dir = tempfile.TemporaryDirectory()
    temp_filepath = os.path.join(temp_dir.name, uploaded_file.name)
    # temp_filepath = os.path.join("D:\\ai_test\\hanbit-langchain\\chapter 07\\pdf", uploaded_file.name)
    print(temp_filepath)
    with open(temp_filepath, "wb") as f: # write in binary to a temp file
        f.write(uploaded_file.getvalue())
    loader = PyPDFLoader(temp_filepath)
    pages = loader.load_and_split()
    return pages

# print(f"{pages[0].metadata}\n")
# print(pages[0].page_content)

if uploaded_file is not None:
    pages = pdf_to_documents(uploaded_file)

    #Splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=20,
        length_function=len,
        is_separator_regex=False,
    )

    texts = text_splitter.split_documents(pages)
    # print(texts[0].page_content)

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    db = Chroma.from_documents(texts, embeddings, collection_name="pdf", persist_directory="./chroma_db")

    st.header("Ask questions about your PDF")
    question = st.text_input("Ask a question about your PDF file")
    
    if st.button("Get Answer"):
        with st.spinner("Generating answer..."):          
            llm = OllamaLLM(model="gemma3:4b", temperature=0.7)

            retriever_from_llm = MultiQueryRetriever.from_llm(
                retriever=db.as_retriever(), llm=llm
            )

            prompt = hub.pull("rlm/rag-prompt")

            # human
            # You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
            # If you don't know the answer, just say that you don't know. 
            # Use three sentences maximum and keep the answer concise.
            # Question: {question} 
            # Context: {context} 
            # Answer:

            def format_docs(docs):
                return "\n\n".join(doc.page_content for doc in docs)
            rag_chain = (
                {"context": retriever_from_llm | format_docs, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )

            result = rag_chain.invoke(question)
            st.write(result)

            # > python .\test.py
            # 아내의 식사 욕구를 충족시키기 위해 설렁탕을 사다 놓았습니다. 
            # 아내는 설렁탕을 먹지 못하자 김첨지는 괴상하게 걱정하며 아내에게 설렁탕을 사다 줄 수 있었습니다. 
            # 그는 아내의 식사 욕구를 충족시키기 위해 설렁탕을 사다 놓았습니다.

 