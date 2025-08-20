import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch


device = 0 if torch.cuda.is_available() else -1


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


model_name = "google/flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

llm_pipeline = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=256,
    temperature=0.7,
    device=device
)
llm = HuggingFacePipeline(pipeline=llm_pipeline)



def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    return splitter.split_documents(documents)



def build_vector_store(docs):
    store = FAISS.from_documents(docs, embeddings)
    store.save_local("faiss_index")
    return store



prompt_template = """
Use the following context to answer the question accurately. 
If the answer is not in the context, say "I don't know."

Context: {context}
Question: {question}

Answer:
"""
PROMPT = PromptTemplate(template=prompt_template, input_variables=["context","question"])



st.title("📘 PDF Question-Answering Assistant")

uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_file:
    with open("temp.pdf","wb") as f:
        f.write(uploaded_file.getvalue())

    docs = load_pdf("temp.pdf")
    vectorstore = build_vector_store(docs)
    st.success("✅ Database ready!")

    retriever = vectorstore.as_retriever(search_kwargs={"k":5})
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True   
    )

    query = st.text_input("Ask your question:")
    if query:
        result = qa_chain.invoke({"query": query})


        seen = set()
        unique_sources = []
        for doc in result["source_documents"]:
            text = doc.page_content.strip()
            if text not in seen:
                seen.add(text)
                unique_sources.append(text)



        st.markdown("### ✅ Answer:")
        st.write(result["result"])



        with st.expander("📚 Sources"):
            for i, src in enumerate(unique_sources, 1):
                st.markdown(f"**{i}.** {src[:400]}{'...' if len(src) > 400 else ''}")
