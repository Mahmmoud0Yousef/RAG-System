📘 PDF Question-Answering Assistant (RAG)
📌 Project Overview

This project is a Retrieval-Augmented Generation (RAG) app built with Streamlit + LangChain + HuggingFace.
It allows you to:

Upload a PDF file 📄

Automatically split the text into chunks

Store embeddings in a FAISS vector database

Ask questions in natural language 🤖

Get answers grounded in the PDF context with cited sources

🚀 How It Works

Upload PDF → The app reads the PDF using PyPDFLoader.

Chunking → Text is split into overlapping chunks with RecursiveCharacterTextSplitter.

Embedding → Each chunk is embedded using sentence-transformers/all-MiniLM-L6-v2.

Vector Store → Chunks are stored in FAISS for efficient similarity search.

Retriever + LLM → Relevant chunks are retrieved and passed to a Flan-T5 model for question answering.

Answer + Sources → The assistant answers your query and shows the supporting document snippets.

🛠️ Tech Stack

Streamlit → Web app UI

LangChain → RAG pipeline (retriever, chains, prompts)

FAISS → Vector database for semantic search

HuggingFace → Flan-T5 for answer generation

PyTorch → For GPU/CPU model inference

📂 Project Structure
📦 pdf-rag-app
 ┣ 📜 app.py                # Main Streamlit app
 ┣ 📜 requirements.txt      # Dependencies
 ┣ 📂 faiss_index           # Saved FAISS database (auto-generated)
 ┗ 📜 temp.pdf              # Uploaded file (temporary)

⚡ Installation
git clone https://github.com/your-repo/pdf-rag-app.git
cd pdf-rag-app
pip install -r requirements.txt

▶️ Run the App
streamlit run app.py


Then open http://localhost:8501
 in your browser.
