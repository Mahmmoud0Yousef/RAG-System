# 📘 PDF Question-Answering Assistant (RAG)

A powerful Streamlit application that enables users to upload PDF documents and ask questions about their content using Retrieval-Augmented Generation (RAG) technology.

## 🌟 Features

- **PDF Upload**: Easy drag-and-drop PDF file upload interface
- **Intelligent Text Processing**: Automatically splits PDF content into manageable chunks
- **Semantic Search**: Uses advanced embeddings to find relevant document sections
- **AI-Powered Q&A**: Leverages Google's FLAN-T5 model for accurate question answering
- **Source Citations**: Shows the relevant document sections used to generate answers
- **GPU Acceleration**: Automatically detects and uses GPU when available

## 🛠️ Technologies Used

- **Streamlit**: Web application framework
- **LangChain**: LLM application development framework
- **HuggingFace Transformers**: Pre-trained language models
- **FAISS**: Vector similarity search
- **PyTorch**: Deep learning framework


## 🚀 Installation

1. **Clone or download the repository**
   ```bash
   git clone <your-repository-url>
   cd pdf-qa-assistant
   ```

2. **Install required dependencies**
   ```bash
   pip install streamlit
   pip install langchain
   pip install langchain-community
   pip install langchain-huggingface
   pip install transformers
   pip install torch
   pip install faiss-cpu  # or faiss-gpu if you have CUDA
   pip install sentence-transformers
   pip install pypdf
   ```

   Or install from requirements file:
   ```bash
   pip install -r requirements.txt
   ```


## 🎯 Usage

1. **Run the application**
   ```bash
   streamlit run PDF_Question-Answering_rag.py
   ```

2. **Upload a PDF**
   - Use the file uploader to select your PDF document
   - Wait for the "✅ Database ready!" confirmation message

3. **Ask Questions**
   - Type your question in the text input field
   - Press Enter to get an AI-generated answer
   - View source citations in the expandable "📚 Sources" section

## 🏗️ How It Works

### 1. Document Processing
- **PDF Loading**: Uses PyPDFLoader to extract text from uploaded PDFs
- **Text Splitting**: Breaks documents into 500-character chunks with 100-character overlap
- **Embedding Generation**: Converts text chunks into vector representations using `sentence-transformers/all-MiniLM-L6-v2`

### 2. Vector Storage
- **FAISS Index**: Creates a searchable vector database from document embeddings
- **Local Storage**: Saves the index locally for efficient retrieval

### 3. Question Answering
- **Retrieval**: Finds the 5 most relevant document chunks for each question
- **Generation**: Uses Google's FLAN-T5-small model to generate answers based on retrieved context
- **Source Attribution**: Returns the original text chunks used to generate the answer


```
pdf-qa-assistant/
├── PDF_Question-Answering_rag.py  # Main application file
├── requirements.txt               # Python dependencies
├── faiss_index/                   # Generated vector store (created at runtime)




---

**Happy Question Answering!** 🚀
