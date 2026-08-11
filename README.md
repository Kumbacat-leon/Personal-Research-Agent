# Personal Research Agent

A lightweight local AI Agent integrating **Agent Routing, Vector RAG, Tool Calling, Conversation Memory, FAISS Semantic Search, and Local LLM Generation**.

The project is designed as a practical research assistant that can answer general questions, perform calculations, retrieve information from uploaded PDF/TXT documents, and generate grounded answers using a local large language model.

---

## Features

- Agent Router for automatic task classification
- PDF / TXT document upload
- Multilingual semantic embedding
- FAISS vector similarity search
- Retrieval-Augmented Generation (RAG)
- Local LLM generation with Ollama + Qwen2.5
- Calculator Tool
- Short-term Conversation Memory
- Streamlit interactive interface
- Vector index caching
- Embedding model caching
- Retrieval latency monitoring
- Fully local inference without requiring a cloud API key

---

## System Architecture

```text
User Query
    │
    ▼
Agent Router
    │
    ├── Calculator Tool
    │
    ├── Conversation Memory
    │
    ├── General LLM
    │       │
    │       ▼
    │   Ollama + Qwen2.5
    │
    └── Vector RAG
            │
            ▼
        PDF / TXT
            │
            ▼
       Text Chunking
            │
            ▼
 Multilingual Embedding
            │
            ▼
     FAISS Vector Index
            │
            ▼
     Semantic Retrieval
            │
            ▼
       Top-K Context
            │
            ▼
    Ollama + Qwen2.5
            │
            ▼
     Grounded Answer
```

---

## Technology Stack

| Component       | Technology                            |
| --------------- | ------------------------------------- |
| Language        | Python 3.11                           |
| UI              | Streamlit                             |
| Local LLM       | Qwen2.5 via Ollama                    |
| Embedding       | paraphrase-multilingual-MiniLM-L12-v2 |
| Vector Database | FAISS                                 |
| PDF Parsing     | pypdf                                 |
| Semantic Search | Sentence Transformers                 |
| Memory          | Custom short-term conversation memory |
| Tool Calling    | Custom Calculator Tool                |

---

## Agent Routes

The Agent automatically selects an appropriate route depending on the user request.

### General LLM

Example:

```text
User:
请用三句话介绍RAG。

Route: llm
Tool: ollama_qwen2.5
```

### Vector RAG

Example:

```text
User:
这个候选人有哪些AI相关实践？

Route: rag
Tool: vector_rag_retriever
```

The system retrieves relevant document chunks using multilingual embeddings and FAISS before passing the retrieved context to the local LLM.

### Calculator Tool

Example:

```text
User:
125 * 8 + 50

Route: calculator
Tool: calculator_tool

Answer:
1050
```

### Conversation Memory

Example:

```text
User:
35 * 10

User:
我刚才问了什么

Route: memory
Tool: conversation_memory

Answer:
Your previous question was: 35 * 10
```

---

## RAG Pipeline

The document question-answering pipeline consists of:

```text
Document
   ↓
Text Extraction
   ↓
Chunking
   ↓
Multilingual Embedding
   ↓
FAISS Vector Index
   ↓
Top-K Semantic Retrieval
   ↓
Local LLM Generation
   ↓
Grounded Answer
```

The current system supports both Chinese and English document queries.

---

## Performance Optimization

During development, repeated Streamlit reruns initially caused the embedding model and vector index to be rebuilt multiple times.

The project was optimized using:

- Streamlit resource caching
- Lazy loading of the embedding model
- SHA-256 document fingerprinting
- Vector index reuse
- Ollama model keep-alive
- Retrieval latency monitoring

For a small resume document, FAISS retrieval latency can reach approximately the **tens-of-milliseconds level** after initialization.

---

## Project Structure

```text
Personal-Research-Agent/
│
├── app.py
├── agent.py
├── llm.py
├── memory.py
├── tools.py
├── rag.py
├── vector_rag.py
├── streamlit_app.py
│
├── requirements.txt
├── README.md
├── .gitignore
├── .env
│
├── data/
│   ├── agent_notes.txt
│   └── uploads/
│
└── screenshots/
```

---

## Installation

Create and activate a Python environment.

```bash
conda create -n personal-research-agent python=3.11 -y
conda activate personal-research-agent
```

Install Python dependencies.

```bash
pip install -r requirements.txt
```

Install Ollama and download the local model.

```bash
ollama pull qwen2.5:1.5b
```

---

## Run

Start the Streamlit application:

```bash
python -m streamlit run streamlit_app.py
```

Then open:

```text
http://localhost:8501
```

Upload a PDF or TXT document from the sidebar and start asking questions.

---

## Demo

### Vector RAG + Local LLM

![Vector RAG Demo](screenshots/01_rag_demo.png)

### General LLM Routing

![LLM Router Demo](screenshots/02_llm_router_demo.png)

### Tool Calling and Conversation Memory

![Agent Tools Demo](screenshots/03_agent_tools_demo.png)
## Example Use Cases

The Agent can be used for:

- Resume analysis
- Research paper retrieval
- Technical document question answering
- Local knowledge-base assistants
- Research note exploration
- AI Agent architecture experimentation

---

## Current Limitations

This project is currently a lightweight prototype.

Potential future improvements include:

- Multiple-document knowledge bases
- Persistent long-term memory
- Hybrid BM25 + Vector Retrieval
- Reranking models
- Agent workflow orchestration with LangGraph
- Web Search Tool
- Structured evaluation datasets
- RAG retrieval quality evaluation
- Docker deployment

---

## Project Motivation

This project was built to explore practical AI Agent engineering, including task routing, tool usage, semantic retrieval, conversational memory, local LLM deployment, system integration, and latency optimization.

The focus is not only on calling a language model, but on building a complete and observable Agent workflow around it.

---

## Author

Computer Science Master's Student

Research interests:

- Artificial Intelligence
- AI Agents
- Retrieval-Augmented Generation
- Computer Vision
- Image Processing
- AI System Evaluation
