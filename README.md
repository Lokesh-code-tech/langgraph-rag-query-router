# 📚 RAG-Based Smart Document Q&A using LangGraph

This project implements a **Retrieval-Augmented Generation (RAG)** system using **LangChain + LangGraph** that intelligently decides whether to answer a question using:
- 📄 Document-based retrieval (RAG)
- 🧠 Direct LLM knowledge

---

## 🚀 Features

- 🔀 **Dynamic Routing (LangGraph)**
  - Classifies user queries into:
    - `rag` → uses document retrieval
    - `direct` → answers using LLM

- 📄 **Document Understanding**
  - Loads PDF documents
  - Uses **Semantic Chunking** for better context splitting

- 🔎 **Vector Search**
  - Uses **ChromaDB** for persistent storage
  - Efficient similarity-based retrieval

- 🧠 **LLM Integration**
  - OpenAI model for:
    - Classification
    - Answer generation

- 🧩 **Modular Graph Design**
  - Built using LangGraph nodes:
    - Classifier Node
    - RAG Node
    - Direct Answer Node

---

## 📦 Tech Stack

- **LangChain**
- **LangGraph**
- **ChromaDB**
- **OpenAI API**
- **Python**

---
