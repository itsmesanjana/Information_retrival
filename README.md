# 🚀 Semantic Search using Embeddings (GenAI Concept Project)

This project demonstrates a **Semantic Search application** built using **text embeddings** and **cosine similarity**, forming the core **retrieval layer of Retrieval-Augmented Generation (RAG) systems**.

Instead of relying on traditional keyword matching, the application understands the **semantic meaning** of user queries and retrieves the most relevant document accordingly.

---

## 📌 Project Overview

In modern GenAI applications, especially RAG systems, retrieving the *right context* is more important than generating text.  
This project focuses on building that **retrieval component** using sentence embeddings.

The system:
1. Converts documents into vector embeddings
2. Converts user queries into embeddings
3. Computes similarity using cosine similarity
4. Returns the most relevant document along with its similarity score

---

## 🧠 Core Concepts Used

- **Text Embeddings**
- **Semantic Search**
- **Cosine Similarity**
- **Vector-based Retrieval**
- **Foundational RAG Architecture**

> ⚠️ Note: This project implements the **retrieval layer** of RAG.  
> In a full RAG pipeline, the retrieved document would be passed to an LLM for answer generation.

---

## ⚙️ Tech Stack

- **Python**
- **Streamlit** – Interactive web application
- **SentenceTransformers**
  - Model: `all-MiniLM-L6-v2`
- **NumPy**
- **Pandas**

---

## 📂 Dataset / Documents

The application uses domain-specific documents (e.g., Smart Healthcare System) such as:
- Patient Appointment Scheduling
- Electronic Health Records
- AI-Based Disease Risk Prediction
- Hospital Resource Management
- Medical Imaging and Diagnostics

Each document is embedded into a vector space for semantic comparison.

---

## 🔍 How It Works

1. Documents are converted into embeddings using SentenceTransformers
2. User query is converted into an embedding
3. **Cosine similarity** is calculated between query and document embeddings
4. The document with the **highest similarity score** is selected as the final answer
5. Similarity scores are displayed to explain why the document matched

---

## 📊 Cosine Similarity Formula

\[
\text{cosine similarity} = \frac{A \cdot B}{||A|| \times ||B||}
\]

Where:
- `A` = query embedding  
- `B` = document embedding  

Higher score → higher semantic relevance

---

## 🖥️ Application Features

- 📚 Document Explorer (view documents before querying)
- 🔍 Semantic question answering
- 📈 Similarity score visualization
- 🧠 Explanation of why a document matched
- 🕘 Query history tracking
- 🎨 Clean, modern Streamlit UI

---

## 🚀 How to Run the Project

```bash
# Clone the repository
git clone <your-github-repo-link>

# Navigate to the project directory
cd semantic-search-embeddings

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
