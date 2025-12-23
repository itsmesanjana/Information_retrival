import streamlit as st
import pandas as pd
import numpy as np
import time
from sentence_transformers import SentenceTransformer
import warnings

warnings.filterwarnings("ignore")

# --------------------------------------------------
# Page Config
# --------------------------------------------------
st.set_page_config(
    page_title="Smart Healthcare Semantic Search",
    page_icon="🏥",
    layout="centered"
)

# --------------------------------------------------
# Custom CSS (Glassmorphism)
# --------------------------------------------------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, #1f2933, #020617);
    color: white;
}

input {
    border-radius: 14px !important;
    padding: 14px !important;
    font-size: 16px !important;
}

.card {
    background: rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(14px);
    border-radius: 18px;
    padding: 22px;
    margin-top: 20px;
    border: 1px solid rgba(255,255,255,0.12);
}

.badge {
    background: linear-gradient(90deg, #22c55e, #16a34a);
    padding: 6px 14px;
    border-radius: 999px;
    font-weight: 600;
    display: inline-block;
    margin-top: 8px;
}

.answer-box {
    background: linear-gradient(135deg, #22c55e, #16a34a);
    color: black;
    border-radius: 18px;
    padding: 24px;
    margin-top: 30px;
    font-weight: 600;
}

.footer {
    opacity: 0.6;
    text-align: center;
    margin-top: 50px;
}

mark {
    background-color: #22c55e;
    color: black;
    padding: 2px 6px;
    border-radius: 6px;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar (ONLY SEMANTIC MODE)
# --------------------------------------------------
with st.sidebar:
    st.title("⚙️ Controls")

    st.markdown("🔍 **Search Mode**")
    st.success("Semantic (AI)")

    top_k = st.slider("Top Results", 1, 5, 3)

    st.markdown("---")
    st.markdown("""
    **Tech Stack**
    - Streamlit
    - SentenceTransformers
    - all-MiniLM-L6-v2
    - Cosine Similarity
    """)

# --------------------------------------------------
# Header
# --------------------------------------------------
st.title("🏥 Smart Healthcare Semantic Search")
st.write("Explore detailed healthcare system documents, then ask intelligent questions.")

# --------------------------------------------------
# Documents
# --------------------------------------------------
DOCUMENTS = [
    {
        "title": "Patient Appointment Scheduling",
        "content": "The smart healthcare system provides an automated appointment scheduling platform for patients and healthcare providers. Patients can book, reschedule, or cancel appointments using a web or mobile interface. The system dynamically manages doctor availability, appointment slots, and clinic hours. Automated SMS and email reminders are sent to reduce no-show rates and improve patient engagement."
    },
    {
        "title": "Electronic Health Records",
        "content": "Electronic Health Records maintain comprehensive digital profiles of patients, including medical history, diagnoses, prescriptions, laboratory reports, imaging results, and treatment plans. Access to records is role-based, ensuring only authorized doctors and medical staff can view or update sensitive information. The system follows strict data privacy regulations and supports audit logging for compliance."
    },
    {
        "title": "AI-Based Disease Risk Prediction",
        "content": "The healthcare platform applies machine learning algorithms to analyze patient demographics, medical history, lifestyle factors, and diagnostic data. Predictive models identify potential disease risks at an early stage. The system generates risk scores and early warning alerts that assist doctors in preventive care, personalized treatment planning, and reducing emergency hospitalizations."
    },
    {
        "title": "Hospital Resource Management",
        "content": "Hospital resource management continuously monitors the real-time availability of hospital beds, medical equipment, intensive care units, and healthcare staff. Predictive analytics forecast resource demand during peak hours, emergencies, and seasonal outbreaks. The system helps administrators optimize resource allocation, prevent shortages, and improve overall hospital operational efficiency."
    },
    {
        "title": "Medical Imaging and Diagnostics",
        "content": "AI-powered medical imaging systems assist in analyzing X-rays, CT scans, MRI scans, and ultrasound images. Computer vision and deep learning models detect abnormalities such as tumors, fractures, and infections. The system highlights critical regions for radiologists, reduces diagnostic errors, and accelerates clinical decision-making."
    }
]

df = pd.DataFrame(DOCUMENTS)


# --------------------------------------------------
# 📚 Document Explorer
# --------------------------------------------------
st.subheader("📚 Document Explorer")
for _, row in df.iterrows():
    with st.expander(f"📄 {row['title']}"):
        st.write(row["content"])

st.markdown("---")
st.subheader("🔍 Ask a Question")

# --------------------------------------------------
# Load Model
# --------------------------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# --------------------------------------------------
# Embeddings
# --------------------------------------------------
@st.cache_data
def embed_docs(texts):
    return model.encode(texts)

doc_embeddings = embed_docs(df["content"].tolist())

# --------------------------------------------------
# Utilities
# --------------------------------------------------
def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def highlight(text, query):
    for word in query.split():
        text = text.replace(word, f"<mark>{word}</mark>")
    return text

# --------------------------------------------------
# Session State
# --------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# --------------------------------------------------
# Query Input
# --------------------------------------------------
query = st.text_input(
    "Type your question here",
    placeholder="Example: How to shift gears?"
)

# --------------------------------------------------
# Search Logic (SEMANTIC ONLY)
# --------------------------------------------------
if query:
    st.session_state.history.append(query)

    with st.spinner("🔍 Searching documents..."):
        time.sleep(0.5)
        query_embedding = model.encode(query)
        similarities = [
            cosine_sim(query_embedding, emb)
            for emb in doc_embeddings
        ]

    similarities = np.array(similarities)
    top_indices = np.argsort(similarities)[::-1][:top_k]

    # ---------------- Metrics ----------------
    col1, col2, col3 = st.columns(3)
    col1.metric("Documents", len(df))
    col2.metric("Mode", "Semantic AI")
    col3.metric("Top Score", f"{similarities[top_indices[0]]:.3f}")

    st.markdown("---")
    st.subheader("🔝 Top Results")

    for idx in top_indices:
        content = highlight(df.iloc[idx]["content"], query)

        st.markdown(f"""
        <div class="card">
            <h4>📘 {df.iloc[idx]['title']}</h4>
            <p>{content}</p>
            <span class="badge">Similarity: {similarities[idx]:.3f}</span>
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(min(similarities[idx], 1.0)))

    # --------------------------------------------------
    # 🏆 FINAL ANSWER (LAST – AS YOU ASKED)
    # --------------------------------------------------
    best_idx = top_indices[0]

    st.markdown("## 🏆 Final Answer")

    st.markdown(f"""
    <div class="answer-box">
        🧠 <b>Answer:</b><br><br>
        {df.iloc[best_idx]['content']}<br><br>
        📊 <b>Similarity Score:</b> {similarities[best_idx]:.3f}
    </div>
    """, unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar History
# --------------------------------------------------
with st.sidebar:
    st.markdown("---")
    st.subheader("🕘 Recent Searches")
    for q in st.session_state.history[-5:]:
        st.write("•", q)

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("""
<div class="footer">
🚀 Built with ❤️ using Streamlit & Sentence Transformers
</div>
""", unsafe_allow_html=True)
