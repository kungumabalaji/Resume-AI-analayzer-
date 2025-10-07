import streamlit as st
from pdfminer.high_level import extract_text
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
import re
from dotenv import load_dotenv, find_dotenv
import os
from pathlib import Path
import base64

# --- SETUP: Load your secret API key ---
# .env should contain: GROQ_API_KEY=gsk_XXXXXXXXXXXXXXXXXXXXXXXX
load_dotenv(find_dotenv())

# Prefer Streamlit secrets if present, else environment variable
api_key = None
try:
    if "GROQ_API_KEY" in st.secrets:
        api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    pass
if not api_key:
    api_key = os.getenv("GROQ_API_KEY")

# ✅ NEW: model id (fallback to env var GROQ_MODEL if you want to override)
MODEL_ID = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- SESSION STATES ---
if "form_submitted" not in st.session_state:
    st.session_state.form_submitted = False
if "resume" not in st.session_state:
    st.session_state.resume = ""
if "job_desc" not in st.session_state:
    st.session_state.job_desc = ""

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Aspect AI Resume Analyzer",
    page_icon="✅",
    layout="wide"
)

# --- LOGO & STYLING ---
LOGO_FILE = Path("images.png")

st.markdown("""
<style>
    :root {
        --color-primary: #27549D;
        --color-dark-blue: #0f1e33;
        --color-secondary: #7099DB;
        --color-accent: #F1FF24;
        --text-light: #FFFFFF;
        --text-dark: #0f172a;
        --card-bg: rgba(255, 255, 255, 0.98);
        --glass-bg: rgba(255, 255, 255, 0.12);
    }
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #0f1e33 0%, #27549D 100%) !important;
    }
    [data-testid="stAppViewContainer"] > .main, .block-container {
        background: transparent !important;
    }
    .stApp {
        color: var(--text-light) !important;
        font-family: 'Inter', system-ui, -apple-system, Segoe UI, Roboto, 'Helvetica Neue', Arial, 'Noto Sans', 'Apple Color Emoji', 'Segoe UI Emoji', 'Segoe UI Symbol', sans-serif;
    }
    .hero-header {
        background: var(--glass-bg);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 2rem 0;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.2);
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.35);
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 1rem;
    }
    .hero-header img { max-width: 150px; margin-bottom: 1rem; }
    .hero-header h1 {
        color: var(--color-accent);
        font-size: 3rem;
        font-weight: 900;
        margin: 0;
        text-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    }
    .hero-header p { color: rgba(255, 255, 255, 0.92); font-size: 1.15rem; margin-top: 0.5rem; }

    .stForm, .score-container, .report-container, .white-card {
        background: var(--card-bg) !important;
        color: var(--text-dark) !important;
        border-radius: 20px;
        padding: 2rem;
        box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
    }
    .report-container h2, .stForm h2, .white-card h2,
    .report-container h3, .stForm h3, .white-card h3 {
        color: var(--color-primary) !important;
    }
    [data-testid="stFileUploader"] {
        background: #FFFFFF !important;
        border-radius: 15px !important;
        padding: 1.2rem !important;
        border: 2px dashed var(--color-primary) !important;
    }
    [data-testid="stFileUploader"] label, [data-testid="stFileUploader"] * {
        color: var(--color-dark-blue) !important;
    }
    div[data-testid="stFileUploaderDropzone"] * { color: var(--color-dark-blue) !important; }

    .stTextArea label {
        color: var(--color-dark-blue) !important;
        font-weight: 700 !important;
        font-size: 1.05rem !important;
    }
    .stTextArea textarea {
        border: 2px solid var(--color-primary) !important;
        border-radius: 12px !important;
        background: #FFFFFF !important;
        color: var(--text-dark) !important;
    }
    textarea::placeholder { color: #6b7280 !important; opacity: 1 !important; }

    .stButton > button, button[kind="primary"] {
        background: linear-gradient(135deg, var(--color-primary) 0%, var(--color-secondary) 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.85rem 2.2rem !important;
        font-weight: 800 !important;
        font-size: 1.05rem !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        box-shadow: 0 8px 20px rgba(39, 84, 157, 0.45) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(39, 84, 157, 0.6) !important;
    }

    .score-card {
        background: linear-gradient(135deg, var(--color-primary) 0%, var(--color-secondary) 100%) !important;
        color: #FFFFFF !important;
        padding: 2rem !important;
        border-radius: 15px !important;
        text-align: center !important;
        margin: 1rem 0 !important;
        box-shadow: 0 10px 25px rgba(39, 84, 157, 0.4) !important;
    }
    .score-card h3 { margin: 0; font-size: 1.05rem; opacity: 0.9; }
    .score-card h2 { margin: 0.5rem 0 0 0; font-size: 3rem; font-weight: 900; color: var(--color-accent); }

    .report-container { margin: 2rem 0 !important; }
    .report-container h2 {
        border-bottom: 3px solid var(--color-accent);
        padding-bottom: 0.5rem;
        margin-bottom: 1.2rem;
    }
    .report-container p, .report-container li, .report-container ul, .report-container ol, .report-container strong {
        color: var(--text-dark) !important;
    }

    .stDownloadButton > button {
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.85rem 2.2rem !important;
        font-weight: 800 !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        box-shadow: 0 8px 20px rgba(34, 197, 94, 0.45) !important;
    }
    .stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 28px rgba(34, 197, 94, 0.6) !important;
    }
    .markdown-text-container h1, .markdown-text-container h2, .markdown-text-container h3 {
        color: var(--text-light) !important;
    }
</style>
""", unsafe_allow_html=True)

# --- FUNCTIONS ---
def get_image_as_base64(file):
    try:
        with open(file, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except FileNotFoundError:
        return None

def extract_pdf_text(uploaded_file):
    try:
        return extract_text(uploaded_file)
    except Exception as e:
        st.error(f"Error extracting text from PDF: {str(e)}")
        return None

@st.cache_resource
def get_sentence_transformer_model():
    return SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

def calculate_similarity_bert(text1, text2):
    ats_model = get_sentence_transformer_model()
    embeddings1 = ats_model.encode([text1])
    embeddings2 = ats_model.encode([text2])
    similarity = cosine_similarity(embeddings1, embeddings2)[0][0]
    return similarity

def get_report(resume, job_desc):
    """Generates the AI analysis report using the Groq API."""
    client = Groq(api_key=api_key)
    prompt = f"""
    # Context:
    - You are an expert AI Resume Analyzer. You will be given a candidate's resume and the job description for a role they are applying for.

    # Instruction:
    - Analyze the candidate's resume based on the key points that can be extracted from the job description. Give your evaluation on each point.
    - Consider all requirements like required skills, experiences, qualifications, etc.
    - For every point, calculate and provide a score (out of 5) at the beginning, followed by a detailed explanation.
    - If the resume aligns well, use a ✅ emoji.
    - If the resume doesn't align with a point, use a ❌ emoji and provide a detailed explanation.
    - If a clear conclusion cannot be made from the provided text, use a ⚠️ emoji with a reason.
    - After the point-by-point evaluation, add a section with the heading "Pros of the Resume (Based on Job Description):" and list all strengths and positive points of the resume that align well with the job requirements.
    - Then, add another section with the heading "Cons of the Resume (Based on Job Description):" and list all weaknesses, gaps, and areas where the resume doesn't match the job requirements.
    - The final heading should be "Suggestion to improve your resume:" and give actionable advice on what the candidate can improve to be a better fit for this specific job role.

    # Inputs:
    Candidate Resume: ```{resume}```
    ---
    Job Description: ```{job_desc}```

    # Output Format:
    - Each point must begin with its score (e.g., "4/5 ✅") and a relevant emoji, followed by the explanation.
    - Include clear "Pros", "Cons", and "Suggestion" sections as described above.
    """
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=MODEL_ID,  # ✅ updated model id
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        st.error(f"An error occurred with the AI model: {e}")
        return "Failed to generate report due to an API error. Please check your API key and network connection."

def extract_scores(text):
    pattern = r'(\d+(?:\.\d+)?)/5'
    matches = re.findall(pattern, text)
    return [float(match) for match in matches]

# --- MAIN APP LOGIC ---
if not api_key:
    st.error("❌ GROQ_API_KEY not found. Please add it to a .env file as GROQ_API_KEY=gsk_xxx or set it in Streamlit secrets.")
    st.stop()

logo_base64 = get_image_as_base64(LOGO_FILE)
if logo_base64:
    st.markdown(f"""
    <div class="hero-header">
        <img src="data:image/png;base64,{logo_base64}" alt="Aspect AI Logo">
        <h1>Aspect AI Resume Analyzer</h1>
        <p>Advanced AI-powered resume analysis and job matching</p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="hero-header">
        <h1>Aspect AI Resume Analyzer</h1>
        <p>Advanced AI-powered resume analysis and job matching</p>
    </div>
    """, unsafe_allow_html=True)

if not st.session_state.form_submitted:
    with st.form("my_form"):
        st.markdown("### 📄 Upload Your Resume")
        resume_file = st.file_uploader(label="Upload your Resume/CV in PDF format", type="pdf")

        st.markdown("### 💼 Job Description")
        job_desc_input = st.text_area(
            "Enter the Job Description of the role you are applying for:",
            placeholder="Paste the complete job description here...",
            height=200
        )

        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            submitted = st.form_submit_button("🚀 Analyze Resume", use_container_width=True)

        if submitted:
            if job_desc_input and resume_file:
                with st.spinner("🔍 Analyzing..."):
                    st.session_state.job_desc = job_desc_input
                    st.session_state.resume = extract_pdf_text(resume_file)
                if st.session_state.resume:
                    st.session_state.form_submitted = True
                    st.rerun()
                else:
                    st.error("❌ Failed to read the PDF. Please try another file.")
            else:
                st.warning("⚠️ Please upload a Resume and provide a Job Description.")
else:
    with st.spinner("⚡ Generating AI analysis... This may take a moment."):
        ats_score = calculate_similarity_bert(st.session_state.resume, st.session_state.job_desc)
        report = get_report(st.session_state.resume, st.session_state.job_desc)
        report_scores = extract_scores(report)
        avg_score = (sum(report_scores) / len(report_scores)) / 5 if report_scores else 0

    st.markdown('<div class="score-container">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="score-card"><h3>📊 ATS Similarity Score</h3>'
            f'<h2>{ats_score:.1%}</h2>'
            f'<p style="margin-top: 1rem; opacity: 0.9;">Resume–Job Description Match</p></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="score-card"><h3>🎯 AI Evaluation Score</h3>'
            f'<h2>{avg_score:.1%}</h2>'
            f'<p style="margin-top: 1rem; opacity: 0.9;">Average Score from Analysis</p></div>',
            unsafe_allow_html=True,
        )
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="report-container">', unsafe_allow_html=True)
    st.markdown("## 📋 AI Generated Analysis Report")
    st.markdown(report, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    col1, _, col3 = st.columns([1, 1, 1])
    with col1:
        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain",
            use_container_width=True
        )
    with col3:
        if st.button("🔙 Analyze Another", use_container_width=True, type="primary"):
            st.session_state.form_submitted = False
            st.session_state.resume = ""
            st.session_state.job_desc = ""
            st.rerun()
