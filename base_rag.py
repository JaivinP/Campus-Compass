import streamlit as st
import pandas as pd
import boto3
from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
import json

import streamlit as st
from PyPDF2 import PdfReader

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="📍 Campus Compass – UCLA Club Recommender",
    page_icon="🎓",
    layout="wide"
)

campus_colors = {
    "UCLA": "#2774AE",         # UCLA blue
    "UC Berkeley": "#003262)",  # Berkeley blue
    "USC": "#990000",          # USC cardinal red
    "Stanford": "#8C1515",     # Stanford cardinal
    "Yale": "#00356b",         # Yale blue
    "MIT": "#750014",          # MIT red
}

options = list(campus_colors.keys())
selected = st.selectbox("Choose your campus:", options)

# Set background color dynamically
color = campus_colors[selected]

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {color};
    }}
    </style>
    """,
    unsafe_allow_html=True
)

st.title(f"📍 Campus Compass – {selected} Club Recommender")
st.write("Find UCLA clubs that match your interests, powered by AWS Bedrock.")

uploaded_file = st.file_uploader("Upload your resume (PDF only)", type=["pdf"])
text = ""

if uploaded_file is not None:
    st.success(f"✅ Uploaded: {uploaded_file.name}")
    
    try:
        reader = PdfReader(uploaded_file)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        st.error(f"Error reading PDF: {e}")

    if not text.strip():
        st.warning("Could not extract any text. Make sure the PDF contains selectable text, not images.")


# -----------------------------
# Load data
# -----------------------------
try:
    data = pd.read_csv("datasets/ucla_clubs.csv")
except FileNotFoundError:
    st.error("Dataset not found. Make sure 'datasets/ucla_clubs.csv' exists.")
    st.stop()

# Combine columns for embeddings
sentences = (
    data['OrganizationName'].fillna('') + ", " +
    data['Category1Name'].fillna('') + ", " +
    data['Category2Name'].fillna('') + ": " +
    data['LLMDescription'].fillna('')
).tolist()

# -----------------------------
# AWS Bedrock client
# -----------------------------
REGION = "us-east-1"
bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=REGION,
)

# -----------------------------
# Create embeddings and FAISS index once
# -----------------------------
@st.cache_resource
def build_vector_store(sentences):
    embeddings = BedrockEmbeddings(
        client=bedrock_runtime,
        model_id="amazon.titan-embed-text-v1"
    )
    return FAISS.from_texts(sentences, embeddings)

local_vector_store = build_vector_store(sentences)

# -----------------------------
# Helper functions
# -----------------------------
def generate_conversation(model_id, system_prompts, messages, max_tokens=800):
    """
    Calls Bedrock LLM with a configurable max_token_count.
    """
    response = bedrock_runtime.converse(
        modelId=model_id,
        messages=messages,
        inferenceConfig={
            "temperature": 0.5,
            "maxTokens": max_tokens  # <-- increase this value
        },
    )
    text_response = response["output"]["message"]["content"][0]["text"]
    return text_response


def expand_recommendations(recommendations_text, student_name="Student", max_tokens=800):
    prompt = f"""
You are an expert UCLA student counselor and AI Assistant. 
The following are initial club recommendations based on the student's interests/resume:

{recommendations_text}

Please expand each recommendation to make it more helpful and personalized. For each club:

- Write in clear, friendly, and concise language.
- Explain why it matches the student's skills, experiences, and interests.).

Use **exactly this format** for each club:

- Club Name

Type: Category1 / Category2
Description: one paragraph describing the club, its activities, and why it matches the student's resume/interests

Do NOT use any additional bullets or lists. Only the club name has a bullet.
Keep this format exactly. Respond in **Markdown**.
"""
    messages = [{"role": "user", "content": [{"text": prompt}]}]

    expanded = generate_conversation(
        "amazon.titan-text-express-v1",
        system_prompts=None,
        messages=messages,
        max_tokens=max_tokens
    )
    return expanded




def rag_with_bedrock(input_text, k=5):
    # Retrieve top-k similar clubs
    docs = local_vector_store.similarity_search(input_text, k=k)
    context = "\n\n".join([
        f"- Name: {doc.page_content.split(':')[0]}\n  Data: {doc.page_content}"
        for doc in docs
    ])

    prompt = f"""
You are an expert UCLA student counselor and AI assistant. 
Based on this student's resume or interests:

{input_text}

Recommend relevant UCLA clubs. For each club, use **exactly this format**:

- Club Name

Type: Category1 / Category2
Description: one paragraph describing the club, its activities, and why it is relevant to the student's skills and interests

Do NOT use any additional bullets, lists, or commentary. Only the club name has a bullet.
Keep this format exactly. Respond in valid Markdown.

Here is the club data retrieved for context:

{context}
"""


    messages = [{"role": "user", "content": [{"text": prompt}]}]

    return generate_conversation("amazon.titan-text-express-v1", system_prompts=None, messages=messages)



# -----------------------------
# Streamlit UI
# -----------------------------
st.subheader("🔎 Enter your interests or query")
user_query = st.text_input("E.g., robotics, AI, sustainability, music, dance:")

max_results = 5

if st.button("Get Recommendations"):
    with st.spinner("Finding clubs for you..."):
        input_text = text if text else user_query  # prefer resume text if uploaded
        if not input_text.strip():  # both empty
            st.warning("Please enter interests or upload a resume.")
        else:
            try:
                recommendations = rag_with_bedrock(input_text, k=max_results)
                final_recs = expand_recommendations(recommendations, student_name="Student")

                # Display
                st.subheader("🎯 Recommended Clubs (Expanded & Personalized)")
                st.markdown(final_recs)
            except Exception as e:
                st.error(f"Error generating recommendations: {e}")

