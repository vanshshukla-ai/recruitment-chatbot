import re
import streamlit as st
import pandas as pd
from google import genai
from google.genai import types
from google.cloud import bigquery
from google.oauth2 import service_account

# ------------------------------------------------------------------
# CONFIG  — change PROJECT_ID / TABLE only if your paths differ
# ------------------------------------------------------------------
PROJECT_ID   = "direct-tribute-502305-q5"
TABLE        = "direct-tribute-502305-q5.recruitment.pipeline"
GEMINI_MODEL = "gemini-flash-latest"   # if this errors, try "gemini-2.0-flash"

SCHEMA = """
Table: `direct-tribute-502305-q5.recruitment.pipeline`
Columns:
- candidate_id (STRING)
- role (STRING)            e.g. 'Software Engineer', 'Data Analyst', 'Cloud Architect'
- department (STRING)      e.g. 'Engineering', 'Data & Analytics', 'Sales', 'Product'
- location (STRING)        e.g. 'Bengaluru', 'Pune', 'Hyderabad', 'Remote - India'
- source (STRING)          e.g. 'LinkedIn', 'Employee Referral', 'Job Board', 'Career Site', 'Campus Hiring', 'Recruiting Agency'
- recruiter (STRING)       e.g. 'Aisha Khan', 'Rohit Verma', 'Meera Nair', 'Sandeep Rao'
- current_stage (STRING)   e.g. 'Applied', 'Screened', 'Interviewed', 'Offer', 'Hired'
- outcome (STRING)         e.g. 'Hired', 'Rejected', 'Offer Declined', 'In Process'
- application_date (DATE)
- last_updated (DATE)
- days_in_pipeline (INT64)
- is_hired (INT64)         1 = hired, 0 = not hired
"""

# ------------------------------------------------------------------
# CLIENTS  (cached so they're created once)
# ------------------------------------------------------------------
@st.cache_resource
def get_clients():
    gemini = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    creds = service_account.Credentials.from_service_account_info(
        dict(st.secrets["gcp_service_account"])
    )
    bq = bigquery.Client(credentials=creds, project=PROJECT_ID)
    return gemini, bq


# ------------------------------------------------------------------
# TEXT -> SQL
# ------------------------------------------------------------------
def generate_sql(gemini, question):
    prompt = f"""You are a BigQuery Standard SQL expert. Convert the user's question into ONE BigQuery SQL query.

{SCHEMA}

Rules:
- Use ONLY the table above, referenced by its full path in backticks.
- Return ONLY the SQL. No explanation, no markdown, no ```sql fences.
- It MUST be read-only: start with SELECT or WITH. Never insert/update/delete/modify.
- For a rate or percentage use ROUND(x, 1).
- Limit large result sets to 50 rows unless the user asks for a total/count.

Question: {question}
SQL:"""
    resp = gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    sql = (resp.text or "").strip()
    # strip any accidental code fences
    sql = re.sub(r"```sql|```", "", sql).strip()
    return sql


def is_safe(sql):
    s = sql.strip().lower()
    if not (s.startswith("select") or s.startswith("with")):
        return False
    banned = ["insert", "update", "delete", "drop", "create", "alter", "merge", "truncate"]
    return not any(re.search(rf"\b{b}\b", s) for b in banned)


def phrase_answer(gemini, question, df):
    preview = df.head(20).to_string(index=False)
    prompt = f"""The user asked: "{question}"
Query result:
{preview}

Answer in plain English, 1-3 short sentences, using the numbers above. Be direct."""
    resp = gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (resp.text or "").strip()


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.set_page_config(page_title="Recruitment Data Assistant", page_icon="🤖", layout="wide")
st.markdown("## 🤖 Recruitment Data Assistant")
st.caption("Live BigQuery + Gemini text-to-SQL — ask anything about the recruitment data.")

gemini, bq = get_clients()

st.write("**Try one of these, or type your own question:**")
examples = [
    "How many candidates and hires do we have in total?",
    "What is the hire rate for each source?",
    "Which recruiter has the most hires?",
    "Show the top 5 candidates with the longest time in pipeline",
    "How many candidates came from Bengaluru?",
    "Which department has the highest hire rate?",
]
cols = st.columns(3)
clicked = None
for i, ex in enumerate(examples):
    if cols[i % 3].button(ex, use_container_width=True):
        clicked = ex

question = st.text_input("Your question:", value=clicked or "",
                         placeholder="e.g. Which source gives us the most hires?")
go = st.button("Ask", type="primary")

if go and question:
    with st.spinner("Thinking… writing SQL and querying BigQuery"):
        try:
            sql = generate_sql(gemini, question)
            if not is_safe(sql):
                st.error("I could only produce a non-read-only query. Please rephrase.")
            else:
                df = bq.query(sql).to_dataframe()
                st.success(phrase_answer(gemini, question, df))
                with st.expander("See the generated SQL and full result"):
                    st.code(sql, language="sql")
                    st.dataframe(df, use_container_width=True)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.caption("Answers are generated live from BigQuery via a Gemini text-to-SQL pipeline.")
