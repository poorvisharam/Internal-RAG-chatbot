import streamlit as st
import requests

# -------------------------
# App Config
# -------------------------
st.set_page_config(
    page_title="Enterprise RAG Assistant",
    layout="centered"
)

BACKEND_URL = "http://127.0.0.1:8000/query"

st.title("📄 Enterprise RAG Assistant")
st.caption("Ask questions about internal documents")

# -------------------------
# User Input
# -------------------------
question = st.text_input(
    "Ask a question:",
    placeholder="What is the document about?"
)

# -------------------------
# Query Backend
# -------------------------
if st.button("Ask") and question:
    with st.spinner("Thinking..."):
        try:
            response = requests.post(
                BACKEND_URL,
                json={"question": question},
                timeout=60
            )

            # 🔴 Handle HTTP errors (404, 500, etc.)
            response.raise_for_status()

            # 🔴 Handle empty / non-JSON responses
            if not response.text.strip():
                st.error("Backend returned an empty response.")
                st.stop()

            try:
                result = response.json()
            except ValueError:
                st.error("Backend did not return valid JSON.")
                st.code(response.text)
                st.stop()

            # -------------------------
            # Display Answer
            # -------------------------
            st.subheader("Answer")
            st.write(result.get("answer", "No answer returned."))

            # -------------------------
            # Display Sources
            # -------------------------
            sources = result.get("sources", [])
            if sources:
                st.subheader("Sources")
                for src in sources:
                    st.write(f"- {src}")

        except requests.exceptions.RequestException as e:
            st.error("Failed to connect to backend.")
            st.code(str(e))
