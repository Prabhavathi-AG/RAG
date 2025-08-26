import streamlit as st
import lancedb
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Connect to LanceDB
db = lancedb.connect("data/lancedb")
table = db.open_table("docling")

# OpenAI client
client = OpenAI()

# ----------------------------
# Streamlit App
# ----------------------------
st.set_page_config(page_title="Semantic Search", page_icon="🔎")
st.title("📄 Semantic Search with LanceDB + OpenAI")

# Sidebar settings
st.sidebar.header("Settings")
top_k = st.sidebar.slider("Top K Results", min_value=1, max_value=10, value=3, step=1)

# Query input
query = st.text_input("🔎 Enter your search query:")

# Search button
if st.button("Search") and query:
    with st.spinner("Searching..."):
        # Embed query
        query_vector = client.embeddings.create(
            model="text-embedding-3-large",
            input=query
        ).data[0].embedding

        # Search LanceDB
        results = table.search(query_vector).limit(top_k).to_pandas()

    st.subheader("📌 Results")
    if results.empty:
        st.info("No results found.")
    else:
        for i, row in results.iterrows():
            meta = row["metadata"]
            title = meta.get("title") or "Untitled"
            pages = meta.get("page_numbers") or []
            filename = meta.get("filename") or "Unknown file"

            st.markdown(f"**{i+1}. {title}**")
            st.markdown(f"*File: {filename} | Pages: {pages}*")
            st.write(row["text"])
            st.divider()
