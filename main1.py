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
st.set_page_config(page_title="Semantic RAG Search", page_icon="🤖")
st.title("📄 RAG Semantic Search with LanceDB + GPT")

# Sidebar settings
st.sidebar.header("Settings")
top_k = st.sidebar.slider("Top K Chunks for GPT", min_value=1, max_value=10, value=3, step=1)

# Query input
query = st.text_input("🔎 Enter your question:")

# Search and generate answer
if st.button("Search & Generate") and query:
    with st.spinner("Searching and generating answer..."):
        # 1️⃣ Embed query
        query_vector = client.embeddings.create(
            model="text-embedding-3-large",
            input=query
        ).data[0].embedding

        # 2️⃣ Semantic search in LanceDB
        results = table.search(query_vector).limit(top_k).to_pandas()

        if results.empty:
            st.info("No results found.")
        else:
            # 3️⃣ Prepare context for GPT
            context_texts = [row["text"] for _, row in results.iterrows()]
            context_combined = "\n\n".join(context_texts)

            # 4️⃣ Generate answer with GPT
            prompt = f"""
            Answer the question using the context below. 
            If the answer is not in the context, say 'Answer not found in the document.'

            Context:
            {context_combined}

            Question: {query}
            """
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0
            )

            answer = response.choices[0].message.content

            # 5️⃣ Display results
            st.subheader("🤖 GPT Answer")
            st.write(answer)

            st.subheader("📌 Retrieved Chunks")
            for i, row in results.iterrows():
                meta = row["metadata"]
                title = meta.get("title") or "Untitled"
                pages = meta.get("page_numbers") or []
                filename = meta.get("filename") or "Unknown file"

                st.markdown(f"**{i+1}. {title}**")
                st.markdown(f"*File: {filename} | Pages: {pages}*")
                st.write(row["text"])
                st.divider()
