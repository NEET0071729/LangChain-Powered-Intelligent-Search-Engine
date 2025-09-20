import streamlit as st
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from wikipediaapi import Wikipedia
from duckduckgo_search import ddg

# Load FAISS index
index = faiss.read_index("data/faiss_index/faiss.index")
with open("data/faiss_index/docs.pkl", "rb") as f:
    docs = pickle.load(f)

# Embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Wikipedia API
wiki_wiki = Wikipedia("en")

st.title("Intelligent Multi-Source Search Engine")

query = st.text_input("Enter your search query:")

if query:
    # Embed query
    query_vec = model.encode([query])
    
    # FAISS search
    D, I = index.search(query_vec, k=3)
    faiss_results = [docs[i] for i in I[0]]
    
    st.subheader("FAISS Vector Search Results")
    for r in faiss_results:
        st.write("-", r)
    
    # Wikipedia search
    page = wiki_wiki.page(query)
    st.subheader("Wikipedia Result")
    if page.exists():
        st.write(page.summary[:500], "...")
    else:
        st.write("No Wikipedia page found.")
    
    # DuckDuckGo search
    st.subheader("DuckDuckGo Top Result")
    ddg_results = ddg(query, max_results=1)
    if ddg_results:
        st.write(ddg_results[0]['title'])
        st.write(ddg_results[0]['href'])
    else:
        st.write("No results found.")