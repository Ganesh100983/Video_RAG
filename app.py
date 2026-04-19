import streamlit as st
import tempfile
import os
import openai
import chromadb
from chromadb.config import Settings
from yt_dlp import YoutubeDL
from faster_whisper import WhisperModel
import tiktoken

# --- CONFIG ---
CHROMA_DB_DIR = "chroma_db"
CHUNK_SIZE = 500  # tokens
CHUNK_OVERLAP = 50  # tokens

# --- HELPERS ---
def download_youtube_audio(url, out_dir):
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(out_dir, '%(id)s.%(ext)s'),
        'quiet': True,
        'noplaylist': True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info)
    return filename

def transcribe_audio(audio_path):
    model = WhisperModel("base", device="cpu")
    segments, _ = model.transcribe(audio_path)
    transcript = " ".join([segment.text for segment in segments])
    return transcript

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk = enc.decode(tokens[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def embed_texts(texts, openai_api_key):
    client = openai.OpenAI(api_key=openai_api_key)
    embeddings = []
    for text in texts:
        resp = client.embeddings.create(
            input=text,
            model="text-embedding-ada-002"
        )
        embeddings.append(resp.data[0].embedding)
    return embeddings

def get_chroma_collection():
    client = chromadb.Client(Settings(persist_directory=CHROMA_DB_DIR))
    return client.get_or_create_collection("video_rag")

def store_embeddings(chunks, embeddings, metadata_list):
    collection = get_chroma_collection()
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadata_list
    )

def query_chroma(query, openai_api_key, top_k=3):
    collection = get_chroma_collection()
    client = openai.OpenAI(api_key=openai_api_key)
    # Embed the query
    resp = client.embeddings.create(
        input=query,
        model="text-embedding-ada-002"
    )
    query_emb = resp.data[0].embedding
    results = collection.query(query_embeddings=[query_emb], n_results=top_k)
    return results['documents'][0] if results['documents'] else []

# --- STREAMLIT UI ---
st.title("YouTube Video RAG with OpenAI & ChromaDB")
st.write("Enter a YouTube video link to perform RAG-based QA.")

openai_api_key = st.text_input("OpenAI API Key", type="password")
youtube_url = st.text_input("YouTube Video URL")

if st.button("Process Video"):
    if not openai_api_key or not youtube_url:
        st.error("Please provide both OpenAI API Key and YouTube URL.")
    else:
        with st.spinner("Downloading and transcribing video..."):
            with tempfile.TemporaryDirectory() as tmpdir:
                audio_path = download_youtube_audio(youtube_url, tmpdir)
                transcript = transcribe_audio(audio_path)
                st.success("Transcription and processing complete.")
                # Chunk and embed
                chunks = chunk_text(transcript)
                embeddings = embed_texts(chunks, openai_api_key)
                metadata_list = [{"youtube_url": youtube_url}] * len(chunks)
                store_embeddings(chunks, embeddings, metadata_list)
                st.success(f"Stored {len(chunks)} chunks in ChromaDB.")

st.write("---")
st.header("Ask a Question about the Video")
query = st.text_input("Your Question")
if st.button("Get Answer"):
    if not openai_api_key or not query:
        st.error("Please provide both OpenAI API Key and a question.")
    else:
        with st.spinner("Retrieving relevant context..."):
            docs = query_chroma(query, openai_api_key)
            if docs:
                context = "\n".join(docs)
                # Generate answer
                prompt = f"Answer the question based on the context below.\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"
                client = openai.OpenAI(api_key=openai_api_key)
                resp = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}]
                )
                answer = resp.choices[0].message.content
                st.write("**Answer:**")
                st.write(answer)
            else:
                st.warning("No relevant context found in ChromaDB.")
