# Video RAG with YouTube, OpenAI, and ChromaDB

This Streamlit app allows you to perform Retrieval-Augmented Generation (RAG) on YouTube videos. It uses OpenAI embeddings and ChromaDB as the vector store. Users can input a YouTube video link, and the app will extract, transcribe, chunk, embed, and store the video content for question answering.

## Features
- Input a YouTube video link
- Audio extraction and transcription
- Text chunking and embedding with OpenAI
- Vector storage and retrieval with ChromaDB
- Streamlit UI for user interaction

## Requirements
- Python 3.11+
- [uv](https://github.com/astral-sh/uv) as the package manager
- OpenAI API key (set as `OPENAI_API_KEY` environment variable)

## Usage
1. Install dependencies with uv:
   ```sh
   uv pip install -r requirements.txt
   ```
2. Set your OpenAI API key:
   ```sh
   set OPENAI_API_KEY=your-key-here  # Windows
   export OPENAI_API_KEY=your-key-here  # Linux/Mac
   ```
3. Run the app:
   ```sh
   streamlit run app.py
   ```

## Notes
- This app uses Whisper for transcription. For faster results, you may use OpenAI Whisper API or a GPU.
- ChromaDB stores vectors locally by default.
