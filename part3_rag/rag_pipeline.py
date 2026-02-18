
import os
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss


class SimpleRAG:
    def __init__(self, docs_path="part3_rag/docs", chunk_size=350, overlap=50):
        self.docs_path = docs_path
        self.chunk_size = chunk_size
        self.overlap = overlap

        # embedding model (fast + good)
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

        self.chunks = []          # list of chunk text
        self.sources = []         # chunk source filename
        self.embeddings = None    # numpy array
        self.index = None         # FAISS index

    # -----------------------------
    # 1) Read all docs
    # -----------------------------
    def load_documents(self):
        docs = []
        for file in os.listdir(self.docs_path):
            if file.endswith(".txt"):
                path = os.path.join(self.docs_path, file)
                with open(path, "r", encoding="utf-8") as f:
                    docs.append((file, f.read()))
        return docs

    # -----------------------------
    # 2) Chunking function
    # -----------------------------
    def chunk_text(self, text):
        words = text.split()
        chunks = []

        start = 0
        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]
            chunks.append(" ".join(chunk_words))
            start += (self.chunk_size - self.overlap)

        return chunks

    # -----------------------------
    # 3) Build Knowledge Base
    # -----------------------------
    def build_knowledge_base(self):
        docs = self.load_documents()

        all_chunks = []
        all_sources = []

        for filename, text in docs:
            chunks = self.chunk_text(text)

            for c in chunks:
                all_chunks.append(c)
                all_sources.append(filename)

        self.chunks = all_chunks
        self.sources = all_sources

        print(f"✅ Loaded {len(docs)} documents")
        print(f"✅ Created {len(self.chunks)} chunks")

        # embeddings
        embeddings = self.embedder.encode(self.chunks, convert_to_numpy=True)
        self.embeddings = embeddings.astype("float32")

        # FAISS index
        dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(self.embeddings)

        print("✅ FAISS index built successfully")

    # -----------------------------
    # 4) Retrieve Top K chunks
    # -----------------------------
    def retrieve(self, query, top_k=3):
        query_emb = self.embedder.encode([query], convert_to_numpy=True).astype("float32")

        distances, indices = self.index.search(query_emb, top_k)

        results = []
        for idx in indices[0]:
            results.append({
                "chunk": self.chunks[idx],
                "source": self.sources[idx]
            })

        return results

    # -----------------------------
    # 5) Generate Answer (simple)
    # -----------------------------
    def generate_answer(self, query, retrieved_results):
        """
        Since we are not using GPT API, we do a simple summarization style response.
        We pick the most relevant chunk and answer from it.
        """

        # best chunk
        best = retrieved_results[0]["chunk"]

        answer = (
            f"Answer based on documentation:\n\n"
            f"{best}\n"
        )

        return answer

    # -----------------------------
    # 6) Main Ask Function (CLEAN OUTPUT)
    # -----------------------------
    def ask(self, query, top_k=3):
        retrieved = self.retrieve(query, top_k=top_k)

        final_answer = self.generate_answer(query, retrieved)

        # return clean structured output
        return {
            "query": query,
            "final_answer": final_answer,
            "retrieved_chunks": retrieved
        }
