from functools import lru_cache
from pathlib import Path
from typing import List

import faiss
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load the embedding model once per Python process.
    """
    print("[VectorRAG] Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME
    )

    print("[VectorRAG] Embedding model ready.")

    return model


class VectorRAG:
    """
    Semantic document retrieval using
    multilingual embeddings + FAISS.
    """

    def __init__(self, model=None):
      self.chunks: List[str] = []

      self.model = model
      self.index = None
      self.embeddings = None

    def _ensure_model(self):
        """
        Return a valid embedding model.

        Important:
        return must be OUTSIDE the if block,
        otherwise later calls may return None.
        """
        if self.model is None:
            self.model = get_embedding_model()

        return self.model

    def load_txt(
        self,
        file_path: str,
    ) -> str:
        return Path(file_path).read_text(
            encoding="utf-8"
        )

    def load_pdf(
        self,
        file_path: str,
    ) -> str:
        reader = PdfReader(
            file_path
        )

        pages = []

        for page in reader.pages:
            text = page.extract_text()

            if text:
                pages.append(text)

        return "\n".join(pages)

    def load_document(
        self,
        file_path: str,
    ) -> str:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        suffix = path.suffix.lower()

        if suffix == ".txt":
            return self.load_txt(
                file_path
            )

        if suffix == ".pdf":
            return self.load_pdf(
                file_path
            )

        raise ValueError(
            "Only .txt and .pdf files are supported."
        )

    def split_text(
        self,
        text: str,
        chunk_size: int = 450,
        overlap: int = 80,
    ) -> List[str]:
        text = " ".join(
            text.split()
        )

        chunks = []

        start = 0

        step = chunk_size - overlap

        while start < len(text):
            end = start + chunk_size

            chunk = text[
                start:end
            ].strip()

            if chunk:
                chunks.append(
                    chunk
                )

            start += step

        return chunks

    def build_index(
        self,
        file_path: str,
    ) -> int:
        text = self.load_document(
            file_path
        )

        self.chunks = self.split_text(
            text
        )

        if not self.chunks:
            raise ValueError(
                "No readable text was found "
                "in the document."
            )

        model = self._ensure_model()

        embeddings = model.encode(
            self.chunks,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        self.embeddings = np.asarray(
            embeddings,
            dtype="float32",
        )

        dimension = (
            self.embeddings.shape[1]
        )

        self.index = faiss.IndexFlatIP(
            dimension
        )

        self.index.add(
            self.embeddings
        )

        print(
            "[VectorRAG] Index ready: "
            f"{len(self.chunks)} chunks."
        )

        return len(
            self.chunks
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[dict]:
        if self.index is None:
            raise RuntimeError(
                "Vector index has not been built."
            )

        if not query.strip():
            return []

        model = self._ensure_model()

        # Defensive check
        if model is None:
            raise RuntimeError(
                "Embedding model is unavailable."
            )

        query_embedding = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32",
        )

        actual_top_k = min(
            top_k,
            len(self.chunks),
        )

        scores, indices = (
            self.index.search(
                query_embedding,
                actual_top_k,
            )
        )

        results = []

        for score, index in zip(
            scores[0],
            indices[0],
        ):
            if index < 0:
                continue

            results.append(
                {
                    "score": float(
                        score
                    ),
                    "text": self.chunks[
                        index
                    ],
                }
            )

        return results