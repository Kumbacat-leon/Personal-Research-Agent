from pathlib import Path
from typing import List

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class LocalRAG:
    def __init__(self):
        self.chunks: List[str] = []
        self.vectorizer = None
        self.document_matrix = None

    def load_txt(self, file_path: str) -> str:
        path = Path(file_path)
        return path.read_text(encoding="utf-8")

    def load_pdf(self, file_path: str) -> str:
        reader = PdfReader(file_path)

        pages = []

        for page in reader.pages:
            text = page.extract_text()

            if text:
                pages.append(text)

        return "\n".join(pages)

    def load_document(self, file_path: str) -> str:
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Document not found: {file_path}"
            )

        suffix = path.suffix.lower()

        if suffix == ".txt":
            return self.load_txt(file_path)

        if suffix == ".pdf":
            return self.load_pdf(file_path)

        raise ValueError(
            "Only .txt and .pdf files are supported."
        )

    def split_text(
        self,
        text: str,
        chunk_size: int = 600,
        overlap: int = 100,
    ) -> List[str]:

        text = " ".join(text.split())

        chunks = []

        start = 0

        while start < len(text):
            end = start + chunk_size

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            start += chunk_size - overlap

        return chunks

    def build_index(self, file_path: str):
        text = self.load_document(file_path)

        self.chunks = self.split_text(text)

        if not self.chunks:
            raise ValueError(
                "No readable text was found in the document."
            )

        self.vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(2, 4),
    lowercase=True,
)

        self.document_matrix = (
            self.vectorizer.fit_transform(self.chunks)
        )

        return len(self.chunks)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[dict]:

        if (
            self.vectorizer is None
            or self.document_matrix is None
        ):
            raise RuntimeError(
                "RAG index has not been built yet."
            )

        query_vector = self.vectorizer.transform([query])

        similarities = cosine_similarity(
            query_vector,
            self.document_matrix,
        )[0]

        ranked_indices = similarities.argsort()[::-1]

        results = []

        for index in ranked_indices[:top_k]:
            results.append(
                {
                    "score": float(similarities[index]),
                    "text": self.chunks[index],
                }
            )

        return results