"""Création de l'index vectoriel local et recherche de passages."""

from typing import List, Optional, Sequence

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_embeddings: Optional[HuggingFaceEmbeddings] = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    """Charge une seule fois les embeddings multilingues sur le processeur."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def create_vector_store(chunks: Sequence[Document]) -> Chroma:
    """Construit une collection Chroma en mémoire à partir des passages fournis."""
    if not chunks:
        raise ValueError("Aucun passage n'est disponible pour l'indexation.")
    return Chroma.from_documents(list(chunks), _get_embeddings())


def retrieve_relevant_chunks(
    vector_store: Chroma, query: str, k: int = 4
) -> List[Document]:
    """Retourne les passages les plus proches avec leurs métadonnées de page."""
    if not query or not query.strip():
        raise ValueError("La question de recherche ne peut pas être vide.")
    if k <= 0:
        raise ValueError("Le nombre de passages à récupérer doit être positif.")
    return vector_store.similarity_search(query.strip(), k=k)
