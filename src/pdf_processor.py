"""Extraction du texte des cours PDF et préparation des passages."""

from typing import List, Sequence, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


def extract_text_from_pdfs(uploaded_files: Sequence) -> Tuple[List[Document], str]:
    """Extrait les pages lisibles et retourne leurs documents et le texte complet.

    Chaque document représente une page afin de conserver précisément le nom du
    fichier et le numéro de page dans les citations du chatbot.
    """
    if not uploaded_files:
        raise ValueError("Aucun fichier PDF n'a été fourni.")

    documents: List[Document] = []
    full_text_parts: List[str] = []

    for uploaded_file in uploaded_files:
        file_name = getattr(uploaded_file, "name", "document.pdf")
        try:
            uploaded_file.seek(0)
            reader = PdfReader(uploaded_file)
            extracted_page_count = 0
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    extracted_page_count += 1
                    documents.append(
                        Document(
                            page_content=page_text,
                            metadata={"source": file_name, "page": page_number},
                        )
                    )
                    full_text_parts.append(
                        "[Source : {}, Page {}]\n{}".format(
                            file_name, page_number, page_text
                        )
                    )
            if extracted_page_count == 0:
                raise ValueError(
                    "Aucun texte n'a pu être extrait de « {} ». "
                    "Le PDF est peut-être vide ou constitué de pages scannées."
                    .format(file_name)
                )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                "Impossible de lire « {} » : {}".format(file_name, exc)
            ) from exc

    if not documents:
        raise ValueError(
            "Aucun texte exploitable n'a été trouvé dans les fichiers PDF."
        )

    return documents, "\n\n".join(full_text_parts)


def split_documents(
    documents: Sequence[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Document]:
    """Découpe les pages en passages en conservant leurs métadonnées."""
    if not documents:
        raise ValueError("Aucune page à découper n'a été fournie.")
    if chunk_size <= 0:
        raise ValueError("La taille des passages doit être supérieure à zéro.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "Le chevauchement doit être positif ou nul et inférieur à la taille."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))
