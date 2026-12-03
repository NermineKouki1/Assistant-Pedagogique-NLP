"""Services Groq pour les résumés, les quiz et les réponses RAG."""

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.vector_store import retrieve_relevant_chunks


LLM_MODEL = "openai/gpt-oss-120b"
MAX_INPUT_CHARACTERS = 12000


def _get_llm(temperature: float, api_key: Optional[str] = None) -> ChatGroq:
    """Crée le client Groq et signale clairement l'absence de clé."""
    key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not key or key == "votre_cle_api_groq_ici":
        raise ValueError(
            "Clé GROQ_API_KEY manquante. Saisissez-la dans la barre latérale "
            "ou configurez-la dans le fichier .env."
        )
    return ChatGroq(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=key,
    )


def _prepare_long_text(text: str, limit: int = MAX_INPUT_CHARACTERS) -> str:
    """Échantillonne uniformément les grandes entrées pour en couvrir les parties."""
    if len(text) <= limit:
        return text

    segment_count = 12
    labels = [
        "[Extrait réparti {}/{}]\n".format(index + 1, segment_count)
        for index in range(segment_count)
    ]
    separators_size = 2 * (segment_count - 1)
    segment_size = max(
        1, (limit - sum(len(label) for label in labels) - separators_size) // segment_count
    )
    max_start = max(0, len(text) - segment_size)
    segments = []
    for index in range(segment_count):
        start = round(index * max_start / (segment_count - 1))
        segment = text[start : start + segment_size]
        segments.append(labels[index] + segment)
    return "\n\n".join(segments)


def generate_summary(
    text: str, level: str, api_key: Optional[str] = None
) -> str:
    """Génère en français un résumé adapté au niveau demandé."""
    instructions = {
        "Court": "Rédige quelques phrases clés, très concises, qui couvrent les idées centrales.",
        "Moyen": "Présente une synthèse organisée en points essentiels, avec les notions importantes.",
        "Détaillé": (
            "Rédige un résumé complet et structuré par sections, avec les concepts, "
            "définitions, liens logiques et exemples importants présents dans le cours."
        ),
    }
    if level not in instructions:
        raise ValueError("Niveau de résumé inconnu : choisissez Court, Moyen ou Détaillé.")
    if not text or not text.strip():
        raise ValueError("Le cours ne contient aucun texte à résumer.")

    prompt = (
        "Tu es un assistant pédagogique. Rédige toujours en français, sans ajouter "
        "d'informations absentes du cours. Niveau demandé : {}.\n{}\n\n"
        "Si le texte fourni contient des extraits répartis, synthétise l'ensemble "
        "et précise avec prudence les limites éventuelles de couverture.\n\n"
        "Texte du cours :\n{}"
    ).format(level, instructions[level], _prepare_long_text(text))
    response = _get_llm(temperature=0.2, api_key=api_key).invoke(prompt)
    return response.content.strip()


def _parse_quiz_json(raw_response: str) -> List[Dict[str, str]]:
    """Nettoie une réponse JSON et valide la structure de chaque QCM."""
    cleaned = raw_response.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.I)
    if fenced:
        cleaned = fenced.group(1).strip()
    else:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start >= 0 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            "Le modèle a retourné un JSON de quiz invalide. Réessayez la génération."
        ) from exc

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Le quiz généré doit être une liste non vide de questions.")

    validated: List[Dict[str, str]] = []
    for index, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError("La question {} n'est pas un objet JSON valide.".format(index))
        question = item.get("question")
        options = item.get("options")
        answer = item.get("answer")
        explanation = item.get("explanation")
        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(options, list)
            or len(options) != 4
            or not all(isinstance(option, str) and option.strip() for option in options)
            or any(
                not option.startswith(letter + ") ")
                for letter, option in zip("ABCD", options)
            )
            or not isinstance(answer, str)
            or answer not in {"A", "B", "C", "D"}
            or not isinstance(explanation, str)
            or not explanation.strip()
        ):
            raise ValueError(
                "La question {} ne respecte pas le format QCM attendu.".format(index)
            )
        validated.append(
            {
                "question": question.strip(),
                "options": options,
                "answer": answer,
                "explanation": explanation.strip(),
            }
        )
    return validated


def generate_quiz(
    text: str,
    num_questions: int,
    difficulty: str,
    api_key: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Génère et valide des QCM dont les réponses sont tirées du cours."""
    if not 3 <= num_questions <= 10:
        raise ValueError("Le nombre de questions doit être compris entre 3 et 10.")
    if difficulty not in {"Facile", "Moyen", "Difficile"}:
        raise ValueError("Difficulté inconnue : choisissez Facile, Moyen ou Difficile.")
    if not text or not text.strip():
        raise ValueError("Le cours ne contient aucun texte pour créer un quiz.")

    prompt = (
        "Tu es un concepteur de quiz pédagogique. À partir exclusivement du cours, "
        "génère exactement {} questions à choix multiples de difficulté {}. "
        "Chaque question doit avoir quatre options commençant respectivement par "
        "\"A) \", \"B) \", \"C) \", \"D) \". La propriété answer contient uniquement "
        "la lettre de la bonne réponse. L'explication justifie la réponse à partir "
        "du cours. Retourne uniquement un tableau JSON valide, sans markdown, au "
        "format : [{{\"question\":\"...\",\"options\":[\"A) ...\",\"B) ...\","
        "\"C) ...\",\"D) ...\"],\"answer\":\"A\",\"explanation\":\"...\"}}].\n\n"
        "Cours :\n{}"
    ).format(num_questions, difficulty, _prepare_long_text(text))
    response = _get_llm(temperature=0.4, api_key=api_key).invoke(prompt)
    quiz = _parse_quiz_json(response.content)
    if len(quiz) != num_questions:
        raise ValueError(
            "Le modèle a généré {} questions au lieu de {}. Réessayez."
            .format(len(quiz), num_questions)
        )
    return quiz


def ask_rag_chatbot(
    query: str,
    vector_store,
    chat_history: Sequence[Dict[str, str]],
    api_key: Optional[str] = None,
) -> Tuple[str, List[Document]]:
    """Répond depuis les passages récupérés et retourne les sources consultées."""
    if not query or not query.strip():
        raise ValueError("La question ne peut pas être vide.")
    if vector_store is None:
        raise ValueError("Aucun cours n'a été indexé. Chargez d'abord un PDF.")

    sources = retrieve_relevant_chunks(vector_store, query, k=4)
    context_parts = []
    for source in sources:
        file_name = source.metadata.get("source", "document inconnu")
        page = source.metadata.get("page", "?")
        context_parts.append(
            "[Source : {}, Page {}]\n{}".format(file_name, page, source.page_content)
        )
    context = "\n\n---\n\n".join(context_parts)
    system_prompt = (
        "Tu es un assistant pédagogique qui répond uniquement à partir du CONTEXTE "
        "fourni. N'utilise aucune connaissance externe, même si tu connais la réponse. "
        "Si le contexte ne contient pas clairement la réponse, dis poliment : "
        "\"Je ne trouve pas cette information dans les documents de cours fournis.\" "
        "Ne déduis pas de faits non établis. Pour toute affirmation tirée du cours, "
        "cite explicitement sa source au format exact [Source : nom_fichier, Page X]. "
        "Réponds en français, de façon claire et pédagogique.\n\n"
        "CONTEXTE DES DOCUMENTS :\n{}"
    ).format(context)

    messages = [SystemMessage(content=system_prompt)]
    for message in list(chat_history)[-10:]:
        role = message.get("role")
        content = message.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=query.strip()))

    response = _get_llm(temperature=0.2, api_key=api_key).invoke(messages)
    return response.content.strip(), sources
