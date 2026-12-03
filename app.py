"""Interface Streamlit de l'Assistant Pédagogique Intelligent."""

import os
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv

from src.llm_service import ask_rag_chatbot, generate_quiz, generate_summary
from src.pdf_processor import extract_text_from_pdfs, split_documents
from src.vector_store import create_vector_store


load_dotenv()

st.set_page_config(page_title="Assistant Pédagogique RAG", layout="wide")
st.title("Assistant Pédagogique Intelligent (RAG)")
st.caption(
    "Résumez vos cours, entraînez-vous avec des QCM et posez des questions "
    "ancrées dans vos documents. Modèle : openai/gpt-oss-120b via Groq."
)

for key, default in {
    "vector_store": None,
    "course_text": "",
    "page_count": 0,
    "chunk_count": 0,
    "quiz": None,
    "quiz_version": 0,
    "quiz_corrected": False,
    "chat_history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

with st.sidebar:
    st.header("Vos documents")
    groq_api_key = st.text_input(
        "Clé API Groq",
        value=(
            os.getenv("GROQ_API_KEY", "")
            if os.getenv("GROQ_API_KEY", "").strip() != "votre_cle_api_groq_ici"
            else ""
        ),
        type="password",
        help="La clé reste dans votre session et n'est pas enregistrée par l'application.",
    )
    uploaded_files = st.file_uploader(
        "Téléversez un ou plusieurs cours PDF",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if st.button("Traiter et Indexer les cours", use_container_width=True):
        if not uploaded_files:
            st.warning("Sélectionnez au moins un fichier PDF avant de lancer l'indexation.")
        else:
            try:
                with st.spinner("Extraction du texte et création de l'index Chroma..."):
                    pages, course_text = extract_text_from_pdfs(uploaded_files)
                    chunks = split_documents(pages)
                    vector_store = create_vector_store(chunks)
                st.session_state.vector_store = vector_store
                st.session_state.course_text = course_text
                st.session_state.page_count = len(pages)
                st.session_state.chunk_count = len(chunks)
                st.session_state.chat_history = []
                st.success("Les cours ont été indexés avec succès.")
            except Exception as exc:
                st.error("Échec du traitement des PDF : {}".format(exc))

    if st.session_state.vector_store is not None:
        st.metric("Pages avec texte extraites", st.session_state.page_count)
        st.metric("Passages indexés", st.session_state.chunk_count)

summary_tab, quiz_tab, chat_tab = st.tabs(
    ["📝 Résumés Automatiques", "🎯 Générateur de Quiz (QCM)", "💬 Chatbot du Cours (RAG)"]
)

with summary_tab:
    st.subheader("Résumé du cours")
    summary_level = st.selectbox("Niveau de détail", ["Court", "Moyen", "Détaillé"])
    if st.button("Générer le résumé", key="generate_summary"):
        if not st.session_state.course_text:
            st.warning("Indexez d'abord un cours PDF depuis la barre latérale.")
        elif not groq_api_key:
            st.error("La clé API Groq est requise pour générer un résumé.")
        else:
            try:
                with st.spinner("Rédaction du résumé..."):
                    st.session_state.summary_result = generate_summary(
                        st.session_state.course_text, summary_level, groq_api_key
                    )
                st.session_state.summary_level = summary_level
            except Exception as exc:
                st.error("Impossible de générer le résumé : {}".format(exc))

    if st.session_state.get("summary_result"):
        st.markdown(st.session_state.summary_result)
        st.download_button(
            "Télécharger le résumé (.md)",
            data=st.session_state.summary_result,
            file_name="resume_cours_{}.md".format(
                st.session_state.get("summary_level", "cours").lower()
            ),
            mime="text/markdown",
        )

with quiz_tab:
    st.subheader("Entraînement personnalisé")
    num_questions = st.slider("Nombre de questions", min_value=3, max_value=10, value=5)
    difficulty = st.selectbox("Difficulté", ["Facile", "Moyen", "Difficile"])
    if st.button("Générer le Quiz", key="generate_quiz"):
        if not st.session_state.course_text:
            st.warning("Indexez d'abord un cours PDF depuis la barre latérale.")
        elif not groq_api_key:
            st.error("La clé API Groq est requise pour générer un quiz.")
        else:
            try:
                with st.spinner("Création des questions et des corrections..."):
                    st.session_state.quiz = generate_quiz(
                        st.session_state.course_text,
                        num_questions,
                        difficulty,
                        groq_api_key,
                    )
                st.session_state.quiz_version += 1
                st.session_state.quiz_corrected = False
            except Exception as exc:
                st.error("Impossible de générer le quiz : {}".format(exc))

    quiz: List[Dict[str, str]] = st.session_state.quiz or []
    if quiz:
        quiz_version = st.session_state.quiz_version
        for index, question in enumerate(quiz):
            st.markdown("**{}. {}**".format(index + 1, question["question"]))
            st.radio(
                "Choisissez une réponse",
                question["options"],
                index=None,
                key="quiz_{}_answer_{}".format(quiz_version, index),
                label_visibility="collapsed",
            )

        if st.button("Corriger le Quiz", key="correct_quiz"):
            answers = [
                st.session_state.get("quiz_{}_answer_{}".format(quiz_version, index))
                for index in range(len(quiz))
            ]
            if any(answer is None for answer in answers):
                st.warning("Répondez à toutes les questions avant de corriger le quiz.")
            else:
                st.session_state.quiz_corrected = True

        if st.session_state.quiz_corrected:
            answers = [
                st.session_state.get("quiz_{}_answer_{}".format(quiz_version, index))
                for index in range(len(quiz))
            ]
            score = sum(
                1
                for question, selected in zip(quiz, answers)
                if selected and selected.startswith(question["answer"] + ")")
            )
            st.subheader("Score : {} / {}".format(score, len(quiz)))
            for index, (question, selected) in enumerate(zip(quiz, answers), start=1):
                correct_option = next(
                    option
                    for option in question["options"]
                    if option.startswith(question["answer"] + ")")
                )
                if selected == correct_option:
                    st.success("Question {} : bonne réponse — {}".format(index, correct_option))
                else:
                    st.error(
                        "Question {} : votre réponse — {}. Bonne réponse — {}."
                        .format(index, selected, correct_option)
                    )
                st.info("Explication : {}".format(question["explanation"]))

with chat_tab:
    st.subheader("Posez une question sur vos cours")
    if st.session_state.vector_store is None:
        st.info("Téléversez puis indexez un cours pour démarrer la conversation.")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                with st.expander("📚 Voir les passages sources cités"):
                    for source in message["sources"]:
                        st.markdown(
                            "**[Source : {}, Page {}]**".format(
                                source.metadata.get("source", "document inconnu"),
                                source.metadata.get("page", "?"),
                            )
                        )
                        st.write(source.page_content)

    query = st.chat_input("Votre question sur le contenu des cours...")
    if query:
        if st.session_state.vector_store is None:
            st.warning("Indexez d'abord un ou plusieurs documents PDF.")
        elif not groq_api_key:
            st.error("La clé API Groq est requise pour interroger le chatbot.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": query})
            try:
                with st.spinner("Recherche dans vos cours..."):
                    answer, sources = ask_rag_chatbot(
                        query,
                        st.session_state.vector_store,
                        st.session_state.chat_history[:-1],
                        groq_api_key,
                    )
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )
                st.rerun()
            except Exception as exc:
                st.session_state.chat_history.pop()
                st.error("Impossible de répondre à la question : {}".format(exc))
