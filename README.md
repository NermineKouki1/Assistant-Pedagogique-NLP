# Assistant Pédagogique Intelligent (RAG)

Application web Streamlit qui transforme des cours PDF en résumés structurés,
quiz interactifs et conversation pédagogique avec citations des pages sources.
Les documents et la collection Chroma restent en mémoire dans la session Streamlit ;
les réponses générées par Groq s'appuient sur les passages retrouvés dans les cours.

## Fonctionnalités

- Téléversement et traitement de plusieurs PDF avec extraction page par page.
- Résumés en français aux niveaux **Court**, **Moyen** et **Détaillé**.
- Quiz QCM de 3 à 10 questions, trois niveaux de difficulté et corrections expliquées.
- Chatbot RAG avec citations `[Source : nom_fichier, Page X]` et refus explicite
  lorsque les documents ne contiennent pas l'information demandée.
- Embeddings multilingues exécutés localement sur CPU et collection Chroma en mémoire.

## Architecture du pipeline RAG

```text
PDF téléversés
      |
      v
Extraction pypdf (texte + fichier + page)
      |
      v
Découpage en passages (RecursiveCharacterTextSplitter)
      |
      v
Embeddings multilingues locaux
      |
      v
Collection vectorielle Chroma
      |
Question --> Recherche des passages pertinents
                         |
                         v
           Contexte + consignes strictes
                         |
                         v
           Groq / openai/gpt-oss-120b
                         |
                         v
             Réponse avec citations de pages
```

Les résumés et les quiz utilisent également le texte extrait des documents et
le modèle Groq. Pour les entrées longues, le service sélectionne des extraits
répartis dans le texte afin de couvrir ses différentes parties.

## Prérequis

- Python 3.10 ou une version ultérieure.
- Une clé API Groq valide pour les résumés, quiz et conversations.
- Une connexion internet lors du premier chargement du modèle d'embeddings
  Hugging Face et lors des appels à l'API Groq.
- Un environnement disposant de suffisamment de mémoire pour charger les
  embeddings et indexer les PDF.

## Installation

Depuis la racine du projet, créez et activez un environnement virtuel :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installez les dépendances :

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copiez `.env.example` vers `.env`, puis remplacez la valeur de `GROQ_API_KEY`
par votre clé :

```text
GROQ_API_KEY=votre_cle_api_groq
```

Le champ protégé « Clé API Groq » de la barre latérale permet aussi de fournir
la clé directement dans l'interface. Ne partagez pas votre fichier `.env`.

## Lancement

```powershell
streamlit run app.py
```

Dans l'application, téléversez vos cours PDF et cliquez sur **Traiter et
Indexer les cours**. Les trois onglets permettent ensuite de générer un résumé,
de créer et corriger un quiz, ou de discuter avec le chatbot.

Les PDF scannés sans couche de texte ne peuvent pas être traités par l'extraction
actuelle. Utilisez des PDF contenant du texte sélectionnable.

## Structure du projet

```text
.
├── data/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── pdf_processor.py
│   ├── vector_store.py
│   └── llm_service.py
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```
