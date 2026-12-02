# 🤖 Assistant RAG pour documents PDF

> Système **Retrieval Augmented Generation (RAG)** complet pour interroger n'importe quel document PDF en langage naturel.

---

## 📌 Description

Ce projet implémente un pipeline RAG de bout en bout :

1. **Indexation** — le document PDF est découpé en chunks, encodé en vecteurs (embeddings) et stocké dans une base vectorielle ChromaDB.
2. **Retrieval** — à chaque question, les passages les plus pertinents sont récupérés par similarité sémantique.
3. **Génération** — les passages sont injectés dans un prompt structuré envoyé à GPT-4o-mini pour produire une réponse fondée uniquement sur le document.
4. **Évaluation** — un LLM juge (GPT-4o) évalue la qualité des réponses via la métrique de **Groundedness**.

---

## 🗂️ Structure du projet

```
├── TP_RAG_CV.ipynb       # Notebook pédagogique complet (RAG + évaluation)
├── app_cv.py             # Application Streamlit (interface chat dark mode)
├── RAGV2.ipynb           # Notebook modèle de référence
├── rag.py                # Application Streamlit modèle de référence
├── eval_rag.py           # Évaluation 20 questions (OpenAI)
├── eval_rag_groq.py      # Évaluation 20 questions (Groq + embeddings locaux)
├── eval_results.csv      # Résultats détaillés de l'évaluation
├── pyproject.toml        # Dépendances (uv)
└── .env                  # Variables d'environnement (non versionné)
```

---

## ⚙️ Stack technique

| Composant | Technologie |
|-----------|-------------|
| Chargement PDF | `LangChain PyPDFLoader` |
| Chunking | `RecursiveCharacterTextSplitter` (300 tokens, overlap 20) |
| Embedding | `text-embedding-ada-002` (OpenAI) |
| Vector Store | `ChromaDB` (persisté sur disque) |
| LLM | `GPT-4o-mini` / `GPT-4o` (évaluation) |
| Interface | `Streamlit` |
| Gestion deps | `uv` |

---

## 📊 Pipeline RAG

```
Document PDF
     │
     ▼
  Chunking  ──► Embeddings ──► ChromaDB (Vector Store)
                                        │
Question ──► Embedding ──► Retriever (top-5 chunks)
                                        │
                          Prompt = contexte + question
                                        │
                               GPT-4o-mini (LLM)
                                        │
                                    Réponse
```

---

## 📓 Notebook — TP_RAG_CV.ipynb

### Introduction & théorie RAG

![Intro](capture/Capture.JPG2.JPG)

### Étape 0 — Imports & configuration · Étape 1 — Chargement & Chunking

![Etape0-1](capture/Capture.JPG3.JPG)

### Étape 2 — Vector Store : ChromaDB + Embeddings

![Etape2](capture/Capture.JPG4.JPG)

### Étape 3 — RAG Q&A : Design du prompt

![Etape3-prompt](capture/Capture.JPG5.JPG)

### Étape 3 — Fonction RAG & résultats

![Etape3-rag](capture/Capture.JPG6.JPG)

### Étape 4 — Évaluation : LLM-as-a-Judge

![Etape4](capture/Capture.JPG7.JPG)

### Étape 4 — Groundedness

![Groundedness](capture/Capture.JPG8.JPG)

---

## 📈 Résultats de l'évaluation (20 questions)

Évaluation complète par un LLM juge (groundedness de 1 à 5) avec `eval_rag_groq.py` : 15 questions dont la réponse est dans le CV, 5 hors document (réponse attendue : « JE NE SAIS PAS »). La clé OpenAI n'étant plus valide, la génération utilise `openai/gpt-oss-20b`, le juge `openai/gpt-oss-120b` (via Groq) et les embeddings `intfloat/multilingual-e5-base` (en local). Découpage, retriever, prompt et grille sont identiques au notebook.

| Mesure | Résultat |
|---|---|
| Groundedness moyenne | 4,80 / 5 |
| Groundedness sur les 15 questions dans le document | 5,00 / 5 |
| Groundedness sur les 5 questions hors document | 4,20 / 5 |
| Refus corrects hors document | 5 / 5 |
| Refus à tort dans le document | 0 / 15 |

Détail question par question : [eval_results.csv](eval_results.csv).

---

## 🖥️ Application Streamlit

Interface chat dark mode avec historique de conversation, sidebar informative et suggestions de questions.

![App](capture/Capture.JPG)

---

## 🚀 Installation

```bash
# Cloner le repo
git clone https://github.com/gatsoundoujuniior-netizen/pdf-rag-assistant.git
cd pdf-rag-assistant

# Installer les dépendances
uv sync

# Configurer les clés API
# Créer un fichier .env avec :
# OPENAI_API_KEY=sk-...
```

---

## ▶️ Utilisation

### Notebook

```bash
uv run jupyter notebook TP_RAG_CV.ipynb
```

### Application Streamlit

```bash
uv run streamlit run app_cv.py
```

---

## 🔑 Variables d'environnement

```env
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...      # optionnel
HF_TOKEN=hf_...           # optionnel
```
