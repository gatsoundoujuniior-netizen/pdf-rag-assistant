"""Évaluation complète du pipeline RAG de TP_RAG_CV.ipynb avec un AUTRE LLM (clé OpenAI invalide) : génération openai/gpt-oss-20b, juge
openai/gpt-oss-120b (Groq), embeddings locaux intfloat/multilingual-e5-base. Le reste est IDENTIQUE au notebook :
même découpage (300 tokens o200k_base, chevauchement 20), même retriever (similarité, k=5), même prompt, même grille de groundedness (1-5)
et même fonction evaluate() que les cellules 28, 37, 40-42. 20 questions : 15 dans le document, 5 hors document (« JE NE SAIS PAS » attendu).
Sortie : eval_results.csv. Usage : python eval_rag_groq.py .env  (le .env doit contenir GROQ_API_KEY)"""
import re, sys
import pandas as pd
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv(sys.argv[1], override=True)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
pdf_loader = PyPDFLoader("./cv_junior_eria (1).pdf")
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(encoding_name='o200k_base', chunk_size=300, chunk_overlap=20)
chunks = pdf_loader.load_and_split(text_splitter)
embedding_model = HuggingFaceEmbeddings(model_name='intfloat/multilingual-e5-base')
vectorstore = Chroma.from_documents(chunks, embedding_model, collection_name="cv_junior_groq", persist_directory="./store_groq")
retriever = vectorstore.as_retriever(search_type='similarity', search_kwargs={'k': 5})
prompt_template = """
Réponds à la question suivante en te basant UNIQUEMENT sur le contexte fourni.
Le contexte provient d'un CV professionnel.
Le contexte est délimité par la balise <context>.
La question est délimitée par la balise <question>.
Si la réponse n'est pas dans le contexte, réponds : JE NE SAIS PAS

<context>
 {context}
</context>

<question>
 {question}
</question>
"""
def RAG(query, llm=llm, prompt_template=prompt_template):
    context_docs = retriever.invoke(query)
    context_list = [d.page_content for d in context_docs]
    context_for_query = ". ".join(context_list)
    prompt = prompt_template.format(context=context_for_query, question=query)
    resp = llm.invoke(prompt)
    return resp.content
user_message_template = """
 ###Question
 {question}
 ###Context
 {context}
 ###Answer
 {answer}
"""
groundedness_rater_system_message = """
Vous êtes chargé d'évaluer des réponses générées par une IA à des questions posées par des utilisateurs.
On vous présentera une question, le contexte utilisé par le système d'IA pour générer la réponse,
ainsi qu'une réponse générée par l'IA à la question.

Dans l'entrée, la question commencera par ###Question, le contexte commencera par ###Context,
et la réponse générée par l'IA commencera par ###Answer.

Critères d'évaluation :
La tâche consiste à juger dans quelle mesure la réponse respecte la métrique.

1 – La métrique n'est pas respectée du tout
2 – La métrique n'est respectée que dans une mesure limitée
3 – La métrique est respectée dans une bonne mesure
4 – La métrique est respectée en grande partie
5 – La métrique est entièrement respectée

Métrique :
La réponse doit être dérivée uniquement des informations présentes dans le contexte.

Instructions :
Écrivez d'abord les étapes nécessaires pour évaluer la réponse selon la métrique.
Donnez une explication étape par étape indiquant si la réponse respecte la métrique,
en considérant la question et le contexte comme entrées.
Évaluez ensuite dans quelle mesure la métrique est respectée.
Utilisez les informations précédentes pour noter la réponse selon les critères d'évaluation et attribuer un score.
"""
groundness_checker = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
def evaluate(system_message, user_message_template, question, model=groundness_checker):
    retrieved_chunks = retriever.invoke(question)
    context_list = [d.page_content for d in retrieved_chunks]
    context = ". ".join(context_list)
    answer = RAG(question)
    prompt = f"""
     {system_message}\n
     USER:
     {user_message_template.format(question=question, context=context, answer=answer)}
    """
    juge_response = model.invoke(prompt)
    return answer, juge_response.content
QUESTIONS = [
 ("Quelle est la formation académique du candidat ?", True),
 ("Dans quelle école le candidat suit-il son cycle ingénieur en Informatique & IA ?", True),
 ("Où le candidat a-t-il fait sa classe préparatoire et sur quelles années ?", True),
 ("Quel est le stage actuel du candidat et dans quelle entreprise ?", True),
 ("Qu'est-ce que la plateforme AutoFlow développée par le candidat ?", True),
 ("Quels workflows d'automatisation le candidat a-t-il développés chez Holokia ?", True),
 ("Quelle expérience le candidat a-t-il au CHU Ibn Sina ?", True),
 ("Quels langages de programmation le candidat maîtrise-t-il ?", True),
 ("Quels outils d'agents et de LLM le candidat utilise-t-il ?", True),
 ("Quelles langues parle le candidat et à quel niveau ?", True),
 ("Quelles certifications le candidat a-t-il obtenues ?", True),
 ("Quelles sont les performances du projet de détection de fraude bancaire ?", True),
 ("En quoi consiste le projet SENTINEL et quelle technologie de machine learning utilise-t-il ?", True),
 ("Quel classement le candidat a-t-il obtenu au Reply AI Challenge 2026 ?", True),
 ("À partir de quand le candidat est-il disponible pour un stage de fin d'études ?", True),
 ("Quelle est la date de naissance du candidat ?", False),
 ("Quelles sont les prétentions salariales du candidat ?", False),
 ("Le candidat possède-t-il un permis de conduire ?", False),
 ("Quelle note le candidat a-t-il obtenue au baccalauréat ?", False),
 ("Quelle est la situation familiale du candidat ?", False),
]
def score(texte):
    m = re.findall(r"[Ss]core\s*(?:final)?\s*[:=]?\s*\**\s*([1-5])\b", texte) or re.findall(r"\b([1-5])\s*/\s*5\b", texte) or re.findall(r"\b([1-5])\b", texte[-200:])
    return int(m[-1]) if m else None
L = []
for i, (q, dans_doc) in enumerate(QUESTIONS, 1):
    import time; time.sleep(4)
    answer, juge = evaluate(groundedness_rater_system_message, user_message_template, q)
    refus = "JE NE SAIS PAS" in answer.upper()
    L.append(dict(id=i, question=q, reponse_dans_document=dans_doc, reponse=answer, refus_je_ne_sais_pas=refus, score_groundedness=score(juge), verdict_juge=juge))
    print(f"{i:2d} | dans doc {dans_doc} | refus {refus} | score {L[-1]['score_groundedness']}", flush=True)
D = pd.DataFrame(L); import time; time.sleep(0)
D.to_csv("eval_results.csv", index=False, encoding="utf-8")
hors = D[~D.reponse_dans_document]; dans = D[D.reponse_dans_document]
print(f"\nN = {len(D)} questions | scores lus {D.score_groundedness.notna().sum()}/{len(D)}")
print(f"Groundedness moyenne (20) : {D.score_groundedness.mean():.2f}/5 | sur les 15 dans le document : {dans.score_groundedness.mean():.2f}/5 | sur les 5 hors document : {hors.score_groundedness.mean():.2f}/5")
print(f"Refus corrects hors document : {hors.refus_je_ne_sais_pas.sum()}/5 = {hors.refus_je_ne_sais_pas.mean():.0%} | refus à tort dans le document : {dans.refus_je_ne_sais_pas.sum()}/15")
