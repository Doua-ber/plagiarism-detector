
import re
from pathlib import Path
from io import BytesIO

import fitz
import docx
import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Plagiarism Detector",
    page_icon="🔎",
    layout="wide"
)

CORPUS_DIR = Path("corpus")


# ==========================================
# 2. EXTRACTION DU TEXTE
# ==========================================

def extract_text(file_name, file_bytes):

    extension = Path(file_name).suffix.lower()

    try:
        if extension == ".txt":
            return file_bytes.decode("utf-8", errors="replace")

        elif extension == ".pdf":
            pdf = fitz.open(stream=file_bytes, filetype="pdf")
            text = "\n".join(page.get_text() for page in pdf)
            pdf.close()
            return text

        elif extension == ".docx":
            document = docx.Document(BytesIO(file_bytes))
            return "\n".join(p.text for p in document.paragraphs)

        else:
            return ""

    except Exception as e:
        st.warning(f"Erreur de lecture de {file_name}: {e}")
        return ""


# ==========================================
# 3. SEGMENTATION EN PHRASES
# ==========================================

def split_sentences(text):

    text = re.sub(r"\s+", " ", text).strip()

    sentences = re.split(r"(?<=[.!?؟])\s+", text)

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.split()) >= 4
    ]


# ==========================================
# 4. CHARGEMENT DU CORPUS
# ==========================================

def load_corpus(uploaded_files):

    documents = []

    # Documents déjà présents dans le dossier corpus
    for path in CORPUS_DIR.iterdir():

        if path.is_file() and path.suffix.lower() in [
            ".txt", ".pdf", ".docx"
        ]:

            text = extract_text(
                path.name,
                path.read_bytes()
            )

            if text.strip():
                documents.append({
                    "name": path.name,
                    "text": text
                })

    # Documents ajoutés depuis l'interface
    for file in uploaded_files:

        text = extract_text(
            file.name,
            file.getvalue()
        )

        if text.strip():
            documents.append({
                "name": file.name,
                "text": text
            })

    return documents


# ==========================================
# 5. MOTEUR DE DETECTION
# ==========================================

def detect_plagiarism(submitted_text, corpus):

    source_passages = []
    source_names = []

    # Découper tous les documents du corpus
    for document in corpus:

        passages = split_sentences(document["text"])

        for passage in passages:
            source_passages.append(passage)
            source_names.append(document["name"])

    # Découper le document soumis
    submitted_sentences = split_sentences(submitted_text)

    if not source_passages:
        return None

    if not submitted_sentences:
        return None

    # Créer les représentations TF-IDF
    all_texts = source_passages + submitted_sentences

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b"
    )

    try:
        matrix = vectorizer.fit_transform(all_texts)
    except ValueError:
        return None

    source_matrix = matrix[:len(source_passages)]
    submitted_matrix = matrix[len(source_passages):]

    # Comparer chaque phrase avec le corpus
    similarities = cosine_similarity(
        submitted_matrix,
        source_matrix
    )

    results = []

    for i, sentence in enumerate(submitted_sentences):

        best_index = similarities[i].argmax()
        best_score = similarities[i][best_index]

        results.append({
            "Phrase analysée": sentence,
            "Document source": source_names[best_index],
            "Passage source": source_passages[best_index],
            "Similarité (%)": round(float(best_score) * 100, 2)
        })

    return pd.DataFrame(results)


# ==========================================
# 6. INTERFACE UTILISATEUR
# ==========================================

st.title("🔎 Plagiarism Detector")

st.write(
    "Un outil intelligent pour détecter les ressemblances "
    "entre un document soumis et un corpus de référence."
)

st.divider()

# Sidebar
st.sidebar.title("Configuration")

st.sidebar.info(
    "Le corpus contient les documents utilisés "
    "comme références pour la détection."
)

reference_files = st.sidebar.file_uploader(
    "Ajouter des documents au corpus",
    type=["txt", "pdf", "docx"],
    accept_multiple_files=True
)

threshold = st.sidebar.slider(
    "Seuil de similarité (%)",
    min_value=10,
    max_value=100,
    value=50,
    step=5
)

st.sidebar.caption(
    "Une phrase est signalée si sa similarité atteint ce seuil."
)

# Chargement du corpus
corpus = load_corpus(reference_files or [])

# Statistiques du corpus
col1, col2 = st.columns(2)

with col1:
    st.metric("Documents dans le corpus", len(corpus))

with col2:
    st.metric(
        "Passages de référence",
        sum(len(split_sentences(d["text"])) for d in corpus)
    )

st.divider()

# Importation du document à analyser
st.subheader("1. Importer le document à analyser")

submitted_file = st.file_uploader(
    "Choisir un document PDF, DOCX ou TXT",
    type=["pdf", "docx", "txt"],
    key="submitted_document"
)

if submitted_file is not None:

    submitted_text = extract_text(
        submitted_file.name,
        submitted_file.getvalue()
    )

    if submitted_text.strip():

        with st.expander("Consulter le texte extrait"):
            st.write(submitted_text[:5000])

        st.subheader("2. Lancer la détection")

        if st.button(
            "🔍 Analyser le document",
            type="primary",
            use_container_width=True
        ):

            if not corpus:
                st.error(
                    "Le corpus est vide. Ajoutez des documents "
                    "de référence avant de commencer."
                )

            else:

                with st.spinner("Analyse en cours..."):

                    results = detect_plagiarism(
                        submitted_text,
                        corpus
                    )

                if results is None or results.empty:

                    st.error(
                        "Impossible de comparer les documents. "
                        "Vérifiez leur contenu."
                    )

                else:

                    # Identifier les phrases suspectes
                    results["Statut"] = results[
                        "Similarité (%)"
                    ].apply(
                        lambda score:
                        "Suspect" if score >= threshold
                        else "Non signalé"
                    )

                    suspicious = results[
                        results["Statut"] == "Suspect"
                    ]

                    # Couverture du texte signalé
                    total_words = sum(
                        len(s.split())
                        for s in results["Phrase analysée"]
                    )

                    suspicious_words = sum(
                        len(s.split())
                        for s in suspicious["Phrase analysée"]
                    )

                    coverage = (
                        suspicious_words / total_words * 100
                        if total_words else 0
                    )

                    # Résultats
                    st.divider()
                    st.subheader("3. Résultats de l'analyse")

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Couverture des passages signalés",
                        f"{coverage:.1f}%"
                    )

                    c2.metric(
                        "Passages suspects",
                        len(suspicious)
                    )

                    c3.metric(
                        "Passages analysés",
                        len(results)
                    )

                    st.progress(int(coverage))

                    st.caption(
                        "La couverture représente la proportion "
                        "de mots appartenant aux phrases signalées. "
                        "Ce n'est pas une preuve de plagiat."
                    )

                    st.subheader("4. Passages similaires")

                    if suspicious.empty:

                        st.success(
                            "Aucun passage n'a dépassé le seuil choisi."
                        )

                    else:

                        for index, row in suspicious.iterrows():

                            with st.expander(
                                f"⚠️ {row['Similarité (%)']}% — "
                                f"{row['Document source']}"
                            ):

                                st.markdown("**Passage soumis :**")
                                st.write(row["Phrase analysée"])

                                st.markdown("**Passage de référence :**")
                                st.write(row["Passage source"])

                                st.caption(
                                    f"Source : {row['Document source']}"
                                )

                    st.subheader("5. Tableau détaillé")

                    st.dataframe(
                        results,
                        use_container_width=True,
                        hide_index=True
                    )

                    # Export CSV
                    csv = results.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "📥 Télécharger les résultats CSV",
                        data=csv,
                        file_name="rapport_plagiat.csv",
                        mime="text/csv"
                    )

    else:

        st.error("Le document ne contient aucun texte exploitable.")

else:

    st.info(
        "Importez un document pour commencer l'analyse."
    )

st.divider()

#streamlit run app.py
