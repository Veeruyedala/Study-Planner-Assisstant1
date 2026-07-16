import json
import pickle

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def load_data(path="data/syllabus.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = text.split("\n\n")  # simple chunking by paragraph
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def build_index():
    docs = load_data()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500)
    embeddings = vectorizer.fit_transform(docs).toarray().astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, "rag.index")

    with open("docs.json", "w", encoding="utf-8") as f:
        json.dump(docs, f)

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Index built successfully!")


if __name__ == "__main__":
    build_index()
