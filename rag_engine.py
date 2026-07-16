import json
import os
import pickle

import faiss

from build_index import build_index


class RAGEngine:
    def __init__(self):
        self._ensure_assets()
        with open("docs.json", "r", encoding="utf-8") as handle:
            self.docs = json.load(handle)
        with open("vectorizer.pkl", "rb") as handle:
            self.vectorizer = pickle.load(handle)
        self.index = faiss.read_index("rag.index")

    def _ensure_assets(self):
        if not os.path.exists("rag.index") or not os.path.exists("docs.json") or not os.path.exists("vectorizer.pkl"):
            build_index()

    def retrieve(self, query, k=3):
        emb = self.vectorizer.transform([query]).toarray().astype("float32")
        _, I = self.index.search(emb, k)
        return [self.docs[idx] for idx in I[0]]

    def generate_plan(self, date, hours, subject):
        retrieved = self.retrieve(subject)

        plan = f"""
        Study Plan for {date}

        Subject: {subject}
        Total Study Hours: {hours}

        Recommended Topics from RAG:
        1. {retrieved[0][:200]}...
        2. {retrieved[1][:200]}...
        3. {retrieved[2][:200]}...

        Suggested Time Allocation:
        - 40%: Core Concepts
        - 30%: Practice Questions
        - 20%: Revision
        - 10%: Mock Tests

        Personalized Tips:
        • Start with the highest-weightage topics.
        • Do spaced repetition for weak areas.
        """

        return plan
