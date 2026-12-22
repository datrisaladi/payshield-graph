"""Hybrid Policy + GraphRAG retriever over markdown risk policies and k-hop graph context."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from payshield.config import POLICIES_DIR

logger = logging.getLogger(__name__)

POLICY_ID_RE = re.compile(r"\b(POL-[A-Z]+-\d+)\b")


@dataclass(frozen=True)
class PolicyChunk:
    chunk_id: str
    policy_id: str
    title: str
    source_file: str
    text: str


@dataclass(frozen=True)
class RetrievalHit:
    policy_id: str
    title: str
    source_file: str
    score: float
    excerpt: str


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{3,}", text.lower()))


def load_policy_chunks(policies_dir: Path = POLICIES_DIR) -> list[PolicyChunk]:
    chunks: list[PolicyChunk] = []
    for path in sorted(policies_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8").strip()
        lines = raw.splitlines()
        title = lines[0].lstrip("#").strip() if lines else path.stem
        m = POLICY_ID_RE.search(title) or POLICY_ID_RE.search(raw)
        policy_id = m.group(1) if m else path.stem.upper()

        # Keep each policy split cleanly by top-level bullet sections for concise citations
        body_sections: list[str] = []
        current: list[str] = []
        for line in lines[1:]:
            if line.startswith("- ") and current:
                body_sections.append("\n".join(current).strip())
                current = [line]
            elif line.strip():
                current.append(line)
        if current:
            body_sections.append("\n".join(current).strip())

        if not body_sections:
            body_sections = [raw]

        for idx, sec in enumerate(body_sections):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{policy_id}#{idx}",
                    policy_id=policy_id,
                    title=title,
                    source_file=path.name,
                    text=f"{title}\n{sec}",
                )
            )
    return chunks


class HybridPolicyRetriever:
    """Combines TF-IDF cosine similarity with lexical overlap (and optional HF embeddings)."""

    def __init__(self, policies_dir: Path = POLICIES_DIR) -> None:
        self.chunks = load_policy_chunks(policies_dir)
        self.corpus = [c.text for c in self.chunks]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus) if self.corpus else None
        self.token_sets = [_tokenize(c.text) for c in self.chunks]

        self._hf_model = None
        self._hf_embs = None
        if os.getenv("PAYSHIELD_USE_HF_EMBEDDINGS") == "1" and self.corpus:
            try:
                from sentence_transformers import SentenceTransformer

                self._hf_model = SentenceTransformer("all-MiniLM-L6-v2")
                self._hf_embs = self._hf_model.encode(self.corpus, normalize_embeddings=True)
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning("HF embeddings unavailable (%s); falling back to TF-IDF.", exc)
                self._hf_model = None
                self._hf_embs = None

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievalHit]:
        if not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self.tfidf_matrix)[0]

        q_toks = _tokenize(query)
        lex_scores = np.array(
            [len(q_toks & ts) / max(1, len(q_toks)) for ts in self.token_sets],
            dtype=np.float32,
        )

        if self._hf_model is not None and self._hf_embs is not None:
            q_emb = self._hf_model.encode([query], normalize_embeddings=True)[0]
            sem_scores = np.dot(self._hf_embs, q_emb)
            scores = 0.45 * sem_scores + 0.35 * tfidf_scores + 0.20 * lex_scores
        else:
            scores = 0.65 * tfidf_scores + 0.35 * lex_scores

        order = np.argsort(scores)[::-1]
        seen_policies: set[str] = set()
        hits: list[RetrievalHit] = []
        for idx in order:
            chunk = self.chunks[int(idx)]
            score = float(scores[int(idx)])
            if score <= 0.02 and hits:
                continue
            # Deduplicate by policy_id so multi-agent memos cite diverse relevant rules
            if chunk.policy_id in seen_policies and len(self.chunks) > top_k:
                continue
            seen_policies.add(chunk.policy_id)
            excerpt = chunk.text.replace("\n", " ")
            if len(excerpt) > 280:
                excerpt = excerpt[:277].rstrip() + "..."
            hits.append(
                RetrievalHit(
                    policy_id=chunk.policy_id,
                    title=chunk.title,
                    source_file=chunk.source_file,
                    score=round(score, 4),
                    excerpt=excerpt,
                )
            )
            if len(hits) >= top_k:
                break
        return hits

    def build_graphrag_query(self, row: dict, graph_evidence: dict, reason_codes: list[dict]) -> str:
        """Turn structured SQL flags, k-hop graph evidence, and reason codes into a retrieval query."""
        terms: list[str] = []
        if row.get("seller_country") == "IN":
            terms.append("India RBI Business PAN purpose code KYC LITE_KYC FULL_KYC")
            if float(row.get("seller_age_days", 99)) < 30:
                terms.append("new seller Indian freelancer fairness milestone first payment")
        if int(row.get("buyer_new_device", 0)) == 1 and int(row.get("ip_country_mismatch", 0)) == 1:
            terms.append("account takeover new device IP country mismatch amount jump")
        if int(row.get("card_small_tx_1h", 0)) >= 2 or int(row.get("device_distinct_cards_24h", 0)) >= 3:
            terms.append("card testing stolen card probe charges guest velocity")
        if len(graph_evidence.get("shared_device_sellers", [])) >= 2 or len(graph_evidence.get("shared_ip_sellers", [])) >= 2:
            terms.append("collusive seller mule network shared device IP bust-out ring")
        if int(row.get("buyer_prior_disputes", 0)) >= 2 or float(row.get("buyer_dispute_rate", 0)) >= 0.25:
            terms.append("dispute abuse item not received chargeback friendly fraud")
        if int(row.get("injection_detected", 0)) == 1:
            terms.append("untrusted text prompt injection PII masking override")
        for rc in reason_codes[:3]:
            terms.append(rc["label"])
        return " ".join(terms) or "cross-border payment risk review KYC policy"
