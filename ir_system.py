"""
Information Retrieval System for SciFact Dataset
Classical IR (BM25)
- Builds inverted index
- Runs retrieval on odd-numbered queries only
- Writes TREC-format Results file named exactly: "Results"
"""

import json
import math
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Set
from pathlib import Path
import argparse

from preprocessing import Preprocessor


class IRSystem:
    def __init__(self, use_stemming=True, use_stopwords=True):
        # Step 1 preprocessor
        self.preprocessor = Preprocessor(
            use_stemming=use_stemming,
            use_stopwords=use_stopwords,
            min_token_length=3
        )

        # Step 2 index structures
        self.inverted_index = defaultdict(list)  # term -> [(doc_id, tf), ...]
        self.doc_lengths = {}                    # doc_id -> length
        self.doc_freq = defaultdict(int)         # term -> df
        self.corpus_size = 0
        self.avg_doc_length = 0.0

        # BM25 parameters
        self.k1 = 1.5
        self.b = 0.75

    def build_index(self, corpus_file: str):
        print("\n" + "=" * 60)
        print("STEP 2: BUILDING INVERTED INDEX")
        print("=" * 60)

        doc_term_freq = {}  # doc_id -> Counter(term->freq)

        with open(corpus_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                if line_num % 1000 == 0:
                    print(f"Indexed {line_num} documents...")

                doc = json.loads(line)
                doc_id = doc["_id"]

                title = doc.get("title", "")
                text = doc.get("text", "")

                tokens = self.preprocessor.preprocess_document(title, text)
                term_freq = Counter(tokens)

                doc_term_freq[doc_id] = term_freq
                self.doc_lengths[doc_id] = len(tokens)
                self.corpus_size += 1

        self.avg_doc_length = sum(self.doc_lengths.values()) / max(self.corpus_size, 1)

        print("Building inverted index structure...")
        for doc_id, term_freq in doc_term_freq.items():
            for term, freq in term_freq.items():
                self.inverted_index[term].append((doc_id, freq))
                self.doc_freq[term] += 1

        vocab_size = self.preprocessor.get_vocabulary_size()
        print("\nIndex built successfully!")
        print(f"  - Documents indexed: {self.corpus_size}")
        print(f"  - Vocabulary size: {vocab_size}")
        print(f"  - Average document length: {self.avg_doc_length:.2f} tokens")
        print("=" * 60)

    def bm25_score(self, query_terms: List[str], doc_id: str, doc_term_freq: Dict[str, int]) -> float:
        score = 0.0
        doc_length = self.doc_lengths.get(doc_id, 0)
        if doc_length == 0:
            return 0.0

        for term in query_terms:
            if term not in self.inverted_index:
                continue

            df = self.doc_freq[term]
            # BM25 IDF (with +1 to avoid negatives)
            idf = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1.0)

            tf = doc_term_freq.get(term, 0)
            if tf == 0:
                continue

            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
            score += idf * (numerator / denominator)

        return score

    def search(self, query: str, top_k: int = 100) -> List[Tuple[str, float]]:
        query_terms = self.preprocessor.preprocess_query(query)
        if not query_terms:
            return []

        candidate_docs = set()
        for term in query_terms:
            if term in self.inverted_index:
                for doc_id, _ in self.inverted_index[term]:
                    candidate_docs.add(doc_id)

        scores = []
        for doc_id in candidate_docs:
            doc_term_freq = {}
            for term in query_terms:
                if term in self.inverted_index:
                    for did, tf in self.inverted_index[term]:
                        if did == doc_id:
                            doc_term_freq[term] = tf
                            break

            score = self.bm25_score(query_terms, doc_id, doc_term_freq)
            if score > 0:
                scores.append((doc_id, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


def load_queries(queries_file: str) -> Dict[str, str]:
    """Load queries from SciFact queries.jsonl"""
    queries = {}
    with open(queries_file, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            queries[q["_id"]] = q["text"]
    return queries


def odd_query_ids(all_query_ids: Set[str]) -> Set[str]:
    """Return only odd-numbered query IDs (1,3,5,...)"""
    out = set()
    for qid in all_query_ids:
        try:
            if int(qid) % 2 == 1:
                out.add(qid)
        except ValueError:
            # If query IDs aren't integers, keep all (fallback)
            out.add(qid)
    return out


def write_results(results: Dict[str, List[Tuple[str, float]]], output_file: str, run_name: str = "BM25_run"):
    """Write results in TREC format (top-100 per query)"""
    with open(output_file, "w", encoding="utf-8") as f:
        for query_id in sorted(results.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            for rank, (doc_id, score) in enumerate(results[query_id], 1):
                f.write(f"{query_id} Q0 {doc_id} {rank} {score:.6f} {run_name}\n")


def main():
    parser = argparse.ArgumentParser(description="SciFact BM25 IR System (Classical IR)")
    parser.add_argument("--dataset_dir", type=str, default=None,
                        help="Path to dataset folder containing corpus.jsonl, queries.jsonl, qrels/")
    parser.add_argument("--run_name", type=str, default="BM25_baseline")
    parser.add_argument("--top_k", type=int, default=100)
    args = parser.parse_args()

    BASE_DIR = Path(__file__).resolve().parent  # .../A1
    DATASET_DIR = Path(args.dataset_dir).resolve() if args.dataset_dir else (BASE_DIR / "scifact")
    QRELS_DIR = DATASET_DIR / "qrels"

    CORPUS_PATH = DATASET_DIR / "corpus.jsonl"
    QUERIES_PATH = DATASET_DIR / "queries.jsonl"
    TEST_QRELS_PATH = QRELS_DIR / "test.tsv"  # used later by evaluate.py (not required here)
    OUTPUT_PATH = BASE_DIR / "Results"        # required exact name

    # Sanity checks
    for p in [CORPUS_PATH, QUERIES_PATH, TEST_QRELS_PATH]:
        print(f"{p} -> exists={p.exists()}")

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"Missing corpus file: {CORPUS_PATH}")
    if not QUERIES_PATH.exists():
        raise FileNotFoundError(f"Missing queries file: {QUERIES_PATH}")

    print("\n" + "=" * 60)
    print("INFORMATION RETRIEVAL SYSTEM")
    print("Dataset: SciFact")
    print("Model: BM25 (Classical IR)")
    print("=" * 60)

    ir_system = IRSystem(use_stemming=True, use_stopwords=True)

    print("\n" + "=" * 60)
    print("STEP 1: PREPROCESSING")
    print("=" * 60)
    ir_system.preprocessor.print_statistics()

    # Step 2: Build index
    ir_system.build_index(str(CORPUS_PATH))

    # Load queries
    print("\n" + "=" * 60)
    print("LOADING QUERIES")
    print("=" * 60)
    all_queries = load_queries(str(QUERIES_PATH))
    test_query_ids = odd_query_ids(set(all_queries.keys()))

    print(f"Total queries loaded: {len(all_queries)}")
    print(f"Odd-numbered queries used (test): {len(test_query_ids)}")

    # Step 3: Retrieval and ranking
    print("\n" + "=" * 60)
    print("STEP 3: RETRIEVAL AND RANKING")
    print("=" * 60)

    results = {}
    ordered_test_ids = sorted(test_query_ids, key=lambda x: int(x) if str(x).isdigit() else str(x))
    for i, qid in enumerate(ordered_test_ids, 1):
        if i % 50 == 0:
            print(f"Processed {i}/{len(ordered_test_ids)} queries...")
        results[qid] = ir_system.search(all_queries[qid], top_k=args.top_k)

    write_results(results, str(OUTPUT_PATH), run_name=args.run_name)
    print("\n" + "=" * 60)
    print(f"Results written to: {OUTPUT_PATH}")
    print(f"Queries processed: {len(results)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
