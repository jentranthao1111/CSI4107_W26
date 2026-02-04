"""
Evaluation script for IR system
Computes MAP (Mean Average Precision) and other metrics
"""

from collections import defaultdict
from typing import Dict, List, Tuple
import os

def load_qrels(qrels_file: str) -> Dict[str, Dict[str, int]]:
    """
    Load relevance judgments (qrels)
    Returns: {query_id: {doc_id: relevance_score}}
    """
    qrels = defaultdict(dict)
    with open(qrels_file, 'r', encoding='utf-8') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                query_id = parts[0]
                doc_id = parts[1]
                relevance = int(parts[2])
                qrels[query_id][doc_id] = relevance
    return qrels


def load_results(results_file: str) -> Dict[str, List[Tuple[str, float]]]:
    """
    Load system results
    Returns: {query_id: [(doc_id, score), ...]}
    """
    results = defaultdict(list)
    with open(results_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                query_id = parts[0]
                doc_id = parts[2]
                rank = int(parts[3])
                score = float(parts[4])
                results[query_id].append((doc_id, score))
    return results


def average_precision(retrieved: List[str], relevant: set) -> float:
    """
    Compute Average Precision for a single query
    AP = (sum of P@k for each relevant doc) / total number of relevant docs
    """
    if not relevant:
        return 0.0
    
    num_relevant_seen = 0
    sum_precisions = 0.0
    
    for rank, doc_id in enumerate(retrieved, 1):
        if doc_id in relevant:
            num_relevant_seen += 1
            precision_at_k = num_relevant_seen / rank
            sum_precisions += precision_at_k
    
    return sum_precisions / len(relevant) if relevant else 0.0


def precision_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """Compute Precision@k"""
    retrieved_at_k = retrieved[:k]
    relevant_retrieved = sum(1 for doc in retrieved_at_k if doc in relevant)
    return relevant_retrieved / k if k > 0 else 0.0


def recall_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """Compute Recall@k"""
    if not relevant:
        return 0.0
    retrieved_at_k = retrieved[:k]
    relevant_retrieved = sum(1 for doc in retrieved_at_k if doc in relevant)
    return relevant_retrieved / len(relevant)


def ndcg_at_k(retrieved: List[str], relevant: set, k: int) -> float:
    """Compute NDCG@k (Normalized Discounted Cumulative Gain)"""
    retrieved_at_k = retrieved[:k]
    
    # DCG
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_at_k, 1):
        rel = 1 if doc_id in relevant else 0
        dcg += rel / (i if i <= 1 else (i * 0.6309297535714574))  # log2(i+1)
    
    # IDCG (ideal DCG)
    ideal_retrieved = min(k, len(relevant))
    idcg = 0.0
    for i in range(1, ideal_retrieved + 1):
        idcg += 1 / (i if i <= 1 else (i * 0.6309297535714574))
    
    return dcg / idcg if idcg > 0 else 0.0


def evaluate(results_file: str, qrels_file: str, get_test_queries_only: bool = True):
    """Main evaluation function"""
    
    # Load qrels and results
    qrels = load_qrels(qrels_file)
    results = load_results(results_file)
    
    # Filter for test queries only (odd numbered)
    if get_test_queries_only:
        test_query_ids = {qid for qid in qrels.keys() if int(qid) % 2 == 1}
    else:
        test_query_ids = set(qrels.keys())
    
    # Compute metrics for each query
    aps = []
    precisions_5 = []
    precisions_10 = []
    recalls_10 = []
    ndcgs_10 = []
    
    num_queries_with_results = 0
    num_queries_with_relevant = 0
    
    for query_id in sorted(test_query_ids, key=lambda x: int(x)):
        if query_id not in results:
            continue
            
        num_queries_with_results += 1
        
        # Get retrieved docs and relevant docs
        retrieved = [doc_id for doc_id, _ in results[query_id]]
        relevant = set(qrels[query_id].keys())
        
        if not relevant:
            continue
            
        num_queries_with_relevant += 1
        
        # Compute metrics
        ap = average_precision(retrieved, relevant)
        p5 = precision_at_k(retrieved, relevant, 5)
        p10 = precision_at_k(retrieved, relevant, 10)
        r10 = recall_at_k(retrieved, relevant, 10)
        ndcg10 = ndcg_at_k(retrieved, relevant, 10)
        
        aps.append(ap)
        precisions_5.append(p5)
        precisions_10.append(p10)
        recalls_10.append(r10)
        ndcgs_10.append(ndcg10)
    
    # Compute mean metrics
    map_score = sum(aps) / len(aps) if aps else 0.0
    mean_p5 = sum(precisions_5) / len(precisions_5) if precisions_5 else 0.0
    mean_p10 = sum(precisions_10) / len(precisions_10) if precisions_10 else 0.0
    mean_r10 = sum(recalls_10) / len(recalls_10) if recalls_10 else 0.0
    mean_ndcg10 = sum(ndcgs_10) / len(ndcgs_10) if ndcgs_10 else 0.0
    
    # Print results
    print("="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    print(f"Number of test queries evaluated: {num_queries_with_relevant}")
    print(f"Number of queries with results: {num_queries_with_results}")
    print()
    print("Metrics:")
    print(f"  MAP (Mean Average Precision): {map_score:.4f}")
    print(f"  P@5  (Precision at 5):         {mean_p5:.4f}")
    print(f"  P@10 (Precision at 10):        {mean_p10:.4f}")
    print(f"  R@10 (Recall at 10):           {mean_r10:.4f}")
    print(f"  NDCG@10:                       {mean_ndcg10:.4f}")
    print("="*80)
    
    return {
        'MAP': map_score,
        'P@5': mean_p5,
        'P@10': mean_p10,
        'R@10': mean_r10,
        'NDCG@10': mean_ndcg10,
        'num_queries': num_queries_with_relevant
    }


if __name__ == "__main__":
    # results_file = '/Results.txt'
    # qrels_file = '/scifact/qrels/train.tsv'
    
    # metrics = evaluate(results_file, qrels_file, get_test_queries_only=True)
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # .../A1
    results_file = os.path.join(BASE_DIR, "Results")       # your output file
    qrels_file = os.path.join(BASE_DIR, "scifact", "qrels", "train.tsv")  # gold labels

    metrics = evaluate(results_file, qrels_file, get_test_queries_only=True)
