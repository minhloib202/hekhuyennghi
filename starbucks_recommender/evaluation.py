"""Offline ranking evaluation from EXPLICIT user feedback, never synthetic ground truth."""
import numpy as np
import pandas as pd

def ranking_metrics(recommended_ids, relevant_ids, k=5):
    relevant = set(map(str, relevant_ids))
    rec = list(map(str, recommended_ids))[:k]
    hits = [int(x in relevant) for x in rec]
    precision = sum(hits)/k if k else 0.0
    recall = sum(hits)/len(relevant) if relevant else np.nan
    dcg = sum(hit/np.log2(i+2) for i, hit in enumerate(hits))
    idcg = sum(1/np.log2(i+2) for i in range(min(len(relevant), k)))
    ndcg = dcg/idcg if idcg else np.nan
    return {'Precision@K': precision, 'Recall@K': recall, 'NDCG@K': ndcg}

def evaluate_feedback(df, feedback, k=5):
    """Evaluate saved recommendation impressions against explicit likes/dislikes.

    CSV schema: session_id,drink_id,rank,liked (1 or 0). Each session is
    one recommendation list; relevant items are liked items within that list.
    This is impression-level evaluation, not an unbiased offline holdout.
    """
    needed = {'session_id','drink_id','rank','liked'}
    if not needed.issubset(feedback.columns):
        raise ValueError('Feedback CSV cần: session_id, drink_id, rank, liked')
    valid = set(df['drink_id'].astype(str))
    f = feedback.copy()
    f['drink_id'] = f['drink_id'].astype(str)
    f['rank'] = pd.to_numeric(f['rank'], errors='coerce')
    f['liked'] = pd.to_numeric(f['liked'], errors='coerce')
    f = f[f['drink_id'].isin(valid) & f['rank'].notna() & f['liked'].isin([0,1])]
    scores = []
    for _, group in f.groupby('session_id'):
        group = group.sort_values('rank').drop_duplicates('drink_id')
        if group.empty or not (group['liked']==1).any():
            continue
        scores.append(ranking_metrics(group['drink_id'], group.loc[group['liked']==1,'drink_id'], k))
    if not scores:
        return None
    return pd.DataFrame(scores).mean().to_dict(), len(scores)
