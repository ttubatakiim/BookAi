import numpy as np
import pandas as pd

def split_ratings(ratings, seed=42):
    rng = np.random.default_rng(seed)
    train, test = [], []
    for _, group in ratings.groupby('user_id', sort=True):
        indices = rng.permutation(len(group))
        n = min(len(group)-1, max(1, int(len(group)*0.2)))
        test.append(group.iloc[indices[:n]])
        train.append(group.iloc[indices[n:]])
    return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True)

def popularity(train):
    stats = train.groupby('book_id').rating.agg(['mean','count'])
    prior = train.rating.mean()
    stats['score'] = (stats['count']*stats['mean']+20*prior)/(stats['count']+20)
    return stats.reset_index().sort_values(['score','book_id'], ascending=[False,True]).book_id.tolist()

def recommend(ranking, seen, k=10):
    return [book for book in ranking if book not in seen][:k]

def metrics(pred, relevant, k=10):
    hits = [int(b in relevant) for b in pred[:k]]
    dcg = sum(h/np.log2(i+2) for i,h in enumerate(hits))
    ideal = sum(1/np.log2(i+2) for i in range(min(k,len(relevant))))
    return [sum(hits)/k, sum(hits)/len(relevant) if relevant else 0, dcg/ideal if ideal else 0]

def evaluate(train, test, ranking):
    seen = train.groupby('user_id').book_id.agg(set).to_dict()
    rows = []
    for user, group in test.groupby('user_id'):
        relevant = set(group.loc[group.rating>=4,'book_id'])
        if not relevant: continue
        history = seen.get(user,set())
        rows.append([user,len(history),*metrics(recommend(ranking,history),relevant)])
    return pd.DataFrame(rows,columns=['user_id','train_count','precision@10','recall@10','ndcg@10'])
