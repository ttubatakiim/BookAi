from pathlib import Path
import pandas as pd
from src.baseline import split_ratings, popularity, evaluate
ROOT = Path(__file__).resolve().parent

def main():
    path = ROOT/'data/raw/ratings.csv'
    if not path.exists(): raise SystemExit('ratings.csv dosyasini data/raw klasorune koyun.')
    raw = pd.read_csv(path)
    ratings = raw[['user_id','book_id','rating']].dropna().drop_duplicates(['user_id','book_id'],keep='last')
    ratings = ratings[ratings.rating.between(1,5)]
    print('EDA:', {'ratings':len(ratings),'users':ratings.user_id.nunique(),'books':ratings.book_id.nunique(),'removed_rows':len(raw)-len(ratings)})
    train,test = split_ratings(ratings)
    ranking = popularity(train)
    result = evaluate(train,test,ranking)
    out = ROOT/'reports'; out.mkdir(exist_ok=True)
    pd.DataFrame({'book_id':ranking}).to_csv(out/'ranking.csv',index=False)
    train.to_csv(out/'train.csv',index=False)
    test.to_csv(out/'test.csv',index=False)
    result.to_csv(out/'baseline_metrics.csv',index=False)
    cols = ['precision@10','recall@10','ndcg@10']
    print('Evaluated users:',len(result)); print(result[cols].mean())
    print(result.assign(group=pd.cut(result.train_count,[0,20,50,float('inf')],labels=['1-20','21-50','51+'])).groupby('group',observed=True)[cols].agg(['mean','count']))
if __name__=='__main__': main()
