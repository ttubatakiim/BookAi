from pathlib import Path
import pandas as pd
import streamlit as st
from src.baseline import recommend
root=Path(__file__).resolve().parent
st.title('BookAI – Kitap Öneri Sistemi')
st.caption('İlk prototip: popülerlik tabanlı model; henüz kişiselleştirilmiş sıralama yok.')
try:
    books=pd.read_csv(root/'data/raw/books.csv')
    train=pd.read_csv(root/'reports/train.csv')
    ranking=pd.read_csv(root/'reports/ranking.csv').book_id.tolist()
except FileNotFoundError:
    st.error('Önce veri setini ekleyip python run.py çalıştırın.'); st.stop()
user=st.selectbox('Kullanıcı', sorted(train.user_id.unique()))
seen=set(train.loc[train.user_id==user,'book_id'])
ids=recommend(ranking,seen)
result=books.set_index('book_id').reindex(ids).reset_index()
st.dataframe(result[['title','authors']],hide_index=True)
