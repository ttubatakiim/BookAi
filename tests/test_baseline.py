import unittest
import pandas as pd
from src.baseline import split_ratings, recommend, metrics, popularity, evaluate
class TestBaseline(unittest.TestCase):
    def test_split(self):
        df=pd.DataFrame({'user_id':[1,1,2,2,3],'book_id':[1,2,1,3,4],'rating':[5,4,4,5,3]})
        a,b=split_ratings(df)
        self.assertEqual(len(a)+len(b),len(df))
        self.assertTrue(a.merge(b,on=['user_id','book_id']).empty)
        self.assertEqual(set(a.user_id),{1,2,3})
        self.assertTrue(a.equals(split_ratings(df)[0]))
        self.assertEqual(len(evaluate(a,b,popularity(a))),2)
    def test_seen(self): self.assertEqual(recommend([1,2,3],{1},1),[2])
    def test_metrics(self): self.assertEqual(metrics([1,2],{1,2},2),[1,1,1])
if __name__=='__main__': unittest.main()
