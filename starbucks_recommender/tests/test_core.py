import io
import unittest
import pandas as pd
from preprocessing import load_drinks
from recommender import recommend
from evaluation import ranking_metrics

CSV = b'Beverage_category,Beverage,Beverage_prep,Calories,Sugars (g),Caffeine (mg),Total Fat (g)\nCoffee,Latte,Tall,120,10,75,4\nTea,Tea,Tall,50,5,0,0\nCoffee,Mocha,Grande,250,25,150,8\n'
class TestCore(unittest.TestCase):
    def setUp(self):
        self.df = load_drinks(io.BytesIO(CSV))
    def test_load(self):
        self.assertEqual(len(self.df),3)
    def test_cold_start(self):
        self.assertEqual(len(recommend(self.df, top_k=2)),2)
    def test_liked(self):
        self.assertEqual(len(recommend(self.df, liked_ids=['0'], top_k=5)),2)
    def test_no_caffeine(self):
        result = recommend(self.df, caffeine='Không caffeine')
        self.assertTrue((result['caffeine_mg']==0).all())
    def test_metrics(self):
        m=ranking_metrics(['1','2'], ['1'], 2)
        self.assertAlmostEqual(m['Precision@K'],0.5)
if __name__=='__main__': unittest.main()
