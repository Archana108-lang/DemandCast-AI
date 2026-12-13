import unittest,tempfile
from pathlib import Path
from generate_data import catalog,series
from forecasting_engine import forecast,inventory,wmape
from drift_detection import detect
import database
class Core(unittest.TestCase):
    def test_catalog(self):
        self.assertEqual(len(catalog()),520);self.assertEqual(catalog().sku.nunique(),520)
        self.assertEqual(len(series('SKU0519','DC49')),420)
    def test_forecast(self):
        for h in [7,14,30]:
            f=forecast('SKU0519','DC49',h)
            self.assertEqual(len(f['p50']),h)
            self.assertTrue(all(0<=a<=b<=c for a,b,c in zip(f['p10'],f['p50'],f['p90'])))
            self.assertGreaterEqual(inventory(f)['reorder_quantity'],0)
    def test_wmape(self):self.assertAlmostEqual(wmape([10,20],[12,18]),4/30)
    def test_drift(self):self.assertIn('trigger',detect())
    def test_database(self):
        original=database.DB
        try:
            with tempfile.TemporaryDirectory() as d:
                database.DB=Path(d)/'test.db'
                i=database.save('SKU0000','DC00',{'a':1});self.assertEqual(database.history()[0]['id'],i);self.assertEqual(database.delete(i),1)
                database.save('SKU0000','DC00',{});self.assertEqual(database.delete(),1)
        finally:database.DB=original
if __name__=='__main__':unittest.main()
