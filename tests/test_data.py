import unittest
from peftlab.data import canonical, record_id, deduplicate, sample
from peftlab.run import metrics

class DataTests(unittest.TestCase):
    def test_normalized_hash(self):
        self.assertEqual(record_id(" a  B "),record_id("A b"))
    def test_conflict_removed(self):
        rows=[{"id":"x","label":0},{"id":"x","label":1},{"id":"y","label":2},{"id":"y","label":2}]
        self.assertEqual(deduplicate(rows),[{"id":"y","label":2}])
    def test_sampling(self):
        rows=[{"id":str(i),"label":i%3} for i in range(60)]
        self.assertEqual(sample(rows,21,42),sample(rows,21,42))
        self.assertEqual(len(sample(rows,21,42)),21)
        self.assertEqual(len(sample(rows,0,42)),60)
    def test_metrics(self):
        r=metrics([0,1,2],[0,2,2])
        self.assertAlmostEqual(r["accuracy"],2/3)
        self.assertEqual(r["confusion_matrix"],[[1,0,0],[0,0,1],[0,0,1]])
if __name__=="__main__":unittest.main()
