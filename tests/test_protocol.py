import json
import tempfile
import unittest
from pathlib import Path
from peftlab.data import label_tokens, prompt_tokens
from peftlab.compare import compare

class MockTokenizer:
    def encode(self,s,add_special_tokens=False): return list(s.encode())
    def decode(self,ids,skip_special_tokens=True): return bytes(ids).decode()
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        return self.encode(messages[0]["content"]+"\nassistant:")
class ProtocolTests(unittest.TestCase):
    def test_prompt_preserves_suffix(self):
        t=MockTokenizer(); ids=prompt_tokens(t,"x"*500,400)
        self.assertLessEqual(len(ids),400); text=t.decode(ids)
        self.assertIn("A = bearish",text); self.assertTrue(text.endswith("Answer:\nassistant:"))
    def test_label_ids(self):
        self.assertEqual(label_tokens(MockTokenizer()),[65,66,67])
    def test_unmatched_runs_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            a=Path(temp)/"a"; b=Path(temp)/"b";a.mkdir();b.mkdir()
            r={"status":"completed","method":"baseline","model":"m","model_revision":"r","data":{"hash":"x"},
               "protocol":{},"device":"cpu","dtype":"float32","hardware":{},"versions":{}}
            (a/"metrics.json").write_text(json.dumps(r))
            (b/"metrics.json").write_text(json.dumps({**r,"method":"lora","data":{"hash":"y"}}))
            with self.assertRaisesRegex(ValueError,"data"): compare([a,b])
if __name__=="__main__":unittest.main()
