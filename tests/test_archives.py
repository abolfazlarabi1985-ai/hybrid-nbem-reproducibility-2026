"""Test infrastructure packaging and path traversal protections; NOT experiment data."""
from pathlib import Path
import sys
import tempfile
import unittest
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import artifact_archives as a


class ArchiveSafety(unittest.TestCase):
    def test_unsafe_relative(self):
        for s in ['../evil.txt','/absolute/file','data/../../evil','C:/Windows/a','x\\evil']:
            with self.subTest(name=s),self.assertRaises(ValueError):a.safe_relative(s)
        self.assertEqual(a.safe_relative('results/five_seed/folds/a.json'),
                         Path('results')/'five_seed'/'folds'/'a.json')

    def test_archive_size_cap(self):
        # Test infrastructure only; these bytes are never presented as research results.
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp);old=a.REPO
            a.REPO=t
            try:
                src=[]
                for i in range(4):
                    p=t/f'payload{i}.bin'
                    p.write_bytes(os.urandom(220000))
                    src.append((p,f'data/test{i}.bin'))
                arcs=a.pack_groups(src,t/'assets'/'data','dataset_test',350000)
                self.assertGreaterEqual(len(arcs),2)
                self.assertEqual(sum(z['file_count'] for z in arcs),4)
                self.assertTrue(all(z['bytes']<=350000 for z in arcs))
                self.assertTrue(all((t/z['archive']).is_file() for z in arcs))
            finally:a.REPO=old


if __name__=='__main__':unittest.main()
