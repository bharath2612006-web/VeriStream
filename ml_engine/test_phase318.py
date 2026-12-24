import http.server
import tempfile
import threading
import unittest
from functools import partial
from pathlib import Path

import phase318


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args):
        pass


class IndependentTestTests(unittest.TestCase):
    def test_selection_is_paired_and_fixed(self):
        listing = {"actors":["02__b","01__a"],
                   "DeepFakesDetection":["01_02__a__AAAAAAAA","01_03__a__BBBBBBBB"]}
        rows = phase318.select(listing)
        self.assertEqual([(r["label"],r["actor"],r["scene"]) for r in rows],[(0,"01","a"),(1,"01","a"),(0,"02","b")])
        reordered = {k:v[::-1] for k,v in listing.items()}
        self.assertEqual(rows,phase318.select(reordered))

    def test_download_is_complete_and_kept(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"src").mkdir()
            (root/"src/v.mp4").write_bytes(b"x"*3000000)
            server = http.server.ThreadingHTTPServer(("127.0.0.1",0),partial(Quiet,directory=str(root/"src")))
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/"
            target = root/"out/v.mp4"
            phase318.download(url+"v.mp4",target)
            self.assertEqual(target.stat().st_size,3000000)
            phase318.download(url+"gone.mp4",target)
            with self.assertRaises(OSError):
                phase318.download(url+"gone.mp4",root/"out/w.mp4",tries=1)
            self.assertFalse((root/"out/w.mp4").exists())

    def test_wrong_list(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/"filenames.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"file list"):
                phase318.load_listing(Path(d))

    def test_summary(self):
        rows = [dict(label=y,score=s,actor=a,scene="x",face_frames=8)
                for a in "abc" for y,s in [(1,.48),(1,.1),(0,.1),(0,.2)]]
        r = phase318.summary(rows)
        self.assertEqual((r["balanced_accuracy"],r["balanced_accuracy_95"]),(.75,[.75,.75]))
        self.assertEqual(r["by_scene"]["x"],{"flagged_real":[0,6],"caught_edits":[3,6]})

    def test_merge_needs_every_usable_clip(self):
        import csv
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            total = phase318.REAL+phase318.FAKE-1
            rows = [dict(path=str(i),label=i%2,actor=str(i%5),scene="x",score=.9 if i%2 else .1,
                         face_frames=8,sha256=str(i)) for i in range(total)]
            for i in range(0,14,2):
                rows[i]["sha256"] = rows[i+100]["sha256"]
            def write(rows):
                for s in range(3):
                    with (out/f"shard{s}.csv").open("w",newline="") as f:
                        w = csv.DictWriter(f,fieldnames=list(rows[0]))
                        w.writeheader()
                        w.writerows(rows[s::3])
            write(rows)
            result = phase318.merge(out)
            self.assertEqual((result["accuracy"],result["tn"]+result["tp"]),(1,total-7))
            write(rows[:-1])
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                phase318.merge(out)


if __name__=="__main__":
    unittest.main()
