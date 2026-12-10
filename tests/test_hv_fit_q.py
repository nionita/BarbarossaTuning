"""hv_fit.py --q-src (q per source) and --val-q (q of the validation target), on a tiny synthetic export."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import env_dlls  # noqa: E402,F401  (before numpy)
import numpy as np  # noqa: E402
from scipy.special import expit  # noqa: E402

import hv_data as hd  # noqa: E402
import hv_fit  # noqa: E402

FEN = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
KQ = 105.0


def write_export(path: Path, n: int, seed: int, shift: float) -> None:
    rng = np.random.default_rng(seed)
    f1 = rng.integers(-3, 4, n)
    f2 = rng.integers(-2, 3, n)
    dmid = rng.uniform(0.0, 0.125, n)
    dend = 0.125 - dmid
    ev = rng.normal(shift, 150, n).round()
    score = (ev + rng.normal(0, 80, n)).round()
    p = expit(ev / 150)
    u = rng.uniform(size=n)
    res = np.where(u < p * 0.8, 2, np.where(u < p * 0.8 + 0.2, 1, 0))
    with open(path, "w", newline="\n") as fo:
        fo.write("fen,score,result,eval,phase,scale,m50,dmid,dend,const,f1,f2\n")
        for i in range(n):
            fo.write(f"{FEN},{int(score[i])},{int(res[i])},{int(ev[i])},100,64,0,{dmid[i]:.6f},{dend[i]:.6f},"
                     f"0,{int(f1[i])},{int(f2[i])}\n")


class HvFitQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp(prefix="hvfitq-"))
        tr = cls.root / "train"
        va = cls.root / "val"
        tr.mkdir()
        va.mkdir()
        write_export(tr / "c300-01-filt-exp.csv", 400, 1, 40.0)
        write_export(tr / "so10-tr-01-filt-exp.csv", 400, 2, -20.0)
        write_export(va / "so10-va-01-filt-exp.csv", 300, 3, -20.0)
        write_export(va / "so10-va-02-filt-exp.csv", 300, 4, -20.0)
        for d in (tr, va):
            (d / "weights.csv").write_text("name,mid,end\nf1,10,20\nf2,-5,5\n", newline="\n")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root, ignore_errors=True)

    def run_fit(self, name: str, *extra: str) -> dict:
        out = self.root / name
        argv = ["hv_fit.py", "--train", str(self.root / "train"), "--val", str(self.root / "val"),
                "--out", str(out), "--models", "hce,hce-tuned", "--sources", "^([^-]+)-", "--kq", str(KQ),
                "--maxiter", "200", *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            self.assertEqual(hv_fit.main(), 0)
        with open(out / "results.json") as fh:
            return json.load(fh)["results"]

    @staticmethod
    def hce_loss(d: hd.Data, r: dict, src: str, q: float) -> float:
        """Loss of the fitted baseline (offset and k of the source) on d with the target of q."""
        s = r["sources"][src]
        t = (1 - q) * d.result / 2.0 + q * expit(d.score / KQ)
        return float(np.mean((t - expit((d.eval + s["c"]) / s["k"])) ** 2))

    def load(self, *names: str, sources=None) -> hd.Data:
        files = [str(self.root / n) for n in names]
        return hd.load(files, 2000, workers=1, source_re="^([^-]+)-", sources=sources)

    def test_q_src_all_zero_equals_default(self) -> None:
        a = self.run_fit("default")
        b = self.run_fit("qsrc0", "--q-src", "^c300=0", "--q-src", "^so10=0")
        for m in ("hce", "hce-tuned"):
            for k in ("train", "sel", "test", "k", "c"):
                self.assertAlmostEqual(a[m][k], b[m][k], places=12)

    def test_q_src_target(self) -> None:
        r = self.run_fit("qsrc", "--q-src", "^c300=0.5")["hce"]
        tr = self.load("train/c300-01-filt-exp.csv", "train/so10-tr-01-filt-exp.csv")
        c300 = tr.src == tr.sources.index("c300")
        q = np.where(c300, 0.5, 0.0)
        t = (1 - q) * tr.result / 2.0 + q * expit(tr.score / KQ)
        c = np.array([r["sources"][s]["c"] for s in tr.sources])[tr.src]
        k = np.array([r["sources"][s]["k"] for s in tr.sources])[tr.src]
        train = float(np.mean((t - expit((tr.eval + c) / k)) ** 2))
        self.assertAlmostEqual(r["train"], train, places=9)
        # validation (only so10) keeps the training rule there: q = 0 = the result alone
        srcs = tr.sources
        sel = self.load("val/so10-va-01-filt-exp.csv", sources=srcs)
        self.assertAlmostEqual(r["sel"], self.hce_loss(sel, r, "so10", 0.0), places=9)

    def test_q_src_first_rule_counts(self) -> None:
        r = self.run_fit("qfirst", "-q", "0.3", "--q-src", "^c300=0.5", "--q-src", "^c=0.9")["hce"]
        tr = self.load("train/c300-01-filt-exp.csv", "train/so10-tr-01-filt-exp.csv")
        q = np.where(tr.src == tr.sources.index("c300"), 0.5, 0.3)
        t = (1 - q) * tr.result / 2.0 + q * expit(tr.score / KQ)
        c = np.array([r["sources"][s]["c"] for s in tr.sources])[tr.src]
        k = np.array([r["sources"][s]["k"] for s in tr.sources])[tr.src]
        self.assertAlmostEqual(r["train"], float(np.mean((t - expit((tr.eval + c) / k)) ** 2)), places=9)

    def test_val_q(self) -> None:
        a = self.run_fit("q05", "-q", "0.5")
        b = self.run_fit("q05v0", "-q", "0.5", "--val-q", "0")
        srcs = ["c300", "so10"]
        sel = self.load("val/so10-va-01-filt-exp.csv", sources=srcs)
        test = self.load("val/so10-va-02-filt-exp.csv", sources=srcs)
        for m in ("hce", "hce-tuned"):
            self.assertAlmostEqual(a[m]["train"], b[m]["train"], places=12)   # the fit is the same
            self.assertNotAlmostEqual(a[m]["test"], b[m]["test"], places=6)
        self.assertAlmostEqual(a["hce"]["test"], self.hce_loss(test, a["hce"], "so10", 0.5), places=9)
        self.assertAlmostEqual(b["hce"]["sel"], self.hce_loss(sel, b["hce"], "so10", 0.0), places=9)
        self.assertAlmostEqual(b["hce"]["test"], self.hce_loss(test, b["hce"], "so10", 0.0), places=9)

    def test_q_src_needs_sources(self) -> None:
        argv = ["hv_fit.py", "--train", str(self.root / "train"), "--val", str(self.root / "val"),
                "--out", str(self.root / "nosrc"), "--models", "hce", "--q-src", "^c300=0.5"]
        with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                hv_fit.main()


if __name__ == "__main__":
    unittest.main()
