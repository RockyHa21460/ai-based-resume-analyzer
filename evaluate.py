"""Command-line evaluation: precision/recall of skill extraction + requirement-status accuracy
on the small manually labelled set in samples/labels.json.  Usage: python evaluate.py [--no-sbert]"""
import json
import sys
from pathlib import Path

from analyzer import Embedder, SkillExtractor, evaluate_samples

SAMPLES = Path(__file__).parent / "samples"


def load_samples(directory: Path = SAMPLES):
    out = []
    for item in json.loads((directory / "labels.json").read_text(encoding="utf-8")):
        item = dict(item)
        item["resume"] = (directory / item.pop("resume_file")).read_text(encoding="utf-8")
        item["jd"] = (directory / item.pop("jd_file")).read_text(encoding="utf-8")
        out.append(item)
    return out


if __name__ == "__main__":
    emb = Embedder(use_transformer="--no-sbert" not in sys.argv)
    hi, lo = (0.55, 0.35) if emb.backend == "sbert" else (0.33, 0.17)
    res = evaluate_samples(load_samples(), SkillExtractor(), emb, hi, lo)
    print(f"backend={emb.backend}  precision={res['precision']}  recall={res['recall']}  "
          f"f1={res['f1']}  status_accuracy={res['status_accuracy']}")
    for r in res["rows"]:
        print(r)
