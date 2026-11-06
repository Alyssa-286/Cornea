"""Stand-alone inference for the exported Nucleus bundle.

    python predict.py --input <image-or-folder> [--output predictions.csv]
Requires the packages in requirements.txt. Does not need the training repository.
"""
import argparse, csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from cornea_nucleus.nucleus.predictor import NucleusPredictor  # noqa: E402

SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="")
    a = ap.parse_args()
    src = Path(a.input)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in SUFFIXES) if src.is_dir() else [src]
    pred = NucleusPredictor(HERE)
    rows = pred.predict_images(files, [p.name for p in files])
    classes = pred.classes
    out = [{"input_file": r["input"], "predicted_class": r["predicted_class"], "confidence": round(r["confidence"], 6),
            "uncertainty": r["uncertainty"], **{f"probability_{c}": round(r["probabilities"][c], 6) for c in classes},
            "warnings": "; ".join(r["warnings"])} for r in rows]
    if a.output:
        with open(a.output, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(json.dumps({"task": pred.manifest["task"], "notice": pred.manifest["notice"], "predictions": out}, indent=1))

if __name__ == "__main__":
    main()
