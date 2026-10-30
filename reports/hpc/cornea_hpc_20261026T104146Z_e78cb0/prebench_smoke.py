#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, hashlib, importlib.metadata, json, math, pickle, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from cornea_ml.models import NumpyPipeline

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project-root",required=True)
    ap.add_argument("--archive",required=True)
    ap.add_argument("--output-dir",required=True)
    args=ap.parse_args()
    root=Path(args.project_root).resolve()
    archive=Path(args.archive).resolve()
    out=Path(args.output_dir).resolve()
    images=out/"images"
    images.mkdir(parents=True,exist_ok=False)
    rows=list(csv.DictReader((root/"manifests/images.csv").open(newline="",encoding="utf-8-sig")))
    selected=[]
    with zipfile.ZipFile(archive) as z:
        members=set(z.namelist())
        for label in ("h7","hm7","m7"):
            seen=set()
            for row in rows:
                if row["marker"]!="PAMR" or row["source_group"]!=label or row["corrupt"].lower()=="true":
                    continue
                member=row["relative_path"]
                group=row.get("duplicate_group") or row["image_id"]
                if member not in members or group in seen:
                    continue
                blob=z.read(member)
                with Image.open(__import__("io").BytesIO(blob)) as im:
                    im.verify()
                seen.add(group)
                dest=images/f"{label}_{len(seen):02d}_{row['image_id']}.jpg"
                dest.write_bytes(blob)
                selected.append({"known_source_group":label,"image_id":row["image_id"],"relative_path":member,"duplicate_group":group,"smoke_path":str(dest)})
                if len(seen)==2: break
            if len(seen)<2:
                raise RuntimeError(f"Need 2 duplicate-separated smoke inputs for {label}; found {len(seen)}")
    with (out/"smoke_input_manifest.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]))
        w.writeheader(); w.writerows(selected)
    source_model=root/"runs/pamr_group_pilot_20261026T100546Z_d52fd34f/selected_pipeline.pkl"
    input_dir=images
    pred1=out/"existing_model_prediction_1.csv"
    pred2=out/"existing_model_prediction_2.csv"
    base=[sys.executable,str(root/"scripts/predict.py"),"--model",str(source_model),"--input",str(input_dir)]
    subprocess.run(base+["--output",str(pred1)],cwd=root,check=True,capture_output=True,text=True)
    subprocess.run(base+["--output",str(pred2)],cwd=root,check=True,capture_output=True,text=True)
    def read(path):
        with path.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))
    a,b=read(pred1),read(pred2)
    if len(a)!=6 or len(b)!=6: raise RuntimeError(f"Expected 6 predictions, found {len(a)} and {len(b)}")
    for one,two in zip(a,b):
        if one["predicted_label"]!=two["predicted_label"]: raise RuntimeError("Fresh-process prediction labels differ")
        pa=np.array([float(v) for k,v in one.items() if k.startswith("probability__")])
        pb=np.array([float(v) for k,v in two.items() if k.startswith("probability__")])
        if not np.isfinite(pa).all() or not np.isclose(pa.sum(),1.0,atol=1e-6): raise RuntimeError("Invalid inference probabilities")
        if not np.allclose(pa,pb,rtol=0,atol=1e-12): raise RuntimeError("Fresh-process prediction probabilities differ")
    toy_x=np.array([[0,0],[0.1,0.2],[0.2,0.1],[1,1],[1.1,0.9],[0.9,1.1],[2,0],[2.1,0.1],[1.9,-0.1],[0.05,0.1],[1.05,1.0],[2.0,0.05]],dtype=float)
    toy_y=np.array(["h7","h7","h7","hm7","hm7","hm7","m7","m7","m7","h7","hm7","m7"])
    model=NumpyPipeline("numpy_logistic",{"inverse_regularization":1.0}).fit(toy_x,toy_y)
    serial_path=out/"serialization_smoke.pkl"
    serial_path.write_bytes(pickle.dumps(model,protocol=pickle.HIGHEST_PROTOCOL))
    restored=pickle.loads(serial_path.read_bytes())
    if not np.array_equal(model.predict(toy_x),restored.predict(toy_x)): raise RuntimeError("Serialization prediction labels differ")
    if not np.allclose(model.predict_proba(toy_x),restored.predict_proba(toy_x),rtol=0,atol=1e-12): raise RuntimeError("Serialization prediction probabilities differ")
    versions={}
    for package in ("numpy","Pillow","matplotlib","PyYAML","scikit-learn","scipy","pytest","torch","transformers"):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]="not installed"
    result={"status":"passed","purpose":"pre-benchmark import, decode, serialization and prediction smoke only; not evaluation","sample_count":len(selected),"unique_duplicate_groups":len({r["duplicate_group"] for r in selected}),"known_source_groups":[r["known_source_group"] for r in selected],"existing_model_fresh_process_predictions":len(a),"fresh_process_runs":2,"probabilities_finite_and_sum_to_one":True,"fresh_process_outputs_identical":True,"numpy_model_serialization_roundtrip":"passed","torch_available":importlib.util.find_spec("torch") is not None,"versions":versions}
    (out/"prebenchmark_smoke.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    import importlib.util
    main()

