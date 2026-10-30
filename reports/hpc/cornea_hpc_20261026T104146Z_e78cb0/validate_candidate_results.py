#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
EXPECTED=("majority_baseline","numpy_logistic","numpy_rbf_kernel_ridge","logistic_regression","linear_svm","rbf_svm","random_forest","extra_trees","hist_gradient_boosting")
ap=argparse.ArgumentParser()
ap.add_argument("--results-root",required=True)
ap.add_argument("--output",required=True)
args=ap.parse_args()
root=Path(args.results_root)
runs=sorted((p for p in root.glob("pamr_group_pilot_*") if (p/"model_comparison.json").exists()),key=lambda p:(p/"model_comparison.json").stat().st_mtime,reverse=True)
if not runs: raise SystemExit("No pilot model_comparison.json found")
run=runs[0]
data=json.loads((run/"model_comparison.json").read_text(encoding="utf-8"))
errors=[]
models=data.get("models",{})
for name in EXPECTED:
    item=models.get(name)
    if item is None:
        errors.append(f"missing candidate: {name}")
        continue
    if item.get("errors"):
        errors.append(f"{name} outer-fold errors: {item['errors']}")
    scores=item.get("outer_fold_macro_f1_scores",[])
    if len(scores)!=5 or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in scores):
        errors.append(f"{name} expected five finite outer-fold scores; found {scores}")
    mean=item.get("outer_fold_macro_f1_mean")
    if not isinstance(mean,(int,float)) or not math.isfinite(mean):
        errors.append(f"{name} has no finite mean outer-fold macro-F1")
for name in ("metrics.json","model_comparison.csv","model_comparison.json","oof_predictions.csv","confusion_matrix.png","feature_schema.json","model_manifest.json","selected_pipeline.pkl","split_assignments.csv","training_manifest.csv"):
    if not (run/name).is_file(): errors.append(f"missing artifact: {name}")
result={"status":"passed" if not errors else "failed","run_dir":str(run.resolve()),"selected_model":data.get("selected_model"),"candidate_count":len(models),"expected_candidates":list(EXPECTED),"outer_fold_count":5,"errors":errors}
Path(args.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
raise SystemExit(0 if not errors else 20)

