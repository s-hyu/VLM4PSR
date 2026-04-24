## PSR VLM Experiments (cropped only)

This folder provides a small, reproducible pipeline for:
- raw VLM experiments (zero-shot / few-shot)
- comparing raw vs fine-tuned VLMs (use the same runner, just point `--model` at a fine-tuned checkpoint)
- result collection + statistical analysis

### Data assumptions (this repo)
- Images: `psr_v2/cropped_images/images/*.jpg`
- Ground truth structure (derived from annotations): `data/json/cropped_images_structure_Training.json` and `data/json/cropped_images_structure_Validation.json`

If you want to (re)generate GT from COCO annotations (also supports evaluation split):
```powershell
python experiments\make_gt_from_coco.py `
  --coco psr_v2\cropped_images\annotations\annotations_base_evaluation.json `
  --out data\json\cropped_images_structure_Evaluation.json
```

Ground truth schema (per image):
```json
{"image_id":"..._crop_01","handling_units":[{"rows":4,"cols":2,"layers":6,"total_packages":48}]}
```

### 1) Evaluate an existing prediction file (quick sanity check)
Example: evaluate the sample Qwen output shipped in this repo.
```powershell
python experiments\evaluate.py `
  --gt data\json\cropped_images_structure_Validation.json `
  --pred qwen3_output\qwen_outputs.json `
  --out-dir runs\qwen_sample_eval
```

### 2) Run a HuggingFace VLM (raw or fine-tuned)
Zero-shot:
```powershell
python experiments\run_hf_vlm.py `
  --model Qwen/Qwen3-VL-2B-Instruct `
  --image-dir psr_v2\cropped_images\images `
  --gt-list data\json\cropped_images_structure_Validation.json `
  --prompt-file experiments\prompts\psr_structure_zero_shot.txt `
  --out runs\qwen3vl_zero_shot.json
```

Few-shot (K exemplars, loaded from GT + images):
```powershell
python experiments\make_shots.py `
  --gt data\json\cropped_images_structure_Training.json `
  --image-dir psr_v2\cropped_images\images `
  --k 8 `
  --seed 42 `
  --out experiments\shots\train_k8_seed42.json

python experiments\run_hf_vlm.py `
  --model Qwen/Qwen3-VL-2B-Instruct `
  --image-dir psr_v2\cropped_images\images `
  --prompt-file experiments\prompts\psr_structure_zero_shot.txt `
  --shots experiments\shots\train_k8_seed42.json `
  --out runs\qwen3vl_few_shot_k8.json
```

### 3) Evaluate + collect metrics for a run
```powershell
python experiments\evaluate.py `
  --gt data\json\cropped_images_structure_Validation.json `
  --pred runs\qwen3vl_few_shot_k8.json `
  --out-dir runs\qwen3vl_few_shot_k8_eval
```

This writes:
- `metrics.json`: summary metrics
- `per_image.csv`: per-image errors (for debugging + plots)

Metrics highlights (cropped-only):
- `structure_acc` (primary): rows/cols/layers all match GT
- `total_packages_acc`: total package count matches GT
- `count_correct_structure_wrong_rate`: count is correct but (rows,cols,layers) is wrong
- MAE: `rows_mae`, `cols_mae`, `layers_mae`, `total_packages_mae` (+ `total_packages_rel_mae`)

Example comparison figure:

![Component-wise and Structure Accuracy](../docs/images/metrics.png)

### 4) Compare two runs with paired statistics
```powershell
python experiments\compare.py `
  --a runs\qwen3vl_zero_shot_eval\per_image.csv `
  --b runs\qwen3vl_few_shot_k8_eval\per_image.csv `
  --out runs\compare_zero_vs_fewshot.json
```

This reports paired statistics for:
- `structure_match` and `count_match`: McNemar exact test + bootstrap CI for Δaccuracy
- absolute-error deltas for `total_packages` and `layers` (bootstrap CI)

### 5) Qualitative analysis (HTML)
Generate a small visual report to inspect typical failure modes (occlusion / extreme viewpoints / etc.):
```powershell
python experiments\qualitative_report.py `
  --per-image-csv runs\qwen3vl_few_shot_k8_eval\per_image.csv `
  --image-dir psr_v2\cropped_images\images `
  --out-dir runs\qwen3vl_few_shot_k8_eval\qualitative `
  --mode structure_wrong `
  --k 50 `
  --seed 0
```

### 6) One-page overall report (HTML)
Collect all `runs/**/metrics.json` into a sortable leaderboard + per-run details:
```powershell
python experiments\make_report.py --glob "runs/**/metrics.json" --out runs\report.html
```

### Single-run analysis report (HTML)
If you want a focused report for one evaluation (recommended for error analysis):
```powershell
python experiments\single_run_report.py `
  --per-image-csv runs\qwen3vl_8b_4bit_val_eval\per_image.csv `
  --metrics-json runs\qwen3vl_8b_4bit_val_eval\metrics.json `
  --image-dir psr_v2\cropped_images\images `
  --out-dir runs\qwen3vl_8b_4bit_val_eval\single_run_report `
  --k 30
```

### Notes
- This pipeline is "cropped-only": each image is treated as a single handling unit, evaluated on the first `handling_units[0]`.
- For fine-tuned models, pass the local checkpoint path to `--model` (same CLI).
