# AI/ML-Based Battery Management System for EVs

Static website + SoC model export.

## Run locally
Open `index.html`, or run `python -m http.server` and visit http://localhost:8000 (needed for model.json to load).

## Retrain the model
Download the LG 18650HG2 dataset, unzip it, then:
`pip install pandas scikit-learn matplotlib`
`python train_export.py path/to/unzipped/folder`
This recomputes SoC, trains a DNN and gradient boosting, and writes `model.json`, `results.json` and `pics/soc_pred_vs_actual.png`. Run the site through a web server (`python -m http.server`) so `model.json` can load.
The model was trained on -20 to 40 degC data, so predictions outside that range are extrapolation.

## Deploy with a public URL (free)
**GitHub Pages:** create a repo, upload these files, Settings > Pages > Deploy from branch `main` / root.
Your site: https://YOUR-USERNAME.github.io/REPO-NAME/

**Netlify:** drag this folder onto https://app.netlify.com/drop
**Vercel:** `npx vercel` in this folder.

## SoH study (NASA data)
`python soh_study.py path/to/folder_with_B0005.mat_and_B0018.mat` trains SoH models cell-to-cell and writes `results_soh.json` and `pics/soh_pred.png`.
Dataset: B. Saha and K. Goebel (2007), Battery Data Set, NASA Prognostics Data Repository, NASA Ames Research Center.

## Feature study
`python feature_study.py path/to/LG_dataset_folder` compares SoC models with and without averaged voltage/current features.
