# Saudi Arabia used cars

AI305 Introduction to Machine Learning, Fall 2026. This project estimates advertised prices in SAR and classifies transmission and equipment trim from historical Syarah listings. All scripts run from this folder.

## Project files

| Location | Contents |
| --- | --- |
| submission/AI305_Report.pdf | Ten-page report for review and printing |
| submission/AI305_Report.docx | Editable report with the group pledge and contribution record |
| submission/AI305_Presentation.pptx | Twelve-slide presentation with speaker notes timed to 20 minutes |
| data/UsedCarsSA_Unclean_EN.csv | Original English dataset, available in this local folder |
| data.py, explore.py | Raw data integrity checks, group assignment, descriptive statistics and associations |
| modeling.py, train.py | Preprocessing, model definitions, grids, grouped validation and model selection |
| models/ | Three fitted pipelines with preprocessing included and a manifest documenting the selection |
| results/ | Full grid-search results, summaries, splits, held-out predictions, per-class metrics, confusion matrices and warnings |
| app.py, check_api.py, examples/ | Two Flask routes, local inference checks and sample JSON payloads |
| charts.py, results/figures/ | Figures and their plotting source |
| Dockerfile, .dockerignore, requirements.txt | Files for running the application in a container |
| verify_results.py | Independent checks that saved models reproduce reported held-out scores |

## Team

| Name | Student ID |
| --- | --- |
| Taif Jamal Aljabri | 4312112 |
| Mayar Hajjar | 4312345 |
| Ayah Fayez | 4312500 |
| Jumanah Hameed | 4411018 |

Members complete and verify their own contribution statements on page 10 and sign page 1. After adding signatures or editing the Word report, export the completed version to PDF.

## Reproduce the results

The verified run uses Python 3.14 and the package versions in requirements.txt. The saved models can be used immediately with those versions. On Windows PowerShell, from the project folder:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python get_data.py
.\.venv\Scripts\python explore.py data/UsedCarsSA_Unclean_EN.csv
.\.venv\Scripts\python train.py data/UsedCarsSA_Unclean_EN.csv
.\.venv\Scripts\python charts.py
.\.venv\Scripts\python check_api.py
.\.venv\Scripts\python verify_results.py
```

To verify the supplied artifacts without retraining, run just the last two commands after setup. On macOS/Linux use python3.14 to create the environment and .venv/bin/python for subsequent commands. get_data.py verifies an existing copy or downloads the original archive from Kaggle. The raw data directory is excluded from Git by default.

## Data source and decisions

Turki Bintaleb, [Saudi Arabia Used Cars Dataset, v3](https://www.kaggle.com/datasets/turkibintalib/saudi-arabia-used-cars-dataset), released July 2021. The original English raw CSV has 8,248 records and 15 columns. The local input was retrieved as a [data-only mirror blob](https://api.github.com/repos/roufy0/Used-Car-Price-Prediction-/git/blobs/9a6582841cad5825f1c2f6f494dfd4d9c8ce452d). Original Kaggle file size 1,932,182 bytes and CRC-32 8451c468 matched. SHA-256 is 38478d5942120c23640103c71a8cca5a0ab245664f351422f30cc8e928d4c185. Preserve the CSV line endings when verifying it. The source code for this project was written specifically for the assignment.

- Count original rows before removing the 69 duplicate substantive records. The 20 full duplicates are part of that 69.
- Exclude the raw string Negotiable (2,596 rows) and literal zero (1 row) from price regression. Positive prices, including unusual low values, remain eligible. Classification retains rows with an observed label.
- Treat odometers above one million km as unknown. Retain missing features for within-fold imputation. Exclude URLs, constant condition and the negotiation flag from predictors. Price is excluded from classification inputs.
- Use the same grouped partition for every task. Make, model, year and original mileage identify a group. GroupShuffleSplit with seed 305 creates disjoint training and test groups. Drop rows missing a task label after splitting. GroupKFold or StratifiedGroupKFold supplies three validation folds.
- All imputation, encoding, rare-label grouping, scaling and model fitting occur inside a pipeline. Every estimator receives grid search. Three tasks × 18 candidate settings × 3 folds gives 162 validation fits, plus 15 winning-setting refits.
- Select the price family by validation MAE and each classifier by validation macro-F1. Test outcomes never change that rule. Weighted classifiers address class imbalance. The classification MLP reached its iteration cap for some fits. Warning counts and messages are saved per task.

## Results

| Target | Selected model | Test rows | Held-out result |
| --- | --- | ---: | --- |
| Asking price | RBF SVR | 1,120 | MAE 13,519 SAR, RMSE 28,340 SAR, R² 0.809 |
| Gear type | Random forest | 1,628 | Accuracy 0.942, macro-F1 0.874 |
| Trim | Random forest | 1,620 | Accuracy 0.593, macro-F1 0.578 |

Each *_scores.csv includes the baseline, all five trained families, the selected flag, best parameters and validation/test scores. Each *_grid.csv contains every parameter combination and individual fold scores. Rows and columns of the *_matrix.csv tables are actual and predicted labels, respectively. Indexes in split.csv and *_predictions.csv are zero-based source record numbers, excluding the header. Price correlations and grouped medians use training observations only. Pairwise adjusted mutual information in categorical_associations.csv is descriptive and chance-corrected. A blank score means the target or input has no variation among complete pairs.

## Local API evidence

Running python check_api.py uses the Flask in-process client. It loads the saved models, executes 16 checks and writes the observed payloads, status codes and responses to results/api_checks.json. The successful examples are drawn from the held-out set.

| Method and route | Request | Observed example response |
| --- | --- | --- |
| POST /predict/price | examples/Price.json | {"currency":"SAR","prediction":185111.9,"target":"Price"} |
| POST /predict/class | examples/Gear_Type.json | {"prediction":"Automatic","target":"Gear_Type"} |

Use JSON with exactly the keys in the corresponding example. Use JSON null for an unknown field. At least one field must be observed. Year is an integer, engine size is in litres and mileage is in km. The class route omits Gear_Type from the request. The price route accepts it. The classification route serves transmission because it had the higher training CV macro-F1 of the two chosen targets. The trim pipeline is also saved.

## Container commands

The Dockerfile packages the application and models. The image was built and run locally, both routes answered, and the session is saved as results/container_session.log. On PowerShell, run these commands from this folder to repeat it:

```powershell
docker build -t ai305-used-cars .
docker run --name ai305-cars -d -p 127.0.0.1:5050:5000 ai305-used-cars
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5050/predict/price -ContentType application/json -InFile examples/Price.json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5050/predict/class -ContentType application/json -InFile examples/Gear_Type.json
docker logs ai305-cars
```

The report covers both the local test-client checks and these container calls. The GitHub account, repository URL and submission upload are managed by the group.

## Sources

The data source is linked above. Method references include [scikit-learn cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [evaluation metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [Flask testing](https://flask.palletsprojects.com/en/stable/testing/) and the Fall 2026 AI305 project brief. Library documentation and the Docker reference are listed in the report. The scripts were written for this assignment.

