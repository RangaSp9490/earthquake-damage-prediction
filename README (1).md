# Earthquake Damage Prediction (PRCP-1015)

Machine-learning project that predicts how badly a building was damaged by the 2015 Gorkha (Nepal) earthquake from its structure, age, location and ownership, and gives seismologists and planners suggestions for reducing earthquake damage. Built as a DataMites capstone project (Civil / Disaster Risk domain).

> **Note:** earthquakes cannot be prevented or reliably predicted. This model does not predict earthquakes; it estimates which *buildings* are most vulnerable.

## Problem Statement
1. Prepare a complete data analysis report on the given data.
2. Predict the ordinal target `damage_grade`: **1** = low damage, **2** = medium damage, **3** = almost complete destruction.
3. Suggest how seismologists and planners can reduce earthquake damage to buildings.

Deliverables, all in one notebook: EDA report, models, model comparison report, report on challenges faced, and suggestions.

## Dataset
- Source: DataMites project link (`PRCP-1015-EquakeDamagePred.zip`), downloaded automatically by the notebook. This is the DrivenData "Richter's Predictor" data.
- About 260,000 buildings, 38 features plus `building_id` and the target `damage_grade`.
- Feature groups: location (`geo_level_1/2/3_id`), structure (floors, age, area, height, foundation, roof, floor types, plan, position), superstructure material flags, ownership, families, and secondary-use flags.
- Categorical values are obfuscated letters; the same letter in two columns means nothing.

## Approach
1. **EDA:** integrity checks, target distribution, numeric and categorical analysis, materials, secondary use, damage by region, Cramer's V, Spearman correlation.
2. **Split:** 70/15/15 stratified train / validation / test. Models are compared and tuned on validation; the test set is used once at the end.
3. **Feature engineering (inside a pipeline, so no leakage):** frequency of each location id, capped age plus an "unknown age" flag, number of materials, number of secondary uses, area x height, height per floor.
4. **Encoding:** one-hot + scaling for logistic regression; ordinal / native categories for tree models.
5. **Tuning:** small search over histogram gradient boosting settings, scored on validation.
6. **Metrics:** micro-F1 (the competition metric), macro-F1, recall per damage grade, ordinal MAE, and off-by-two errors.
7. **Explainability:** permutation importance.
8. **Output:** saved model, model comparison CSV, and (if `test_values.csv` is present) a prediction file in the DrivenData format.

## Models compared
Dummy baseline, Logistic Regression, Decision Tree, Random Forest, Histogram Gradient Boosting (default, tuned, and class-weighted), plus XGBoost and LightGBM if installed. KNN and kernel SVM are deliberately excluded because they are too slow to train and serve on about 180k rows.

## Results
Run the notebook and fill in this table from section 12 ("Model Comparison Report"):

| Model | Validation micro-F1 | Test micro-F1 | Test macro-F1 |
|---|---|---|---|
| _best model_ | | | |
| _majority-class baseline_ | | | |

**Recommended model:** _fill in after running_

## Repository structure
```
.
├── PRCP_1015_Earthquake_Damage_Prediction.ipynb   # full analysis (run this)
├── requirements.txt
├── README.md
├── data_quake/     # created on first run (downloaded data, git-ignored)
├── models/         # created on first run (saved model, git-ignored)
└── results/        # model_comparison.csv and submission.csv
```

## How to run
```bash
# 1. (optional) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. open the notebook
jupyter notebook PRCP_1015_Earthquake_Damage_Prediction.ipynb
```
In Jupyter choose **Kernel -> Restart & Run All**. The full run can take 10-20 minutes on a laptop; for a quick run set `MAX_ROWS = 60000` in the settings cell. If the download fails, download the ZIP from the link in the notebook and place it in `data_quake/`.

### Predicting for one building
```python
grade = predict_building({...})   # dict with the 38 feature columns
# returns 1, 2 or 3
```

## Suggestions for seismologists and planners (summary)
1. Retrofit the most vulnerable buildings first, ranked by predicted grade-3 probability.
2. Enforce and update building codes, favouring engineered reinforced concrete or confined masonry over unreinforced mud and stone.
3. Use regional results for microzonation, hazard mapping and pre-positioning relief resources.
4. Use predicted grades to prioritise post-earthquake inspection, replaced by field inspections as they arrive.
5. Keep structural records of buildings so predictions can be refreshed.
6. Add ground-motion, soil, construction-quality and retrofit data, then validate on other earthquakes and unseen regions.
7. Communicate results as risk levels, not guarantees.

Full details are in section 13 of the notebook.

## Limitations
- No soil, ground-motion or construction-quality information, which limits achievable accuracy.
- Data comes from a single earthquake; a random split may be optimistic for a different event. A geographic hold-out is recommended before real use.

## Tech stack
Python, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, joblib, Jupyter (optional: XGBoost, LightGBM).

## Author
_Your name_ | DataMites Capstone Project PRCP-1015
