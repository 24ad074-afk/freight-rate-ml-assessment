# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## What to do

1. Train and validate your model using `data/train_test.csv`.
2. Predict every load in `data/validation.csv`. Each load has a unique `load_id`.
3. Fill the matching `predicted_rate` values in `data/validation_predictions_template.csv` and save it as `validation_predictions.csv`.
4. Predict every row in `data/december_chart_inputs.csv` by filling its `predicted_rate` column.
5. Install the scorer requirements and run:

```bash
python -m pip install -r requirements.txt
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Reproduce the submission

```bash
python -m pip install -r requirements.txt
python eda.py
python train_predict.py --benchmark
python train_predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python create_report.py
python create_pdf_report.py
```

`train_predict.py` fixes data quality issues (negative weight sign flips, noisy/missing `market_index`,
corrupted `posted_rate` outliers, missing lane coordinates, and dropping the unreliable `quote_signal`
feature), evaluates models on an out-of-time October 2025 holdout (`--benchmark`), and trains the
selected Hybrid Temporal Ridge + Residual HistGradientBoosting RPM model on all clean training rows
to write `validation_predictions.csv` and fill `data/december_chart_inputs.csv`.

## Submit

- GitHub repository containing your code, dependencies, and run instructions
- `validation_predictions.csv`
- PDF or DOCX report containing your validation, data split approach and `candidate_december.png`
- 2-3 minute Loom link
