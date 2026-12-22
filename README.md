# Predicting unplanned vehicle stops

Which trips need a larger schedule buffer? I compare four classifiers using information available at departure. The original project outlined model options. This implementation runs the comparison with simulated trips or an ordered local trip export.

Performance on 200 held-out synthetic departures at a fixed 0.5 threshold.

| Classifier | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: |
| Logistic | 0.54 | 0.37 | 0.44 | 0.50 |
| Decision Tree | 0.37 | 0.27 | 0.31 | 0.43 |
| Random Forest | 0.50 | 0.40 | 0.44 | 0.51 |
| Gradient Boosting | 0.54 | 0.37 | 0.44 | 0.49 |

## Run the example

Use Python 3.11 or 3.12 in a virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python predict.py
python predict.py example.json -o report.json
python -m unittest -v
```

[Sample input](example.json) · [Example output](result.json) · [Implementation](predict.py) · [Tests](test_predict.py)

## How it works

The included generator simulates 1,000 hourly departures. To run on your own local data, replace `n` with a `trips` list. Each row needs an ISO departure timestamp, planned `km`, a congestion forecast between 0 and 1, a count of planned `junctions` and a binary `stop` outcome. Retain `seed`. Keep the input in `local/`.

Sort by time and reserve the final fifth for evaluation. Fit the scaler only on training trips. Model features include time of day, peak hours, expected traffic, distance and junctions. The stop label stays out of all predictors. The confusion matrix is ordered as actual class by predicted class, starting at zero.

## Interpretation and limits

These scores describe the generator. In an operational study, define an unplanned stop using an agreed dwell threshold and exclude scheduled deliveries. Split by vehicle or route as well as time when testing transfer. Set the deployment threshold with a separate validation set.

Author · Cedric Singa
