"""Predicting unplanned vehicle stops."""

from datetime import datetime, timedelta
from math import exp, sin, cos, pi
from random import Random

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def simulate(n, seed):
    rng = Random(seed)
    for i in range(n):
        t = datetime(2025,1,1)+timedelta(hours=i)
        distance = round(rng.uniform(4,115),1)
        congestion = rng.random()
        junctions = rng.randrange(2,20)
        rush = t.hour in (7,8,9,16,17,18)
        logit = -4.4+.018*distance+2.4*congestion+.08*junctions+1.1*rush
        yield dict(departure=t.isoformat(),km=distance,congestion=congestion,
                   junctions=junctions,stop=int(rng.random()<1/(1+exp(-logit))))


def features(row):
    h = datetime.fromisoformat(row["departure"]).hour
    if not 0<=row["congestion"]<=1 or row["km"]<=0 or row["junctions"]<0:
        raise ValueError("Invalid trip features")
    return [row["km"],row["congestion"],row["junctions"],sin(h*pi/12),cos(h*pi/12),
            int(h in (7,8,9,16,17,18))]


def analyze(data):
    seed = data["seed"]
    rows = data["trips"] if "trips" in data else list(simulate(data["n"],seed))
    rows = sorted(rows,key=lambda r:datetime.fromisoformat(r["departure"]))
    n = len(rows)
    split = int(.8*n)
    if n < 40 or rows[split-1]["departure"] == rows[split]["departure"]:
        raise ValueError("Supply at least 40 trips and a clean chronological boundary")
    x = np.array([features(r) for r in rows])
    y = np.array([r["stop"] for r in rows])
    if not np.isfinite(x).all() or any(set(s)!={0,1} for s in (y[:split], y[split:])):
        raise ValueError("Need finite predictors and both classes in each partition")
    models = {
        "logistic":make_pipeline(StandardScaler(),LogisticRegression()),
        "decision_tree":DecisionTreeClassifier(max_depth=4,min_samples_leaf=10,random_state=seed),
        "random_forest":RandomForestClassifier(n_estimators=90,min_samples_leaf=6,random_state=seed),
        "gradient_boosting":GradientBoostingClassifier(n_estimators=65,max_depth=2,random_state=seed)}
    results = {}
    for name,estimator in models.items():
        estimator.fit(x[:split],y[:split])
        p = estimator.predict_proba(x[split:])[:,1]
        pred = p>=.5
        actual = y[split:]
        results[name]=dict(precision=round(float(precision_score(actual,pred,zero_division=0)),4),
                           recall=round(float(recall_score(actual,pred,zero_division=0)),4),
                           f1=round(float(f1_score(actual,pred,zero_division=0)),4),
                           average_precision=round(float(average_precision_score(actual,p)),4),
                           confusion=confusion_matrix(actual,pred,labels=[0,1]).tolist())
    return dict(source="provided" if "trips" in data else "synthetic",training=split,testing=n-split,
                test_start=rows[split]["departure"],prevalence=round(float(y[split:].mean()),4),models=results)

def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path(__file__).with_name("example.json"))
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        report = analyze(payload)
        output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
        else:
            print(output)
    except (ValueError, KeyError, TypeError, OSError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
