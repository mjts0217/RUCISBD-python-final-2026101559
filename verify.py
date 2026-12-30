"""Independent integrity check of data, chronological splits, and saved predictions."""
from pathlib import Path
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
import fitz
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT=Path(__file__).resolve().parent
def verify():
    results=ROOT/"results"
    audit=json.loads((results/"data_audit.json").read_text())
    source=ROOT/"data/hour.csv"
    with zipfile.ZipFile(ROOT/"data/uci_original.zip") as z:
        assert z.testzip() is None
        assert z.read("hour.csv")==source.read_bytes()
    assert hashlib.sha256(source.read_bytes()).hexdigest()==audit["sha256"]
    raw=pd.read_csv(source)
    assert raw.shape==(17379,17)
    assert (raw.casual+raw.registered==raw.cnt).all()
    timestamp=pd.to_datetime(raw.dteday)+pd.to_timedelta(raw.hr,unit="h")
    assert timestamp.is_unique
    hold=raw.assign(timestamp=timestamp).sort_values("timestamp")
    hold=hold[hold.timestamp>=pd.Timestamp(audit["cutoff"])]
    predictions=pd.read_csv(results/"test_predictions.csv",parse_dates=["timestamp"])
    assert len(predictions)==audit["test_rows"]==len(hold)
    assert predictions.timestamp.tolist()==hold.timestamp.tolist()
    np.testing.assert_array_equal(predictions.actual,hold.cnt)
    metric=pd.read_csv(results/"model_metrics.csv")
    for row in metric[metric.stage=="tuned"].itertuples():
        y,p=predictions.actual,predictions[row.model]
        expected=[mean_absolute_error(y,p),np.sqrt(mean_squared_error(y,p)),r2_score(y,p)]
        np.testing.assert_allclose(expected,[row.MAE,row.RMSE,row.R2],rtol=1e-11)
    folds=pd.read_csv(results/"cv_folds.csv")
    for fold in folds.itertuples():
        assert fold.train_end<fold.validation_start<=fold.validation_end<audit["cutoff"]
        for label in ["train","validation"]:
            start=getattr(fold,label+"_start"); end=getattr(fold,label+"_end")
            counted=((timestamp.dt.normalize()>=pd.Timestamp(start)) & (timestamp.dt.normalize()<=pd.Timestamp(end))).sum()
            assert counted==getattr(fold,label+"_rows")
    grid=pd.read_csv(results/"grid_search.csv")
    np.testing.assert_allclose(grid[["fold1_rmse","fold2_rmse","fold3_rmse"]].mean(axis=1),grid.mean_cv_rmse,rtol=1e-11)
    assert len(grid)==12
    for _,g in grid.groupby("model"):
        assert g.selected.sum()==1
        assert g.loc[g.selected,"mean_cv_rmse"].iloc[0]==g.mean_cv_rmse.min()
    choice=json.loads((results/"selection.json").read_text())
    assert choice["winner_by_cv"]==grid.loc[grid.mean_cv_rmse.idxmin(),"model"]
    assert len(list((ROOT/"figures").glob("*.png")))==9
    report=ROOT/"李泽涵2026101559期末大作业.pdf"
    if report.exists():
        with fitz.open(report) as doc:
            assert 1<=len(doc)<=15
            assert all(page.get_text().strip() for page in doc)
            images={img[0] for page in doc for img in page.get_images(full=True)}
            assert len(images)==9
            text="".join(page.get_text() for page in doc)
            compact="".join(text.split())
            assert "李泽涵" in compact
            assert "2026101559" in compact
            assert "https://github.com/mjts0217/RUCISBD-python-final-2026101559" in compact
            assert "待填写" not in compact
    lines=["PASS: original archive and hour.csv SHA-256 / raw shape",
           "PASS: target identity, unique timestamps, exact holdout labels",
           "PASS: independently recomputed tuned MAE, RMSE and R2",
           "PASS: all chronological folds, row counts and CV means",
           "PASS: 12 grid candidates and CV-selected winner",
           "PASS: 9 figures; final report opens within page limit if present"]
    (results/"verification.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__=="__main__":
    verify()
