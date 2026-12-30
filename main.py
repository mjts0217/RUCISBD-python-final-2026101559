"""Reproducible hourly bike rental forecast experiment (UCI 275)."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SEED = 42
CATEGORICAL = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
CONTINUOUS = ["temp", "atemp", "hum", "windspeed"]
FEATURES = CATEGORICAL + CONTINUOUS
TARGET = "cnt"
REQUIRED = ["instant", "dteday", *FEATURES, "casual", "registered", TARGET]
WEATHER = {1: "Clear", 2: "Mist/cloud", 3: "Light rain/snow", 4: "Severe"}
COLORS = ["#265f73", "#d4863d", "#537b66", "#9e5d66"]
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.grid":True, "grid.alpha":.2,
                     "figure.dpi":140, "savefig.bbox":"tight"})

def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT/"figures"/f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)

def scores(y, pred):
    return {"MAE":float(mean_absolute_error(y,pred)),
            "RMSE":float(np.sqrt(mean_squared_error(y,pred))),
            "R2":float(r2_score(y,pred))}

class BikeRentalExperiment:
    """Load and validate data, perform temporal evaluation, and export all evidence."""
    def __init__(self, data_path: Path, jobs: int = 2):
        self.data_path = data_path
        self.jobs = jobs
        for p in ("figures", "results"):
            (ROOT/p).mkdir(exist_ok=True)
        self.audit = {}

    def load_data(self):
        try:
            df = pd.read_csv(self.data_path)
        except FileNotFoundError as exc:
            raise ValueError(f"Data not found: {self.data_path}. See data/README.md.") from exc
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            raise ValueError("Invalid CSV data format.") from exc
        missing_columns = set(REQUIRED) - set(df.columns)
        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
        self.audit.update(raw_rows=len(df), raw_columns=len(df.columns),
                          missing_cells=int(df[REQUIRED].isna().sum().sum()),
                          duplicate_rows=int(df.duplicated().sum()),
                          sha256=hashlib.sha256(self.data_path.read_bytes()).hexdigest())
        df = df.drop_duplicates().copy()
        # Fail loudly rather than quietly impute target or uncertain timestamps.
        if df[REQUIRED].isna().any().any():
            raise ValueError("Missing values detected; check the source before fitting.")
        for name in [c for c in REQUIRED if c != "dteday"]:
            df[name] = pd.to_numeric(df[name], errors="raise")
        df["date"] = pd.to_datetime(df["dteday"], format="%Y-%m-%d", errors="raise")
        allowed = {"season":range(1,5),"yr":range(2),"mnth":range(1,13),"hr":range(24),
                   "holiday":range(2),"weekday":range(7),"workingday":range(2),"weathersit":range(1,5)}
        for c, vals in allowed.items():
            if not df[c].isin(vals).all():
                raise ValueError(f"Out-of-range category: {c}")
        if not df[CONTINUOUS].apply(lambda s:s.between(0,1)).all().all():
            raise ValueError("Normalized weather values outside [0,1].")
        if (df[["casual","registered",TARGET]]<0).any().any() or not (
            df["casual"]+df["registered"]==df[TARGET]).all():
            raise ValueError("Invalid count or inconsistent total.")
        df["timestamp"] = df["date"] + pd.to_timedelta(df["hr"], unit="h")
        if df["timestamp"].duplicated().any():
            raise ValueError("Duplicate timestamps are ambiguous.")
        df = df.sort_values("timestamp").reset_index(drop=True)
        expected = int((df.timestamp.max()-df.timestamp.min()).total_seconds()/3600)+1
        self.audit.update(clean_rows=len(df), expected_hours=expected,
                          unobserved_hours=expected-len(df), start=str(df.timestamp.min()),
                          end=str(df.timestamp.max()), target_identity_verified=True)
        self.df = df
        return df

    def split_data(self):
        dates = self.df.date.drop_duplicates().sort_values().to_numpy()
        cutoff = pd.Timestamp(dates[int(len(dates)*.8)])
        self.train = self.df[self.df.date < cutoff].reset_index(drop=True)
        self.test = self.df[self.df.date >= cutoff].reset_index(drop=True)
        assert self.train.timestamp.max() < self.test.timestamp.min()
        assert not {"casual","registered","cnt","instant","dteday","date","timestamp"} & set(FEATURES)
        self.audit.update(cutoff=str(cutoff.date()), train_rows=len(self.train),
                          test_rows=len(self.test), train_start=str(self.train.timestamp.min()),
                          train_end=str(self.train.timestamp.max()), test_start=str(self.test.timestamp.min()),
                          test_end=str(self.test.timestamp.max()), feature_count=len(FEATURES))
        # Split by complete calendar dates instead of allowing one day in both sets.
        train_dates = self.train.date.drop_duplicates().to_numpy()
        cv = []
        folds = []
        for i,(a,b) in enumerate(TimeSeriesSplit(n_splits=3).split(train_dates), 1):
            tr=np.flatnonzero(self.train.date.isin(train_dates[a]).to_numpy())
            va=np.flatnonzero(self.train.date.isin(train_dates[b]).to_numpy())
            assert self.train.date.iloc[tr].max() < self.train.date.iloc[va].min()
            cv.append((tr,va))
            folds.append({"fold":i,"train_start":str(self.train.date.iloc[tr].min().date()),
              "train_end":str(self.train.date.iloc[tr].max().date()),"train_rows":len(tr),
              "validation_start":str(self.train.date.iloc[va].min().date()),
              "validation_end":str(self.train.date.iloc[va].max().date()),"validation_rows":len(va)})
        self.cv = cv
        pd.DataFrame(folds).to_csv(ROOT/"results/cv_folds.csv",index=False)
        (ROOT/"results/data_audit.json").write_text(json.dumps(self.audit,indent=2),encoding="utf-8")

    def explore(self):
        # Primary EDA is on training data only, before any model/hyperparameter selection.
        d=self.train
        d[[TARGET,*CONTINUOUS]].describe().to_csv(ROOT/"results/train_summary.csv")
        hourly=d.groupby(["workingday","hr"])[TARGET].mean().unstack(0)
        hourly.columns=["Non-working day","Working day"]
        hourly.to_csv(ROOT/"results/hourly_means.csv")
        fig,ax=plt.subplots(figsize=(8,3.1))
        for i,c in enumerate(hourly):
            ax.plot(hourly.index,hourly[c],marker="o",markersize=3,lw=2.2,label=c,color=COLORS[i])
        ax.set(xlabel="Hour of day",ylabel="Mean rentals/hour",xticks=range(0,24,2),title="Hourly demand profiles | training period")
        ax.legend(frameon=False); save_figure(fig,"01_hourly")
        weather=d.groupby("weathersit")[TARGET].agg(["mean","median","count"])
        weather["label"]=weather.index.map(WEATHER)
        weather.to_csv(ROOT/"results/weather_summary.csv")
        fig,ax=plt.subplots(figsize=(8,3.1))
        bars=ax.bar(weather.label,weather["mean"],color=COLORS[:len(weather)])
        ax.bar_label(bars,labels=[f"{m:.0f} (n={n:,})" for m,n in zip(weather["mean"],weather["count"])],padding=4,fontsize=9)
        ax.set(ylabel="Mean rentals/hour",title="Demand by weather | training period",ylim=(0,weather["mean"].max()*1.23))
        save_figure(fig,"02_weather")
        d=d.copy()
        d["temp_bin"]=pd.cut(d.temp,bins=np.linspace(0,1,11),include_lowest=True)
        temp=d.groupby("temp_bin",observed=True)[TARGET].agg(["mean","count"])
        temp.to_csv(ROOT/"results/temp_summary.csv")
        fig,ax=plt.subplots(figsize=(8,3.1))
        ax.plot([v.mid for v in temp.index],temp["mean"],marker="o",color=COLORS[0],lw=2)
        ax.set(xlabel="Normalized air temperature (bin midpoint)",ylabel="Mean rentals/hour",title="Demand and temperature | training period")
        save_figure(fig,"03_temperature")
        corr=d[[TARGET,*CONTINUOUS]].corr()
        corr.to_csv(ROOT/"results/train_correlations.csv")
        daily=d.groupby("date")[TARGET].sum()
        rolling=daily.rolling(7,min_periods=1).mean()
        fig,ax=plt.subplots(figsize=(8,3.1)); ax.plot(daily.index,daily,color="#a4bec5",lw=.8,label="Daily total (observed hours)")
        ax.plot(rolling.index,rolling,color=COLORS[0],lw=2,label="7-day moving average")
        ax.set(ylabel="Rentals/day",title="Daily rental trend | training period")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(frameon=False,fontsize=9); save_figure(fig,"04_trend")
        fig,ax=plt.subplots(figsize=(8,3.1)); ax.hist(d[TARGET],bins=35,color=COLORS[0],edgecolor="white")
        ax.set(xlabel="Hourly rental count",ylabel="Observed hours",title="Target distribution | training period")
        save_figure(fig,"05_distribution")

    def model_specs(self):
        ridge=Pipeline([("prep",ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),CATEGORICAL),
             ("num",StandardScaler(),CONTINUOUS)])),("model",Ridge(alpha=1.0,solver="lsqr"))])
        rf=RandomForestRegressor(n_estimators=100,max_depth=None,min_samples_leaf=1,
                                 max_features=1.0,random_state=SEED,n_jobs=1)
        gb=HistGradientBoostingRegressor(max_iter=100,learning_rate=.1,max_leaf_nodes=31,
             min_samples_leaf=20,l2_regularization=0,early_stopping=False,random_state=SEED,
             categorical_features=None)
        # Include each baseline in the search space. Small, traceable grid.
        return [
            ("Ridge",ridge,{"model__alpha":[.1,1,10,100]}),
            ("Random Forest",rf,{"max_depth":[None,12],"min_samples_leaf":[1,4]}),
            ("HistGradientBoosting",gb,{"max_iter":[100,200],"max_leaf_nodes":[15,31]})
        ]

    def fit_and_evaluate(self):
        x,y=self.train[FEATURES],self.train[TARGET]
        xt,yt=self.test[FEATURES],self.test[TARGET]
        rows=[]; tuning=[]; fitted={}; predictions={"timestamp":self.test.timestamp,"actual":yt}
        # Constant baseline (not tuned); then compare same three algorithms before and after tuning.
        # Complete all model selection using training data only before touching test labels.
        searches=[]
        for name,estimator,grid in self.model_specs():
            print(f"Training {name} (3 chronological folds)...",flush=True)
            search=GridSearchCV(estimator,grid,cv=self.cv,scoring="neg_root_mean_squared_error",
                               n_jobs=self.jobs,refit=True,error_score="raise",return_train_score=False)
            search.fit(x,y)
            base_params={k:estimator.get_params()[k] for k in grid}
            base_idx=next(i for i,params in enumerate(search.cv_results_["params"]) if params==base_params)
            for i,params in enumerate(search.cv_results_["params"]):
                tuning.append({"model":name,"params":json.dumps(params,sort_keys=True),
                   "fold1_rmse":-search.cv_results_["split0_test_score"][i],
                   "fold2_rmse":-search.cv_results_["split1_test_score"][i],
                   "fold3_rmse":-search.cv_results_["split2_test_score"][i],
                   "mean_cv_rmse":-search.cv_results_["mean_test_score"][i],
                   "sd_cv_rmse":search.cv_results_["std_test_score"][i],
                   "baseline":i==base_idx,"selected":i==search.best_index_})
            estimator.fit(x,y)
            searches.append((name, estimator, search, base_idx))
        winner=min(searches,key=lambda item:-item[2].best_score_)[0]
        # Holdout evaluation only after hyperparameter and winner selection.
        p=np.repeat(y.mean(),len(yt))
        rows.append({"model":"Train mean","stage":"baseline","cv_rmse":np.nan,**scores(yt,p)})
        for name,estimator,search,base_idx in searches:
            for stage,model,cv_rmse in [("baseline",estimator,-search.cv_results_["mean_test_score"][base_idx]),
                                ("tuned",search.best_estimator_,-search.best_score_)]:
                pred=model.predict(xt)
                rows.append({"model":name,"stage":stage,"cv_rmse":cv_rmse,**scores(yt,pred)})
                if stage=="tuned":
                    predictions[name]=pred
                    fitted[name]=model
        pd.DataFrame(rows).to_csv(ROOT/"results/model_metrics.csv",index=False)
        pd.DataFrame(tuning).to_csv(ROOT/"results/grid_search.csv",index=False)
        pred_df=pd.DataFrame(predictions)
        pred_df.to_csv(ROOT/"results/test_predictions.csv",index=False)
        (ROOT/"results/selection.json").write_text(json.dumps({"winner_by_cv":winner,
             "best_parameters":{n:s.best_params_ for n,_,s,_ in searches}},indent=2),encoding="utf-8")
        self.metrics=pd.DataFrame(rows); self.predictions=pred_df; self.winner=winner
        self.best_model=fitted[winner]
        print(self.metrics.to_string(index=False),flush=True)

    def diagnose(self):
        m=self.metrics[self.metrics.stage=="tuned"]
        fig,ax=plt.subplots(figsize=(8,3.0))
        pos=np.arange(len(m)); ax.bar(pos-.18,m.MAE,width=.36,label="MAE",color=COLORS[0])
        ax.bar(pos+.18,m.RMSE,width=.36,label="RMSE",color=COLORS[1])
        ax.set(xticks=pos,xticklabels=["Ridge","Random Forest","Hist. Gradient Boosting"],
               ylabel="Rentals/hour",title="Holdout error | tuned models")
        ax.legend(frameon=False); save_figure(fig,"06_metrics")
        p=self.predictions; week=p[p.timestamp<p.timestamp.min()+pd.Timedelta(days=7)]
        fig,ax=plt.subplots(figsize=(8,3.1))
        ax.plot(week.timestamp,week.actual,lw=1.8,color="#283842",label="Actual")
        ax.plot(week.timestamp,week[self.winner],lw=1.4,color=COLORS[1],label=self.winner)
        ax.set(ylabel="Rentals/hour",title="First seven holdout days | actual vs prediction")
        ax.legend(frameon=False,fontsize=9); fig.autofmt_xdate(); save_figure(fig,"07_predictions")
        diag=self.test[["hr","workingday","weathersit",TARGET]].copy()
        diag["predicted"]=p[self.winner]
        diag["absolute_error"]=(diag[TARGET]-diag.predicted).abs()
        diag["signed_error"]=diag.predicted-diag[TARGET]
        h=diag.groupby("hr").agg(MAE=("absolute_error","mean"),bias=("signed_error","mean"),n=(TARGET,"size"))
        h.to_csv(ROOT/"results/hourly_errors.csv")
        diag.groupby("weathersit").agg(MAE=("absolute_error","mean"),bias=("signed_error","mean"),n=(TARGET,"size")).to_csv(ROOT/"results/weather_errors.csv")
        fig,ax=plt.subplots(figsize=(8,3)); ax.bar(h.index,h.MAE,color=COLORS[0]); ax.set(xlabel="Hour",ylabel="MAE (rentals/hour)",xticks=range(0,24,2),title="Holdout errors by hour | CV-selected model"); save_figure(fig,"08_hourly_error")
        perm=permutation_importance(self.best_model,self.test[FEATURES],self.test[TARGET],
                 scoring="neg_root_mean_squared_error",n_repeats=5,random_state=SEED,n_jobs=self.jobs)
        imp=pd.DataFrame({"feature":FEATURES,"increase_RMSE":perm.importances_mean,"sd":perm.importances_std}).sort_values("increase_RMSE",ascending=False)
        imp.to_csv(ROOT/"results/permutation_importance.csv",index=False)
        fig,ax=plt.subplots(figsize=(8,3.6)); plot=imp.iloc[::-1]
        ax.barh(plot.feature,plot.increase_RMSE,xerr=plot.sd,color=COLORS[2],alpha=.9)
        ax.set(xlabel="Increase in holdout RMSE after permutation",title="Permutation importance | CV-selected model")
        save_figure(fig,"09_importance")

    def run(self):
        start=time.perf_counter()
        self.load_data(); self.split_data(); self.explore(); self.fit_and_evaluate(); self.diagnose()
        print(f"Completed in {time.perf_counter()-start:.1f} s. See figures/ and results/.",flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data/hour.csv")
    parser.add_argument("--jobs",type=int,default=2,help="Parallel CV/permutation workers; use 1 on low-memory PCs.")
    args=parser.parse_args()
    try:
        BikeRentalExperiment(args.data,args.jobs).run()
    except (ValueError,OSError) as exc:
        print(f"Experiment failed: {exc}",file=sys.stderr)
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
