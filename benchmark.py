"""Independent educational benchmark of the UCI credit-default dataset."""
import argparse
import io
import json
import urllib.request
import zipfile

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = 'https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip'
TARGET = 'default payment next month'
FEATURES = ['LIMIT_BAL', 'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6'] + [f'BILL_AMT{i}' for i in range(1,7)] + [f'PAY_AMT{i}' for i in range(1,7)]

def load_data(path=None):
    if path:
        return pd.read_csv(path)
    with urllib.request.urlopen(URL, timeout=60) as response:
        data = response.read(15_000_001)
    if len(data)>15_000_000:
        raise ValueError('Unexpected archive size')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [x for x in archive.infolist() if x.filename.endswith('.xls')]
        if len(members)!=1 or members[0].file_size>20_000_000:
            raise ValueError('Unexpected archive structure')
        with archive.open(members[0]) as f:
            return pd.read_excel(io.BytesIO(f.read()), header=1)

def prepare(data):
    frame=data.copy()
    frame.columns=frame.columns.astype(str).str.strip()
    frame=frame.rename(columns={'default.payment.next.month':TARGET, 'defaulter':TARGET})
    y=frame[TARGET]
    if y.isna().any() or not y.isin([0,1]).all() or y.nunique()!=2:
        raise ValueError('Expected both binary classes')
    return frame[FEATURES].apply(pd.to_numeric, errors='raise'), y.astype(int)

def evaluate(data):
    X,y=prepare(data)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=42)
    model=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
    model.fit(Xtr,ytr)
    probability=model.predict_proba(Xte)[:,1]
    return {'train':len(ytr),'test':len(yte),'roc_auc':roc_auc_score(yte,probability),'balanced_accuracy':balanced_accuracy_score(yte,probability>=.5),'brier':brier_score_loss(yte,probability)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',help='Optional approved local CSV')
    args=parser.parse_args()
    data=load_data(args.data)
    if args.data is None and len(data)!=30000:
        raise ValueError('Unexpected number of UCI observations')
    print(json.dumps(evaluate(data),indent=2))
