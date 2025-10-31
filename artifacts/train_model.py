# train_model.py (fast version)
import pandas as pd, numpy as np, json, joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

DATA_PATH = Path("Financial_inclusion_dataset.csv")
ARTIFACTS = Path("artifacts"); ARTIFACTS.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
y = df['bank_account'].astype(str).str.strip().str.lower().isin({'yes','y','1','true','t'}).astype(int)
X = df.drop(columns=['bank_account','uniqueid'])

cat = X.select_dtypes(include=['object']).columns.tolist()
num = X.select_dtypes(include=[np.number]).columns.tolist()

Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
pre = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore'), cat),
                         ('num','passthrough', num)])
pipe = Pipeline([('preprocess', pre), ('model', LogisticRegression(max_iter=500))])
pipe.fit(Xtr,ytr)
joblib.dump(pipe, ARTIFACTS/'model.joblib')

schema={'categorical':{},'numeric':num,'order':X.columns.tolist()}
for c in cat:
    schema['categorical'][c]=sorted(df[c].astype(str).str.strip().unique().tolist())[:50]
(ARTIFACTS/'feature_schema.json').write_text(json.dumps(schema, indent=2))
print('Saved artifacts in artifacts/') 
