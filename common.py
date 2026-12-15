"""CreditFlow: canonical data contract and reproducible shared split."""
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'credit_card_clients.csv'
R_FEATURES = [f'PAY_{i}' for i in range(2,7)] + [f'BILL_AMT{i}' for i in range(2,7)] + [f'PAY_AMT{i}' for i in range(2,7)]
C_FEATURES = ['LIMIT_BAL','PAY_0'] + [f'PAY_{i}' for i in range(2,7)] + [f'BILL_AMT{i}' for i in range(1,7)] + [f'PAY_AMT{i}' for i in range(1,7)]
COLUMNS = ['ID','LIMIT_BAL','SEX','EDUCATION','MARRIAGE','AGE','PAY_0'] + [f'PAY_{i}' for i in range(2,7)] + [f'BILL_AMT{i}' for i in range(1,7)] + [f'PAY_AMT{i}' for i in range(1,7)] + ['default']
def canonicalize(df):
    df = df.rename(columns={'default payment next month':'default','default.payment.next.month':'default','Y':'default', **{f'X{i}':n for i,n in enumerate(COLUMNS[1:-1],1)}})
    if df.shape != (30000,25) or set(df.columns)!=set(COLUMNS):
        raise ValueError(f'Schéma UCI inattendu : {df.shape}, {list(df.columns)}')
    df = df[COLUMNS].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(df.to_numpy(dtype=float)).all() or set(df['ID'])!=set(range(1,30001)) or set(df['default'])!={0,1}:
        raise ValueError('Identifiants, données numériques ou cible invalides.')
    return df.sort_values('ID').reset_index(drop=True)
@lru_cache(maxsize=1)
def _data():
    if not DATA.exists(): raise FileNotFoundError('Dataset absent : exécuter python prepare_data.py depuis CreditFlow.')
    return canonicalize(pd.read_csv(DATA))
def load_data(): return _data().copy()
@lru_cache(maxsize=1)
def _split():
    df=_data(); ix=np.arange(len(df)); y=df['default'].to_numpy(dtype=np.int64)
    rest,test=train_test_split(ix,test_size=.2,random_state=42,stratify=y)
    train,val=train_test_split(rest,test_size=.2,random_state=42,stratify=y[rest])
    assert [len(train),len(val),len(test)]==[19200,4800,6000]
    assert len(np.unique(np.r_[train,val,test]))==30000
    return {'train':train,'val':val,'test':test}
def load_task(task):
    if task not in ('R','C'): raise ValueError('task must be R or C')
    df=_data(); features=R_FEATURES if task=='R' else C_FEATURES
    target='PAY_AMT1' if task=='R' else 'default'
    X=df[features].to_numpy(dtype=np.float64); y=df[target].to_numpy(dtype=np.float64 if task=='R' else np.int64); ids=df.ID.to_numpy(dtype=np.int64)
    result={'feature_names':list(features)}
    for name,ix in _split().items():
        result.update({'X_'+name:X[ix].copy(),'y_'+name:y[ix].copy(),'ids_'+name:ids[ix].copy()})
    return result
