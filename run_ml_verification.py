"""Execute the final notebook in a fresh kernel and assert its real-data contract."""

import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parent
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
notebook = nbformat.read(ROOT / "CreditFlow_Final.ipynb", as_version=4)
notebook.cells.append(nbformat.v4.new_code_cell(r'''
import json
import numpy as np
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix)
from common import load_task, R_FEATURES, C_FEATURES

report = {}
expected_fields = {'model','task','params','val_metrics','metrics','test_ids','predictions','scores'}
R = load_task('R')
C = load_task('C')
assert R['feature_names'] == R_FEATURES and C['feature_names'] == C_FEATURES
assert all(np.array_equal(R['ids_'+s], C['ids_'+s]) for s in ('train','val','test'))
for s, n in [('train',19200),('val',4800),('test',6000)]:
    assert len(R['ids_'+s]) == n
assert len(set(np.concatenate([R['ids_'+s] for s in ('train','val','test')]))) == 30000

for number in range(1,6):
    result = globals()[f'm{number}_result']
    model = globals()[f'm{number}_model']
    assert isinstance(result,dict) and set(result) == expected_fields, (number,result)
    task = 'R' if number in (1,2) else 'C'
    D = R if task == 'R' else C
    assert result['task'] == task
    assert np.array_equal(result['test_ids'], D['ids_test'])
    predictions = np.asarray(result['predictions'])
    assert predictions.shape == (6000,) and np.isfinite(predictions).all()
    np.testing.assert_allclose(model.predict(D['X_test']), predictions, rtol=0, atol=1e-8)
    assert model.predict(D['X_test'][:1]).shape == (1,)
    assert model.predict(D['X_test'][:3]).shape == (3,)
    for split, metrics in [('val',result['val_metrics']),('test',result['metrics'])]:
        y = D['y_'+split]
        pred = model.predict(D['X_'+split])
        if task == 'R':
            expected = {'mse':mean_squared_error(y,pred),'rmse':np.sqrt(mean_squared_error(y,pred)),
                        'mae':mean_absolute_error(y,pred),'r2':r2_score(y,pred)}
        else:
            expected = {'accuracy':accuracy_score(y,pred),
                        'precision':precision_score(y,pred,zero_division=0),
                        'recall':recall_score(y,pred,zero_division=0),
                        'f1':f1_score(y,pred,zero_division=0),
                        'confusion_matrix':confusion_matrix(y,pred,labels=[0,1])}
        assert set(metrics) == set(expected), (number,split,set(metrics))
        for key, value in expected.items():
            np.testing.assert_allclose(metrics[key],value,rtol=1e-8,atol=1e-8,
                                       err_msg=f'M{number} {split} {key}')
    if task == 'C':
        scores = np.asarray(result['scores'])
        assert scores.shape == (6000,) and np.isfinite(scores).all()
        assert np.all((scores >= 0) & (scores <= 1))
        np.testing.assert_allclose(model.predict_score(D['X_test']),scores,rtol=0,atol=1e-8)
        assert model.predict_score(D['X_test'][:1]).shape == (1,)
        assert np.array_equal(predictions,(scores >= .5).astype(int))
        assert set(np.unique(predictions)).issubset({0,1})
    else:
        assert result['scores'] is None
    report[f'm{number}'] = {
        'model':result['model'],'task':task,'params':result['params'],
        'val_metrics':{k:(v.tolist() if hasattr(v,'tolist') else float(v))
                       for k,v in result['val_metrics'].items()},
        'test_metrics':{k:(v.tolist() if hasattr(v,'tolist') else float(v))
                        for k,v in result['metrics'].items()},
        'test_rows':len(predictions),'single_row_ok':True,'ids_aligned':True,
        'score_range':None if task == 'R' else [float(scores.min()),float(scores.max())]
    }

with open('ml_verification_results.json','w',encoding='utf-8') as handle:
    json.dump(report,handle,ensure_ascii=False,indent=2)
print('ML_CONTRACT_CHECKS_PASSED', sorted(report))
'''))

def on_cell_start(cell, cell_index):
    if cell.cell_type == "code":
        print(f"Running code cell {cell_index + 1}/{len(notebook.cells)}", flush=True)

client = NotebookClient(
    notebook, kernel_name="python3", timeout=1800,
    resources={"metadata": {"path": str(ROOT)}},
    on_cell_start=on_cell_start,
)
client.execute()
print("Clean-kernel execution and contract assertions passed.", flush=True)
