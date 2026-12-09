"""Offline only. Run inside a downloaded diagnostics folder: python posthoc.py 35"""
import argparse
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

def scores(y, pred, known):
    n=int(max(y.max(),pred.max())+1)
    c=np.zeros((n,n),np.int64)
    np.add.at(c,(pred,y),1)
    rows,cols=linear_sum_assignment(c.max()-c)
    mapping=np.full(n,-1); mapping[rows]=cols
    ok=(mapping[pred]==y)
    return tuple(round(100*float(v.mean()),2) for v in (ok,ok[y<known],ok[y>=known]))

def main():
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('epoch',type=int,choices=(35,100))
    args=parser.parse_args(); root=Path(__file__).resolve().parent
    with (root/'run.jsonl').open() as f: run=json.loads(next(f))
    a=np.load(root/f'test_features-{args.epoch:03}.npy',allow_pickle=False)
    with np.load(root/f'test-{args.epoch:03}.npz',allow_pickle=False) as trace:
        y=trace['rows'][:,1]; original=trace['kmeans']
    print('Official saved concat (All, Old, New)',scores(y,original,run['known_classes']))
    for name,features in [('concat replay',a),('global',a[:,:a.shape[1]//2]),('local',a[:,a.shape[1]//2:])]:
        cfg=run['args']
        # Preserve the saved input dtype and the original KMeans hyperparameters.
        labels=KMeans(n_clusters=run['n_classes'],n_init=cfg['kmeans_n_init'],max_iter=cfg['kmeans_max_iter'],
                      random_state=0).fit_predict(np.asarray(features))
        print(name,scores(y,labels,run['known_classes']))
if __name__=='__main__': main()
