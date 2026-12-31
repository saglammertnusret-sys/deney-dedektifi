"""Sabit tohumlu örnek ziyaretler. Gerçek hasta verisi içermez."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.base import BaseEstimator

def visits(seed):
    rng=np.random.default_rng(seed)
    g=np.repeat(np.arange(48),4)
    z=rng.normal(size=(48,3))[g]+rng.normal(size=(192,3))*.65
    label=(z[:,0]*.85-z[:,1]*.4+rng.normal(size=len(g))>.58).astype(int)
    data=pd.DataFrame(dict(age=50+8*z[:,0],pulse=80+5*z[:,1],pressure=120+10*z[:,2],
        weight=60+6*z[:,0]+2*z[:,1],rate=z[:,1]+z[:,2],count=rng.poisson(4,192),
        person=g,patient_id=g,subject=g,daily=z[:,2]+label,value=z[:,0]+label,class_id=label))
    for c in ['age','pulse','pressure','weight','rate','count']:
        data[c]=data[c].astype(float)
        data.loc[rng.random(len(g))<.09,c]=np.nan
    return data

class SMOTE(BaseEstimator):
    """İkili sayısal veride en yakın beş azınlık komşusu arasında doğrusal örnekleme."""
    def __init__(self,random_state=42):
        self.random_state=random_state
    def fit_resample(self,X,y):
        rng=np.random.default_rng(self.random_state)
        classes,n=np.unique(y,return_counts=True)
        if len(n)!=2 or min(n)<2:raise ValueError('İki sınıf ve birden fazla azınlık gözlemi gerekli')
        label=classes[n.argmin()]
        group=X[y==label]
        neighbors=NearestNeighbors(n_neighbors=min(len(group)-1,5)).fit(group).kneighbors(return_distance=False)
        a=rng.integers(0,len(group),size=int(n.max()-n.min()))
        b=neighbors[a,rng.integers(0,neighbors.shape[1],len(a))]
        extra=group[a]+rng.random((len(a),1))*(group[b]-group[a])
        return np.vstack([X,extra]),np.concatenate([y,np.full(len(a),label)])

