"""Kod ailesi ve dış dosya düzeyinde eşlenik tekrarlı örnekleme."""
from collections import defaultdict
from dis_test import dataset,coarse
from olc import OUT,get,rows,write_json
import numpy as np
def bootstrap(samples):
    groups=defaultdict(lambda: np.zeros((2,3),dtype=np.int64))
    for key,gold,before,after in samples:
        for i,guess in enumerate((before,after)):
            groups[key][i]+=[len(gold & guess),len(guess-gold),len(gold-guess)]
    data=np.array(list(groups.values()))
    rng=np.random.default_rng(42)
    def f1(x):
        t,p,n=np.moveaxis(x,-1,0)
        return 2*t/(2*t+p+n)
    scores=[]
    for i in range(50):
        ix=rng.integers(len(data),size=(100,len(data)))
        scores.extend(f1(data[ix].sum(axis=1)))
    scores=np.asarray(scores)
    base=f1(data.sum(axis=0))
    diff=scores[:,1]-scores[:,0]
    def bounds(x):return np.round(np.quantile(x,[.025,.975]),5).tolist()
    return dict(grup=len(data),tekrar=len(scores),eski=round(float(base[0]),5),yeni=round(float(base[1]),5),
                fark=round(float(base[1]-base[0]),5),eski_aralik=bounds(scores[:,0]),
                yeni_aralik=bounds(scores[:,1]),fark_aralik=bounds(diff))
def main():
    _,cases=dataset()
    a,b=get('dis_eski'),get('dis_yeni')
    result={'dis_akis':bootstrap((k,y,coarse(a[k]),coarse(b[k])) for k,s,y in cases)}
    if (OUT/'onceki_qwen.json').exists() and len(get('onceki_qwen'))==750:
        def lines(p):return {n for n,k in p}
        a,b=get('onceki_qwen'),get('adaptor')
        result['sentetik_qwen']=bootstrap((r['family'],lines(r['answer']),lines(a[r['id']]['pairs']),lines(b[r['id']]['pairs'])) for r in rows())
    write_json(OUT/'araliklar.json',result)
    print(result)
if __name__=='__main__':main()
