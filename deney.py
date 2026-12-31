"""Yalnız imzaları sabit yerel üreticinin yazdığı programları ölçer. Kullanıcı girdisi kabul etmez."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import sys,ast,time,hashlib,random,json,warnings,collections
import numpy as np
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import deney_destek
from onar import repair
from denetci.genis import analyze
from veri import generate
from deney_kontrol import kaynak_kontrol
def signature(*values):
    h=hashlib.sha256()
    for x in values:
        x=np.asarray(x)
        h.update(repr(x.shape).encode());h.update(x.round(9).tobytes())
    return h.hexdigest()
def compare(program,seed):
    # Sabit kaynak kodun bağımlılıkları ve rastgelelik tohumu iki koşulda aynıdır.
    tree=ast.parse(program)
    names=[p.id for stmt in tree.body if isinstance(stmt,ast.Assign) for p in stmt.targets if isinstance(p,ast.Name)]
    x=next(v for v in names if v in ('X','features','matrix','design','inputs'))
    a,b,train,test=[n.id for t in tree.body if isinstance(t,ast.Assign) and isinstance(t.value,ast.Tuple)
                and isinstance(t.value.elts[0],ast.Subscript) and isinstance(t.targets[0],ast.Tuple)
                for n in t.targets[0].elts][:4]
    groupnode=next(n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Tuple) and isinstance(n.value,ast.Call) and ast.unparse(n.value.func) in ("next","train_test_split"))
    gi,gj=[v.id for v in groupnode.targets[0].elts]
    code=compile(tree,'<yerel-sablon>','exec')
    normal=deney_destek.visits
    def execute(holdout=None):
        def source(s):
            df=normal(s)
            if holdout is not None:
                # Yalnızca ayrılmış satırlardaki ölçüm ve sınıf değerlerini değiştir.
                columns=['age','pulse','pressure','weight','rate','count','value','daily']
                df.loc[holdout,columns]=df.loc[holdout,columns].astype(float).fillna(0)*1.5+30
                df.loc[holdout,'class_id']=1-df.loc[holdout,'class_id']
            return df
        env={}
        deney_destek.visits=source
        try:
            np.random.seed(seed);random.seed(seed)
            exec(code,env)
        finally:deney_destek.visits=normal
        return env
    base=execute()
    changed=execute(base[gj])
    if not (np.array_equal(base[gi],changed[gi]) and np.array_equal(base[gj],changed[gj])):
        raise AssertionError('Ayrım sabit kalmadı')
    def sig(e):
        return signature(e[a],e[train])
    def decision(e):
        return signature(e['clf'].predict(base[a]),e['clf'].predict(base[b]))
    overlap=len(set(np.asarray(base['groups'])[base[gi]])&set(np.asarray(base['groups'])[base[gj]]))
    return dict(accuracy=float(base['accuracy']),changed=sig(base)!=sig(changed),
                decision_changed=decision(base)!=decision(changed),shared_groups=overlap,
                split=signature(base[gi],base[gj])[:16],n_train=len(base[a]),n_test=len(base[b]))
def main():
    kaynak_kontrol()
    rows=generate()
    file=Path('ciktilar')/'deneyler.jsonl'
    out={r['id']:r for r in map(json.loads,file.read_text(encoding='utf8').splitlines())} if file.exists() else {}
    failures=[];t=time.perf_counter()
    rows.sort(key=lambda r: (0 if r['split']=='dev' else 1 if r['split']=='test' else 2,r['id']))
    with threadpool_limits(limits=1),file.open('a',encoding='utf8') as fp:
        for row in rows:
            key=row['id']
            if key in out:continue
            try:
                with warnings.catch_warnings(record=True) as alerts:
                    warnings.simplefilter('once')
                    src=row['source']
                    pred=analyze(src)
                    fixed=repair(src,pred)
                    start=compare(src,42)
                    post=compare(fixed,42) if fixed else None
                    item=dict(id=key,split=row['split'],kind=row['answer'][0][1] if row['answer'] else 'clean',initial=start,
                          fixed=post,after_flags=analyze(fixed) if fixed else None,
                          warnings=sorted({a.category.__name__ for a in alerts}))
                out[key]=item;fp.write(json.dumps(item)+'\n');fp.flush()
                if len(out)%100==0:print(len(out),round(time.perf_counter()-t,1),flush=True)
            except Exception as e:
                print('Hata',key,type(e).__name__,str(e)[:150],flush=True)
                failures.append(key)
                if len(failures)>20:raise
    if len(out)!=5000:raise RuntimeError(len(failures))
if __name__=='__main__':main()
