import json, time, statistics, hashlib
from pathlib import Path
from collections import Counter
from egitim.training import write_json
from denetci.genis import analyze
from denetci.onceki import analyze as old
from denetci.kod_kurallari import incele
from girdi import KINDS

OUT=Path('ciktilar')
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def get(name):return read(OUT/(name+'.json'))
def rows(split='test'):
    return [r for r in read(Path("egitim/ornekler.json")) if r['split']==split]
def record(source,pairs,seconds):
    return {'pairs':pairs,'seconds':seconds,'sha256':hashlib.sha256(source.encode()).hexdigest()}
def local():
    for name,fn in [('kural',lambda src:[[f['line'],f['kind']] for f in incele(src)]),
                    ('eski_akis',old),
                    ('akis',analyze)]:
        data={}
        for row in rows():
            src=row['source']
            start=time.perf_counter()
            data[row['id']]=record(src,fn(src),time.perf_counter()-start)
        write_json(OUT/(name+'.json'),data)

def metrics(pairs):
    seq=list(pairs)
    tp=sum(len(x&y) for x,y in seq)
    fp=sum(len(y-x) for x,y in seq)
    fn=sum(len(x-y) for x,y in seq)
    return dict(TP=tp,FP=fp,FN=fn,precision=round(tp/(tp+fp),5) if tp+fp else None,
                recall=round(tp/(tp+fn),5) if tp+fn else None,
                F1=round(2*tp/(2*tp+fp+fn),5) if 2*tp+fp+fn else None)
def evaluate(data,examples):
    gold=[]; pred=[]; times=[]; failures=0
    for r in examples:
        item=data[r['id']]
        assert item['sha256']==hashlib.sha256(r['source'].encode()).hexdigest()
        gold.append(set(map(tuple,r['answer'])))
        pred.append(set(map(tuple,item['pairs'])))
        failures+=int(bool(item.get('invalid')))
        times.append(item['seconds'])
    a,b=([set(n for n,k in s) for s in group] for group in (gold,pred))
    return dict(kod=len(a),gecersiz=failures,gercek_satir=sum(map(len,a)),
        temiz=sum(not x for x in a),temiz_alarm=sum(not x and bool(y) for x,y in zip(a,b)),
        tam_satir=sum(x==y and not data[r['id']].get('invalid') for x,y,r in zip(a,b,examples)),
        medyan_sn=round(statistics.median(times),6),satir=metrics(zip(a,b)),
        satir_ve_tur=metrics(zip(gold,pred)),
        tur={k:metrics(({n for n,c in x if k==c},{n for n,c in y if k==c}) for x,y in zip(gold,pred)) for k in KINDS})
def report():
    test=rows()
    out={}
    for name in 'kural eski_akis akis onceki_qwen temel adaptor nemotron akissiz ikinci hibrit'.split():
        if not (OUT/(name+'.json')).exists():continue
        data=get(name)
        if len(data)!=len(test):print(name,len(data),'eksik');continue
        out[name]=r=evaluate(data,test)
        print(name,r['satir'],r['gecersiz'],r['medyan_sn'])
    write_json(OUT/'sonuclar.json',out)
if __name__=='__main__':local();report()

