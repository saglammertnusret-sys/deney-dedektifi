"""Önceki 150 kodda geriye dönük işlev kontrolü, bağımsız başarı ölçümü değildir."""
from olc import read, record, evaluate, write_json, OUT
from pathlib import Path
from denetci.genis import analyze
from denetci.onceki import analyze as old
import time
def main():
    test=[d for d in read(Path('../Deney1000/egitim/ornekler.json')) if d['split']=='test']
    assert len(test)==150
    out={}
    for name,fn in [('eski',old),('yeni',analyze)]:
        data={}
        for r in test:
            start=time.perf_counter()
            data[r['id']]=record(r['source'],fn(r['source']),time.perf_counter()-start)
        out[name]=evaluate(data,test)
        print(name,out[name]['satir'])
    write_json(OUT/'pilot_kontrol.json',out)
if __name__=='__main__':main()
