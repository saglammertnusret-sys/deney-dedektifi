"""Yalnızca yeniden üretilmiş sentetik test kodlarında öneri kapsamını ölçer."""
import argparse, hashlib, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from olc import OUT, get, write_json
from deney_kontrol import kaynak_kontrol
from veri import generate
from duzeltme_modeli import propose

def prepare():
    kaynak_kontrol()
    temiz=0
    statik=get('akis')
    qwen=get('adaptor')
    jobs={}
    for row in generate():
        if row['split']!='test': continue
        key,src=row['id'],row['source']
        sha=hashlib.sha256(src.encode()).hexdigest()
        assert statik[key]['sha256']==qwen[key]['sha256']==sha
        ps=statik[key]['pairs']
        if not ps:
            temiz+=1
            continue
        jobs[key]=(sha,src,ps,qwen[key]['notes'])
    assert len(jobs)+temiz==750
    return jobs

def main(send=False):
    jobs=prepare()
    dest=OUT/'oneriler.json'
    output=get('oneriler') if dest.exists() else {}
    for k,v in output.items():assert v['sha256']==jobs[k][0]
    todo=[k for k in jobs if k not in output]
    print('Aday',len(jobs),'Bekleyen',len(todo),flush=True)
    if not send or not todo:return
    def query(k):
        sha,src,ps,notes=jobs[k]
        answer=propose(src,ps,notes)
        return dict(answer,sha256=sha)
    first=todo.pop(0)
    output[first]=query(first)
    if output[first].get('invalid'): raise RuntimeError('İlk yanıt doğrulanamadı')
    write_json(dest,output)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={pool.submit(query,k):k for k in todo}
        try:
            for f in as_completed(futures):
                key=futures[f]
                output[key]=f.result()
                write_json(dest,output)
                if len(output)%10==0:print(time.strftime('%H:%M:%S'),len(output),flush=True)
        finally:
            for f in futures:f.cancel()
    print('Öneri dönen',sum(bool(d['suggestions']) for d in output.values()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--gonder',action='store_true',help='Bulgu çıkan sentetik test örneklerini NVIDIA API’ye iletir')
    main(p.parse_args().gonder)

