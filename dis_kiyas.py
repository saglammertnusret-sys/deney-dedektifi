"""Aynı kesitleri iki denetçi ve iki eğitimli model için karşılaştır."""
from dis_test import dataset,evaluate,write_json,OUT
from olc import get,read
from pathlib import Path
import hashlib
def main():
    _,all_cases=dataset()
    newer=get('dis_qwen')
    older=read(Path('../Deney1000/ciktilar/dis_qwen.json'))
    examples=[r for r in all_cases if r[0] in newer and r[0] in older]
    assert len(newer)==len(older)==len(examples)==484
    results={'eski':get('dis_eski'),'yeni':get('dis_yeni')}
    for name,data in [('qwen1000',older),('qwen5000',newer)]:
        for key,src,gold in examples:
            assert data[key]['sha256']==hashlib.sha256(src.encode()).hexdigest()
        results[name]={k:v['pairs'] for k,v in data.items()}
    out={k:evaluate(examples,d) for k,d in results.items()}
    for name,data in [('qwen1000',older),('qwen5000',newer)]:
        out[name]['gecersiz']=sum(bool(item.get('invalid')) for item in data.values())
    write_json(OUT/'dis_eslesmis.json',out)
    print({k:d['birlesik'] for k,d in out.items()})
if __name__=='__main__':main()

