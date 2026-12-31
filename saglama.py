"""Kayıt, denetim, tekrar çalışma ve düzeltmenin aynı koda ait olduğunu kontrol et."""
import json,hashlib,sys
from pathlib import Path
from olc import OUT,read,get,write_json
from veri import generate,check
from denetci.genis import analyze
from onar import repair
from dogrulama import digest,index
def main():
    cases=generate()
    check(cases)
    assert cases==read(Path('egitim/ornekler.json'))
    logs=[json.loads(x) for x in (OUT/'deneyler.jsonl').read_text(encoding='utf8').splitlines()]
    records={r['id']:r for r in logs}
    assert len(records)==len(logs)==5000
    demo=set(map(digest,read(Path('ornekler/deneyler.json')).values()))
    checked=[]
    manifest={}
    for row in cases:
        src=row['source']
        marks=analyze(src)
        key=row['id']
        assert marks==row['answer'],key
        fixed=repair(src,marks)
        result=records[key]
        assert result['split']==row['split']
        assert result['kind']==(marks[0][1] if marks else 'clean')
        assert bool(result['fixed'])==bool(fixed)==bool(marks)
        if fixed:
            assert analyze(fixed)==result['after_flags']==[]
        if row['split']=='test':
            assert index()[digest(src)]==dict(result,duzeltme=digest(fixed) if fixed else None)
        if digest(src) in demo:
            from tek import run
            fresh=run(key)
            assert fresh['source_hash']==digest(src)
            for f in ('kind','initial','fixed','after_flags','warnings'):
                assert fresh[f]==result[f],(key,f)
            checked.append(key)
        manifest[key]=dict(kod=digest(src),duzeltme=digest(fixed) if fixed else None)
    assert len(checked)==10
    write_json(OUT/'kod_imzalari.json',manifest)
    print('Doğrulanan program',len(manifest),'Yeniden ölçülen örnekler',checked)
if __name__=='__main__':main()
