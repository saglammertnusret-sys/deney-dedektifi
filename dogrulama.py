"""Kontrollü denemeleri özetler. Yalnızca birebir eşleşen dosyalara ölçülmüş sonuç döndürür."""
import hashlib, json, statistics,collections
from pathlib import Path
from functools import lru_cache
from olc import get,read,rows,write_json,OUT
from onar import repair
def digest(s):return hashlib.sha256(s.strip().replace('\r\n','\n').encode()).hexdigest()
def metrics(part):
    def avg(f):return round(statistics.mean(f(r) for r in part),6)
    def n(f):return sum(bool(f(r)) for r in part)
    return dict(kod=len(part),ilk=avg(lambda r:r['initial']['accuracy']),
                son=avg(lambda r:(r['fixed'] or r['initial'])['accuracy']),
                egitim_degisti=n(lambda r:r['initial']['changed']),
                tahmin_degisti=n(lambda r:r['initial']['decision_changed']),
                etki=n(lambda r:r['initial']['changed'] or r['initial']['decision_changed']),
                ortak_kisi=n(lambda r:r['initial']['shared_groups']),
                onarilan=n(lambda r:r['fixed']),kalan=n(lambda r:r['after_flags']),
                sonraki_etki=n(lambda r:r['fixed'] and (r['fixed']['changed'] or r['fixed']['decision_changed'])),
                sonraki_ortak=n(lambda r:r['fixed'] and r['fixed']['shared_groups']),
                farkli_bolum=n(lambda r:r['fixed'] and r['initial']['split']!=r['fixed']['split']),
                uyari=n(lambda r:r['warnings']))
@lru_cache(maxsize=1)
def index():
    file=OUT/'dogrulama_kayitlari.json'
    return read(file) if file.exists() else {}
def evidence(src,fix):
    row=index().get(digest(src))
    return row if row and row['duzeltme']==(digest(fix) if fix else None) else None
def main():
    data=[json.loads(x) for x in (OUT/'deneyler.jsonl').read_text(encoding='utf8').splitlines()]
    src={r['id']:r for r in read(Path('egitim/ornekler.json'))}
    assert len(data)==5000==len({r['id'] for r in data})
    summary={}
    for s in ['train','dev','test','all']:
        part=[r for r in data if r['split']==s or s=='all']
        summary[s]={'hepsi':metrics(part)}
        for k in sorted(set(r['kind'] for r in part)):
            summary[s][k]=metrics([r for r in part if r['kind']==k])
    write_json(OUT/'deney_ozeti.json',summary)
    print(summary['test']['hepsi'],summary['all']['hepsi'])
    cases={};examples={}
    for item in data:
        if item['split']!='test':continue
        row=src[item['id']]
        source=row['source']
        fix=repair(source)
        assert bool(fix)==bool(item['fixed'])
        cases[digest(source)]=dict(item,duzeltme=digest(fix) if fix else None)
        k=item['kind']
        if k not in examples:examples[k]=source
    # Sınıf demosu için ortancaya en yakın doğruluk farkı.
    for k in examples:
        part=[r for r in data if r['split']=='test' and r['kind']==k]
        def delta(r):return r['initial']['accuracy']-(r['fixed'] or r['initial'])['accuracy']
        middle=statistics.median(map(delta,part))
        demo=min(part,key=lambda r:abs(delta(r)-middle))
        examples[k]=src[demo['id']]['source']
    write_json(OUT/'dogrulama_kayitlari.json',cases)
    write_json(Path('ornekler/deneyler.json'),examples)
if __name__=='__main__':main()

