"""Araştırmacıların model çifti bazında etiketlediği kesitleri çevrimdışı değerlendir."""
import csv, json, ast, warnings, re, textwrap, collections
from arsiv import read
from olc import OUT, metrics, write_json
from denetci.genis import analyze
from denetci.onceki import analyze as old
from pathlib import Path
def dataset():
    archive={k[6:].removeprefix('GitHubCrawler-'):v for k,v in read() if k.startswith('files/')}
    with open('dis_veri/etiket.csv',encoding='utf-8-sig',newline='') as f:
        table=list(csv.DictReader(f))
    stats=collections.Counter(toplam=len(table))
    examples=[]
    for i,r in enumerate(table):
        if not r['overlap GT'] or not r['preproc GT']:
            stats['etiketsiz']+=1
            continue
        name=r['file']
        source=archive.get(name+'.py')
        mapping=archive.get(name+'-fact/_snippets/'+r['pair']+'_mapping.fact')
        if not source or not mapping:
            stats['eslesme_yok']+=1
            continue
        nums=sorted(set(int(x.split()[1]) for x in mapping.splitlines() if len(x.split())>=2))
        raw=source.splitlines()
        if not nums or min(nums)<1 or max(nums)>len(raw):
            stats['gecersiz_satir']+=1
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                module=ast.parse(source)
                bodies=[(n.lineno,n.end_lineno) for n in module.body
                        if isinstance(n,(ast.Import,ast.ImportFrom)) or any(n.lineno<=v<=n.end_lineno for v in nums)]
                text='\n'.join('\n'.join(raw[st-1:end]) for st,end in bodies)
                if not set(nums)<=set(n for st,end in bodies for n in range(st,end+1)):raise SyntaxError
                ast.parse(text)
            except (SyntaxError,ValueError):
                body=[x for j,x in enumerate(raw,1) if j in nums or re.match(r'^(?:import |from \S+ import )',x)]
                text='\n'.join(body)
                try:ast.parse(text)
                except (SyntaxError,ValueError):
                    stats['sozdizimi']+=1
                    continue
        if not text.strip():stats['bos']+=1;continue
        want={k for k,key in [('preproc','preproc GT'),('overlap','overlap GT')] if float(r[key])}
        examples.append((str(i),text,want))
    stats['incelenen']=len(examples)
    return dict(stats),examples
def coarse(pairs):
    # Araştırmacılar "pre-split oversampling" etiketini örtüşme altında tutar.
    # Doğrudan hedef sızıntısı için bu arşivde ayrı bir yanıt anahtarı yok.
    return {('overlap' if kind in {'smote','overlap'} else 'preproc') for _,kind in pairs
            if kind in {'scale','impute','select','smote','overlap','pipeline','encode','text','aggregate'}}
def evaluate(examples, decisions):
    result={'adet':len(examples)}
    for kind in ('preproc','overlap','birlesik'):
        cats={'preproc','overlap'} if kind=='birlesik' else {kind}
        result[kind]=metrics((gold&cats,coarse(decisions[key])&cats) for key,_,gold in examples)
    return result
if __name__=='__main__':
    stats,examples=dataset()
    print(stats)
    data={'kapsam':stats}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for name,fn in [('eski',old),('yeni',analyze)]:
            decisions={key:fn(text) for key,text,gold in examples}
            write_json(OUT/('dis_'+name+'.json'),decisions)
            data[name]=evaluate(examples,decisions)
            print(name,data[name])
    write_json(OUT/'dis_test.json',data)
    print('characters',sorted(len(s) for _,s,_ in examples)[-10:])
