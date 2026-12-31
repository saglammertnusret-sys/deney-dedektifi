"""Önerileri çalıştırmadan değerlendirir. Aynı satırda kullanım için gerekli ön kontroller."""
import ast, builtins
from collections import Counter
from denetci.genis import analyze

def defined(body):
    result=set()
    for st in body:
        if isinstance(st,(ast.Import,ast.ImportFrom)):
            result.update(a.asname or a.name.split('.')[0] for a in st.names)
        elif isinstance(st,(ast.FunctionDef,ast.ClassDef)):
            result.add(st.name)
        elif isinstance(st,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
            result.update(v.id for v in ast.walk(st) if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Store))
    return result

def inspect_edit(src,item):
    line=item['line']
    code=item['code']
    try:
        module=ast.parse(src)
        snippet=ast.parse(code)
        lines=src.splitlines()
        lines[line-1]=code
        joined='\n'.join(lines)
        ast.parse(joined)
    except (IndexError,ValueError,SyntaxError,RecursionError):
        return ['Önerinin söz dizimi bu konuma uygun değil.']
    problems=[]
    available=defined([s for s in module.body if s.end_lineno<line])|set(dir(builtins))
    for stmt in snippet.body:
        used={v.id for v in ast.walk(stmt) if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Load)}
        inner={v.arg for v in ast.walk(stmt) if isinstance(v,ast.arg)}
        inner.update(v.id for v in ast.walk(stmt) if isinstance(v,ast.comprehension) for v in ast.walk(v.target) if isinstance(v,ast.Name))
        missing=used-available-inner
        if missing:problems.append('Bu satırda hazır görünmeyen adlar var. '+', '.join(sorted(missing)[:5]))
        available.update(defined([stmt]))
    try:
        if any(k==item['kind'] for n,k in analyze(joined)):
            problems.append('Öneri bu satıra yazıldığında aynı risk türü yeniden işaretleniyor.')
    except (ValueError,RecursionError,SyntaxError,TypeError,AttributeError,IndexError):
        problems.append('Önerinin yeniden taraması tamamlanamadı.')
    if item['kind']=='tune' and any(isinstance(v,ast.Attribute) and v.attr=='score' for v in ast.walk(snippet)):
        problems.append('Puanın ayrı bir doğrulama kümesinden alındığını kontrol edin.')
    return list(dict.fromkeys(problems))

def main():
    from olc import OUT,get,write_json,rows
    import hashlib
    reports=get('oneriler')
    stat=get('akis')
    samples={r['id']:r['source'] for r in rows()}
    candidates={key for key,v in stat.items() if v['pairs']}
    assert set(reports)<=candidates
    details={}
    for k,v in reports.items():
        assert v['sha256']==hashlib.sha256(samples[k].encode()).hexdigest()==stat[k]['sha256']
        for item in v['suggestions']:
            assert [item['line'],item['kind']] in stat[k]['pairs']
        flags=[inspect_edit(samples[k],item) for item in v['suggestions']]
        details[k]=dict(tur=stat[k]['pairs'][0][1],gecersiz=bool(v.get('invalid')),uyarilar=flags)
    def stats(group):
        return dict(kayit=len(group),gecersiz=sum(d['gecersiz'] for d in group),
                    onerili=sum(bool(d['uyarilar']) for d in group),
                    uyari=sum(any(d['uyarilar']) for d in group),
                    ad=sum(any('hazır görünmeyen' in p for issues in d['uyarilar'] for p in issues) for d in group),
                    kalan=sum(any('aynı risk' in p for issues in d['uyarilar'] for p in issues) for d in group))
    overall=stats(list(details.values()))
    overall.update(aday=len(candidates),istek=sum(v['calls'] for v in reports.values()))
    print(overall)
    overall['turler']={k:stats([d for d in details.values() if d['tur']==k]) for k in sorted({d['tur'] for d in details.values()})}
    write_json(OUT/'oneri_inceleme.json',details)
    write_json(OUT/'oneri_ozet.json',overall)
if __name__=='__main__':main()
