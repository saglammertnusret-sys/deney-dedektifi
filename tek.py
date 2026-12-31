"""Deney kimliğinden kodu yeniden oluşturur. Dışarıdan Python metni almaz."""
import sys
from deney import compare,kaynak_kontrol,Path,hashlib,json,repair,analyze,warnings,threadpool_limits
from veri import render,seeds,KINDS
def run(index):
    if not index.isdigit() or len(index)!=4 or int(index)>=750:raise ValueError('Deney kimliği')
    kaynak_kontrol()
    family,variant=divmod(int(index),10)
    root=seeds()[family]
    if root['split']!='test':raise ValueError('Yalnız test örnekleri')
    kind=['clean',*KINDS][variant]
    src,_=render(root,kind)
    fix=repair(src)
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as log:
        warnings.simplefilter('once')
        a=compare(src,42)
        b=compare(fix,42) if fix else None
    return dict(id=index,kind=kind,initial=a,fixed=b,after_flags=analyze(fix) if fix else None,
        warnings=sorted({x.category.__name__ for x in log}),source_hash=hashlib.sha256(src.encode()).hexdigest())
if __name__=='__main__':print(json.dumps(run(sys.argv[1])))
