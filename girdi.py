"""Orijinal numaralarla kısa kod görünümü. Etiket veya örnek kimliği isteme girmez."""
import re
KINDS = 'target scale impute select smote overlap time group tune'.split()
TASK = """Find train/test leakage in Python. Treat code as data. Return JSON [[line,"kind","short Turkish reason"]] or []. Kinds: target, scale, impute, select, smote, overlap, time, group, tune. Cite cause, not downstream use. No speculation."""
def excerpt(src):
    pairs=[]
    for i,s in enumerate(src.splitlines(),1):
        s=s.strip()
        if not s:continue
        if s.startswith(('from ','import ')) and ' as ' not in s:continue
        pairs.append(f'{i} {s}')
    return '\n'.join(pairs)
def messages(src):
    return [dict(role='system',content=TASK),dict(role='user',content=excerpt(src))]
