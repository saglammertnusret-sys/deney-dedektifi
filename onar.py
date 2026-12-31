"""Düz akıştaki belirli kalıplarda programı çalıştırmadan düzeltme önerir."""
import ast,re
from denetci.genis import analyze
def tree_names(t):
    return [n.id for n in t.targets[0].elts if isinstance(n,ast.Name)] if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Tuple) else []
def attrs(node):
    return {x.attr for x in ast.walk(node) if isinstance(x,ast.Attribute)}
def repair(src,pairs=None):
    pairs=analyze(src) if pairs is None else pairs
    nodes=ast.parse(src).body
    indexed={node.lineno:node for node in nodes if node.lineno==node.end_lineno}
    lines=src.splitlines()
    changes={};before={};after={}
    def insert(place,ln,*commands):
        place.setdefault(ln,[]).extend(commands)
    # Eşleşen bir eğitim ve test değişken çifti aranır.
    tr=te=a=b=label=None
    boundaries=[]
    idx={}
    for node in nodes:
        if not isinstance(node,ast.Assign):continue
        value=node.value; ns=tree_names(node)
        if isinstance(value,ast.Call) and ast.unparse(value.func).split('.')[-1]=='train_test_split':
            if len(ns)==4:tr,te,a,b=ns;boundaries.append(node.end_lineno)
            if len(ns)==2:idx[ns[0]]=ns[1]
        if 'split' in attrs(node) and len(ns)==2:idx[ns[0]]=ns[1]
        if isinstance(value,ast.Tuple) and len(ns)==2 and len(value.elts)==2:
            first,second=value.elts
            if isinstance(first,ast.Subscript) and isinstance(second,ast.Subscript) and idx.get(ast.unparse(first.slice))==ast.unparse(second.slice):
                if tr is None:tr,te=ns
                elif a is None:a,b=ns;label=ast.unparse(first.value)
                boundaries.append(node.end_lineno)
    for ln,kind in pairs:
        node=indexed.get(ln)
        if node is None:continue
        s=lines[ln-1]
        if kind=='time':
            edit=re.sub(r'(\.shift\(\s*(?:periods\s*=\s*)?)-([1-9]\d*)',r'\1\2',s)
            if edit!=s:changes[ln]=[edit]
        elif kind=='target':
            if isinstance(node,ast.Assign):
                z=node.targets[0]
                if isinstance(z,ast.Subscript) or (isinstance(z,ast.Name) and z.id in {el.id for el in ast.walk(node.value) if isinstance(el,ast.Name)}):
                    changes[ln]=[]
            elif isinstance(node,ast.Expr) and 'insert' in attrs(node):changes[ln]=[]
        elif kind=='group' and len(tree_names(node))==2 and label and 'groups' in src and 'GroupShuffleSplit' in src:
            c=node.value
            if isinstance(c,ast.Call) and len(c.args)==1:
                opts=', '.join(ast.unparse(kw) for kw in c.keywords if kw.arg in ('test_size','train_size','random_state'))
                changes[ln]=['cv = GroupShuffleSplit(n_splits=1'+(', '+opts if opts else '')+')',
                             ', '.join(tree_names(node))+' = next(cv.split('+label+', groups=groups))']
        elif kind in ('scale','impute','select','encode','text','pipeline') and tr and te and boundaries and ln<min(boundaries):
            if not isinstance(node,ast.Assign) or not isinstance(node.value,ast.Call):continue
            c=node.value
            if not isinstance(c.func,ast.Attribute) or c.func.attr!='fit_transform' or not c.args:continue
            z=ast.unparse(node.targets[0])
            if z not in {el.id for el in ast.walk(c.args[0]) if isinstance(el,ast.Name)}:continue
            op=ast.unparse(c.func.value);setup=[]
            if not isinstance(c.func.value,ast.Name):
                setup=[f'preprocess_{ln} = {op}'];op=f'preprocess_{ln}'
            if len(c.args)>1 and not a:continue
            arg=tr+(', '+a if len(c.args)>1 else '')
            steps=setup+[f'{tr} = {op}.fit_transform({arg})',f'{te} = {op}.transform({te})']
            changes[ln]=[]
            pos=max(boundaries)
            if kind=='select':
                model=next((m for m in nodes if m.lineno>pos and 'fit' in attrs(m) and isinstance(m,ast.Assign) and isinstance(m.value,ast.Call) and isinstance(m.value.func,ast.Attribute) and isinstance(m.value.func.value,ast.Call)),None)
                if model:insert(before,model.lineno,*steps);continue
            if kind=='scale':
                pos=max([pos]+[m.lineno for m in nodes if m.lineno>pos and re.search(r'\b(?:fill|imputer)\.transform\(',lines[m.lineno-1])])
            insert(after,pos,*steps)
        elif kind=='overlap' and len(tree_names(node))==2 and 'vstack' in attrs(node):
            if tree_names(node)==[tr,a] and te in s and b in s:changes[ln]=[]
        elif kind=='smote' and tr and a and boundaries and len(tree_names(node))==2:
            calls=[k for k in ast.walk(node) if isinstance(k,ast.Call) and isinstance(k.func,ast.Attribute) and k.func.attr=='fit_resample']
            if len(calls)!=1:continue
            outs=set(tree_names(node))
            consumers=[m for m in nodes if m.lineno>ln and outs.intersection(e.id for e in ast.walk(m) if isinstance(e,ast.Name))]
            if len(consumers)==1 and 'vstack' in attrs(consumers[0]):
                changes[ln]=[];changes[consumers[0].lineno]=[]
                model=next((m for m in nodes if m.lineno>consumers[0].lineno and 'fit' in attrs(m) and isinstance(m,ast.Assign) and isinstance(m.value,ast.Call) and isinstance(m.value.func,ast.Attribute) and isinstance(m.value.func.value,ast.Call)),None)
                if model:insert(before,model.lineno,f'{tr}, {a} = {ast.unparse(calls[0].func)}({tr}, {a})')
                else:changes.pop(ln);changes.pop(consumers[0].lineno)
        elif kind=='tune' and isinstance(node,ast.Assign) and 'score' in attrs(node) and 'max(' in s:
            z=ast.unparse(node.targets[0])
            if any(z in [ast.unparse(t) for t in m.targets] for m in nodes if isinstance(m,ast.Assign) and m.lineno<ln):changes[ln]=[]
    if not changes:return None
    output=[]
    for i,line in enumerate(lines,1):output+=before.get(i,[])+changes.get(i,[line])+after.get(i,[])
    result='\n'.join(output)
    try:ast.parse(result)
    except (SyntaxError,ValueError):return None
    return result if result.strip() and result!=src else None

