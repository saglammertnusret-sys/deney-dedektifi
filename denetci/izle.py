"""İndisle bölümleme, türetilen sütunlar ve birleşik dönüşümlerin statik analizi."""
import ast,re
from .onceki import name,variables,calls,LOOKUP

CATEGORIES={
    **LOOKUP,'PCA':'select','TruncatedSVD':'select','KernelPCA':'select',
    'OneHotEncoder':'encode','OrdinalEncoder':'encode','LabelEncoder':'encode','TargetEncoder':'encode',
    'TfidfVectorizer':'text','CountVectorizer':'text','TfidfTransformer':'text',
    'ColumnTransformer':'pipeline','Pipeline':'pipeline','make_pipeline':'pipeline','make_column_transformer':'pipeline'}
def trace(src,validation_scores=None):
    tree=ast.parse(src)
    marks=set(); relations={};names={};group_vars=set();steps={}; fitted={};role={};effects={}
    columns={};indices={};grouped=set();bundles={}
    def op(c):
        return names.get(name(c.func),name(c.func))
    def origins(node):
        return set().union(*(relations.get(v,{v}) for v in variables(node)))
    def tool(node):
        if isinstance(node,ast.Call):return CATEGORIES.get(op(node))
        return steps.get(name(node))
    def contents(z):
        return set().union(*(effects.get(v,set()) for v in variables(z)))
    def group_id(value):
        return any(isinstance(n,ast.Constant) and isinstance(n.value,str) and
                   re.fullmatch(r'(patient|person|subject|user|client|device|customer|session|entity)(_?id)?',n.value.lower()) for n in ast.walk(value))
    def inspect(x,y):
        marks.update(contents(x))
        if y is not None:
            for n,source in columns.get(name(x),{}).values():
                if name(y) in source and name(y):marks.add((n,'target'))
    def judge_train(x):
        for n,k in contents(x):
            if k in ('time','smote','overlap'):marks.add((n,k))
    def bind(node,e):
        if not isinstance(node,ast.Name):return
        target=node.id
        if isinstance(e,ast.Subscript):
            index=e.slice
            if isinstance(index,ast.Tuple):index=index.elts[0]
            if name(index) in indices:
                role[target]=indices[name(index)]
                marks.update(contents(e.value))

        if isinstance(e,ast.Name) and name(e) in role:role[target]=role[name(e)]
    for stmt in tree.body:
        if isinstance(stmt,(ast.Import,ast.ImportFrom)):
            for a in stmt.names:names[a.asname or a.name]=a.name.split('.')[-1]
            continue
        if isinstance(stmt,(ast.For,ast.While)) and validation_scores is not None:
            for c in calls(stmt):
                if op(c)=='score' and c.args and role.get(name(c.args[0]))=='validation':
                    validation_scores.add((c.lineno,'tune'))
        if not isinstance(stmt,(ast.Assign,ast.AnnAssign,ast.Expr)):continue
        expr=stmt.value
        if not expr:continue
        dst=stmt.targets[0] if isinstance(stmt,ast.Assign) else getattr(stmt,'target',None)
        dest=name(dst);n=stmt.lineno
        parts=dst.elts if isinstance(dst,(ast.Tuple,ast.List)) else []
        variables_out=[name(e) for e in parts] if parts else ([dest] if dest else [])
        if isinstance(dst,ast.Name) and isinstance(expr,ast.Subscript) and group_id(expr):group_vars.add(dest)
        if dest and tool(expr):steps[dest]=tool(expr)
        sub=contents(expr);refs=origins(expr)
        if isinstance(expr,ast.Name) and parts and expr.id in bundles:
            for key,r in zip(variables_out,bundles[expr.id]):
                role[key]=r
                effects[key]=set()
            continue
        if isinstance(expr,ast.Call) and op(expr)=='train_test_split':
            args=expr.args
            if len(args)>0:inspect(args[0],args[1] if len(args)>1 else None)
            if len(args)==1 and len(parts)==2:
                indices.update(zip(variables_out,['train','test']))
                if group_vars and not any(k.arg=='shuffle' and getattr(k.value,'value',1)==False for k in expr.keywords):
                    marks.add((n,'group'))
            right='validation' if args and role.get(name(args[0]))=='train' else 'test'
            roles=['train',right]*len(args)
            if dest and not parts:
                bundles[dest]=roles
                continue
            for var,r in zip(variables_out,roles):
                role[var]=r
                effects[var]=set()

            continue
        if len(parts)==2:
            for c in calls(expr):
                if op(c)=='split' and c.args:
                    inspect(c.args[0],c.args[1] if len(c.args)>1 else None)
                    indices.update(zip(variables_out,['train','test']))

            if isinstance(expr,(ast.Tuple,ast.List)):
                for z,e in zip(parts,expr.elts):bind(z,e)
        if isinstance(dst,ast.Name):bind(dst,expr)
        if isinstance(dst,ast.Subscript):
            root=next((v.id for v in ast.walk(dst.value) if isinstance(v,ast.Name)),None)
            if root:
                variables_out=[root]
                sub.update(effects.get(root,set()))
                col=dst.slice.elts[-1] if isinstance(dst.slice,ast.Tuple) else dst.slice
                columns.setdefault(root,{})[ast.dump(col)]=(n,refs)
        agg={'min','max','mean','std','size','count','sum','median','nunique','var','agg','aggregate'}
        groups=any(op(f)=='groupby' for f in calls(expr)) or bool(grouped & variables(expr))
        aggregate=False
        for c in calls(expr):
            fn=op(c);args=c.args
            if groups and (fn in agg or (fn=='transform' and args and getattr(args[0],'value',None) in agg)):
                if not any(op(g) in ('rolling','expanding','shift') for g in calls(c)):
                    sub.add((n,'aggregate'))
                    aggregate=True
            base=c.func.value if isinstance(c.func,ast.Attribute) else None
            if fn=='insert' and len(args)>=3:
                columns.setdefault(name(base),{})[ast.dump(args[1])]=(n,origins(args[2]))
            if fn=='assign' and dest:
                for kw in c.keywords:
                    columns.setdefault(dest,{})[ast.dump(ast.Constant(kw.arg))]=(n,origins(kw.value))
            if fn in ('get_dummies','factorize') and args:sub.add((n,'encode'))
            if fn=='shift':
                delta=args[0] if args else next((v.value for v in c.keywords if v.arg=='periods'),None)
                if isinstance(delta,ast.UnaryOp) and isinstance(delta.op,ast.USub) and getattr(delta.operand,'value',0):
                    sub.add((n,'time'))
            if fn in ('concat','vstack','concatenate','append','hstack') and args:
                roles={role.get(v) for v in variables(c)}
                if 'train' in roles and 'test' in roles and any(role.get(v)=='train' for v in variables_out):marks.add((n,'overlap'))
                if 'train' in roles:marks.update(z for z in contents(c) if z[1]=='smote')
            if fn=='fit_resample' and args and role.get(name(args[0]))!='train':
                sub.add((n,'smote'))
            if fn=='transform' and name(base) in fitted:
                if args and role.get(name(args[0])) in {'train','test'}:marks.add(fitted[name(base)])
                else:sub.add(fitted[name(base)])
            if fn in ('fit','fit_transform') and args:
                kind=tool(base);arg=args[0]
                if kind:
                    if role.get(name(arg))=='test':marks.add((n,kind))
                    if role.get(name(arg)) not in ('train','test'):
                        if name(base):fitted[name(base)]=(n,kind)
                        if fn=='fit' and dest:
                            fitted[dest]=(n,kind)
                        if fn=='fit_transform':sub.add((n,kind))
                    else:fitted.pop(name(base),None)
                if fn=='fit':
                    judge_train(arg)

            if fn in ('predict','score','predict_proba'):
                if fn=='score' and args and role.get(name(args[0]))=='test' and any(op(k) in ('min','max','sorted') for k in calls(expr)):
                    marks.add((n,'tune'))
        if dest:
            if groups and not aggregate and not any(op(f)=='shift' for f in calls(expr)):grouped.add(dest)
            else:grouped.discard(dest)
        for key in variables_out:
            if key:
                effects[key]=sub.copy()
                relations[key]=refs|{key}
    return marks
