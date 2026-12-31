"""Kod çalıştırmadan bilinen veri akışlarını ve olası riskleri gösterir."""
import ast
import re
from .akis_v2 import analyze as analyze_v2

RULES={
'target':('Hedef sızıntısı','Hedefin kendisi veya bir dönüşümü girişe eklenmiş.','Hedeften üretilen sütunu girdilerden çıkarın.'),
'scale':('Ölçekleme','Ölçekleyici test verisinden de bilgi öğreniyor.','Ölçeği eğitim kümesinde öğrenip teste yalnızca transform uygulayın.'),
'impute':('Eksik değer','Eksik değerleri tamamlama adımı ayrım sınırını aşıyor.','Doldurma değerlerini yalnızca eğitim verisinden hesaplayın.'),
'select':('Özellik seçimi','Özellik seçimini test örnekleri de etkileyebilir.','Seçiciyi eğitim kümesinde veya her çapraz doğrulama katında eğitin.'),
'smote':('Yeniden örnekleme','Örnekleme eğitim ve test ayrımından önce yapılmış olabilir.','Yeniden örneklemeyi her katın eğitim bölümünde yapın.'),
'overlap':('Örtüşme','Eğitimdeki kayıtlar değerlendirmede tekrar kullanılıyor olabilir.','Kayıt kimliklerini kontrol edip birbirinden bağımsız kümeler oluşturun.'),
'time':('Gelecek bilgisi','İleri tarihteki bir değer özelliğe taşınıyor olabilir.','Tahmin anında bilinen değerlerle geçmişe dönük özellik üretin.'),
'group':('Grup ayrımı','Aynı kişiye ait birden fazla satır rastgele bölünmüş olabilir.','Kişi kimliğiyle GroupShuffleSplit veya GroupKFold kullanın.'),
'tune':('Testle seçim','Test puanı model seçimini etkiliyor olabilir.','Seçimi doğrulama kümesinde yapın, testi son değerlendirmeye ayırın.')}
PREP={'scale':{'StandardScaler','RobustScaler','MaxAbsScaler','MinMaxScaler','PowerTransformer','QuantileTransformer'},
'impute':{'KNNImputer','SimpleImputer','IterativeImputer'},
'select':{'SelectFdr','SelectFwe','SelectFpr','SelectKBest','SelectPercentile','SelectFromModel','RFE','RFECV','VarianceThreshold'},
'smote':{'SMOTE','ADASYN','BorderlineSMOTE','SVMSMOTE','RandomOverSampler','SMOTENC','RandomUnderSampler'}}
LOOKUP={v:k for k,vs in PREP.items() for v in vs}

def name(n):
    return n.id if isinstance(n,ast.Name) else n.attr if isinstance(n,ast.Attribute) else ''
def variables(node):
    return {e.id for e in ast.walk(node) if isinstance(e,ast.Name) and isinstance(e.ctx,ast.Load)}
def calls(node):
    return [n for n in ast.walk(node) if isinstance(n,ast.Call)]
def analyze(src):
    tree=ast.parse(src)
    result={(f['line'],f['kind']) for f in analyze_v2(src) if f['state']=='destek'}
    alias={}; tools={}; fits={}; lineage={}; pairs={}; roles={}; trained={}; split_input={}; test_inputs={}
    group=False
    def ids(e):
        return set().union(*(lineage.get(k,{k}) for k in variables(e)))
    def fname(e):
        return alias.get(name(e),name(e))
    def tool(e):
        return LOOKUP.get(fname(e.func)) if isinstance(e,ast.Call) else tools.get(name(e))
    def check_for_split(x,y,ln):
        for ref in ids(x):
            if isinstance(ref,tuple):
                pos,kind,*values=ref
                if kind=='future':result.add((pos,'time'))
                elif kind=='derived':
                    if set(values) & {v for v in ids(y) if isinstance(v,str)}:result.add((pos,'target'))
                else:result.add((pos,kind))
        if group:result.add((ln,'group'))
    def split_labels(outputs,ln):
        for n,role in zip(outputs,['train','test','train','test']):
            roles[n]=role;lineage[n]={n}
        if len(outputs)>=2:test_inputs[outputs[1]]=split_input[ln]
    def visit(stmt,loop=False):
        nonlocal group
        if isinstance(stmt,(ast.Import,ast.ImportFrom)):
            for a in stmt.names:alias[a.asname or a.name]=a.name
            return
        if isinstance(stmt,(ast.For,ast.While)):
            for body in stmt.body:visit(body,True)
            return
        if not isinstance(stmt,(ast.Assign,ast.Expr,ast.AnnAssign)):return
        value=stmt.value
        if value is None:return
        target=stmt.targets[0] if isinstance(stmt,ast.Assign) else getattr(stmt,'target',None)
        single=name(target);ln=stmt.lineno
        dest=[name(e) for e in target.elts] if isinstance(target,(ast.List,ast.Tuple)) else []
        if isinstance(value,ast.Name) and dest and value.id in pairs:
            split_labels(dest,pairs[value.id]);return
        if isinstance(value,ast.Name) and single:
            if value.id in tools:tools[single]=tools[value.id]
            if value.id in roles:roles[single]=roles[value.id]
        if isinstance(value,ast.Call) and fname(value.func)=='train_test_split' and len(value.args)>=2:
            x,y=value.args[:2]
            check_for_split(x,y,ln)
            split_input[ln]=name(x)
            if dest:split_labels(dest,ln)
            if single:pairs[single]=ln
            group=False
            return
        if any(isinstance(t,ast.Constant) and isinstance(t.value,str) and
               re.fullmatch(r'(patient|person|user|subject|client|customer|device|session|entity)(_?id)?',t.value.lower()) for t in ast.walk(value)):
            group=True
        roots=ids(value)
        if isinstance(target,ast.Subscript):
            key=next((v.id for v in ast.walk(target.value) if isinstance(v,ast.Name)),None)
            if key:
                roots=roots|lineage.get(key,{key})
                if isinstance(value,ast.BinOp) or any(name(c.func) in ('apply','map','astype','to_numpy','copy') for c in calls(value)):
                    roots.add((ln,'derived',*sorted(z for z in ids(value) if isinstance(z,str))))
                single=key
        for call in calls(value):
            fn=fname(call.func)
            base=call.func.value if isinstance(call.func,ast.Attribute) else None
            args=call.args
            if fn in LOOKUP and single and value is call:tools[single]=LOOKUP[fn]
            if fn=='shift':
                period=args[0] if args else next((k.value for k in call.keywords if k.arg=='periods'),None)
                if isinstance(period,ast.UnaryOp) and isinstance(period.op,ast.USub) and isinstance(period.operand,ast.Constant) and isinstance(period.operand.value,int) and period.operand.value>0:
                    roots.add((ln,'future'))
            if fn in ('concat','concatenate','vstack') and args and isinstance(args[0],(ast.Tuple,ast.List)):
                arr=args[0].elts
                axis=args[1] if len(args)>1 else next((p.value for p in call.keywords if p.arg=='axis'),None)
                if (axis is None or isinstance(axis,ast.Constant) and axis.value==0) and len(arr)>1 and len({ast.dump(z) for z in arr})<len(arr):
                    roots.add((ln,'overlap'))
            if fn=='fit_resample' and args and roles.get(name(args[0]))!='train':
                roots.add((ln,'smote'))
            if fn in ('fit','fit_transform') and args:
                kind=tool(base)
                if kind:
                    if roles.get(name(args[0]))=='test':result.add((ln,kind))
                    if roles.get(name(args[0])) not in ('train','test'):
                        fits[name(base)]=(ln,kind)
                        if fn=='fit_transform':roots.add((ln,kind))
                    else:fits.pop(name(base),None)
                elif fn=='fit':
                    key=single or name(base)
                    if key:trained[key]=(ln,name(args[0]))
            if fn=='transform' and name(base) in fits:
                roots.add(fits[name(base)])
            if fn in ('score','predict','predict_proba','evaluate') and args:
                seen=trained.get(name(base))
                if seen and seen[1] and name(args[0])==seen[1]:result.add((ln,'overlap'))
                if seen and seen[1] and test_inputs.get(name(args[0]))==seen[1]:result.add((seen[0],'overlap'))
                if fn=='score' and loop and roles.get(name(args[0]))=='test':
                    result.add((ln,'tune'))
        if single:lineage[single]=roots|{single}
        for out in dest:lineage[out]=roots|{out}
    for stmt in tree.body:visit(stmt)
    return [list(x) for x in sorted(result)]

def facts(src,pairs):
    lines=src.splitlines()
    return [dict(line=n,kind=k,quote=lines[n-1],title=RULES[k][0],why=RULES[k][1],fix=RULES[k][2]) for n,k in pairs]

