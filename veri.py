"""500 sınıflandırıcı örneğinden her biri için 1 referans ve 9 tek değişiklik üretir."""
import ast, json, hashlib, random
from pathlib import Path
from collections import Counter
KINDS='target scale impute select smote overlap time group tune'.split()
WHY=dict(target='Hedef girdiye katıldı.',scale='Ölçek testten öğrenildi.',impute='Doldurma testten öğrenildi.',
 select='Seçim test verisini gördü.',smote='Örnekleme test verisini kullandı.',overlap='Test kayıtları eğitime girdi.',
 time='Gelecek bilgisi kullanıldı.',group='Aynı kişi iki kümeye girebilir.',tune='Test puanıyla seçim yapıldı.')
def seeds():return json.loads(Path('egitim/kaynaklar.json').read_text(encoding='utf8'))
def render(root, kind):
    j=root['layout'];seed=root['seed'];rng=random.Random(seed)
    x,y=rng.choice([('X','y'),('design','label'),('inputs','outcome'),('features','classes'),('matrix','target')])
    tr,te,a,b=rng.choice([('train','test','u','v'),('Xtr','Xte','ytr','yte'),('fit_X','eval_X','fit_y','eval_y'),('xa','xb','ya','yb')])
    si,ti=rng.choice([('left','right'),('tr_idx','te_idx'),('idx_a','idx_b')])
    group=rng.choice(['person','patient_id','subject'])
    model=root['model'];params=root['params'].copy()
    if model in ('RandomForestClassifier','ExtraTreesClassifier','BaggingClassifier','AdaBoostClassifier','GradientBoostingClassifier'):
        params.setdefault('n_estimators',8)
    if model=='HistGradientBoostingClassifier':params.update(max_iter=8)
    if model not in ('KNeighborsClassifier','LinearDiscriminantAnalysis','BernoulliNB','GaussianNB'):params['random_state']=42
    if model in ('LinearSVC','LogisticRegression'):params['max_iter']=2000
    init=model+'('+', '.join(f'{k}={v!r}' for k,v in params.items())+')'
    scale=['StandardScaler','MinMaxScaler','RobustScaler','MaxAbsScaler'][j%4]
    imp=['mean','median','most_frequent'][(j//4)%3]
    project=['SelectKBest','PCA','SelectPercentile'][(j//12)%3]
    choose={'PCA':'PCA(n_components=3)','SelectKBest':'SelectKBest(k=3)','SelectPercentile':'SelectPercentile(percentile=70)'}[project]
    L=[];label=[]
    def put(text, risk=False):
        L.append(text)
        if risk:label.append([len(L),kind])
    put("import numpy as np")
    put("from deney_destek import visits, SMOTE")
    put("from sklearn.model_selection import GroupShuffleSplit, train_test_split")
    put("from sklearn.impute import SimpleImputer")
    put(f"from sklearn.preprocessing import {scale}")
    put("from sklearn.decomposition import PCA" if project=='PCA' else f"from sklearn.feature_selection import {project}")
    put(f"from sklearn.{root['module']} import {model}")
    put(f'df = visits({seed})')
    put(f"{y} = df['class_id'].to_numpy()")
    put(f"groups = df['{group}']")
    cols=rng.sample(['age','pulse','pressure','weight','rate','count'],rng.choice([4,5,6]))
    put(f'{x} = df[{cols!r}].copy()')
    lag=rng.choice([1,2]);lag= -lag if kind=='time' else lag
    col=rng.choice(['value','daily'])
    put(f"{x}['history'] = df.groupby('{group}')['{col}'].shift({lag}).fillna(0)",kind=='time')
    if kind=='target':
        m=(j+{'train':0,'dev':1,'test':2}[root['split']])%5
        put([f"{x}['extra'] = {y}",f"{x} = {x}.assign(extra={y})",f"{x}.insert(0, 'extra', {y})",f"{x}.loc[:, 'extra'] = {y}",f"{x}['extra'] = {y} * 2"][m],True)
    put(f'{x} = {x}.to_numpy()')
    size=rng.choice([0.2,0.25,0.3]); opts=f'test_size={size}, random_state=42'
    put(f"fill = SimpleImputer(strategy='{imp}')")
    put(f'scaler = {scale}()')
    put(f'reducer = {choose}')
    if kind=='impute':put(f'{x} = fill.fit_transform({x})',True)
    if kind=='scale':put(f'{x} = scaler.fit_transform({x})',True)
    if kind=='select':
        # Sabit sıfır doldurma istatistik öğrenmez.
        put(f'{x} = reducer.fit_transform(np.nan_to_num({x}), {y})',True)
    if kind=='smote':
        put(f'aug, cls = SMOTE(random_state=42).fit_resample(np.nan_to_num({x}), {y})',True)
    if kind=='group':
        put(f'{si}, {ti} = train_test_split(np.arange(len({y})), {opts})',True)
    else:
        put(f'cv = GroupShuffleSplit(n_splits=1, {opts})')
        put(f'{si}, {ti} = next(cv.split({x}, {y}, groups=groups))')
    put(f'{tr}, {te} = {x}[{si}], {x}[{ti}]')
    put(f'{a}, {b} = {y}[{si}], {y}[{ti}]')
    if kind=='overlap':
        put(f'{tr}, {a} = np.vstack(({tr}, {te})), np.concatenate(({a}, {b}))',True)
    if kind=='smote':put(f'{tr}, {a} = np.vstack(({tr}, aug[len({y}):])), np.concatenate(({a}, cls[len({y}):]))')
    def prep(tool,needs_y=False):
        extra=', '+a if needs_y else ''
        if rng.choice([True,False]):
            put(f'{tr} = {tool}.fit_transform({tr}{extra})')
        else:
            put(f'{tool}.fit({tr}{extra})')
            put(f'{tr} = {tool}.transform({tr})')
        put(f'{te} = {tool}.transform({te})')
    if kind!='impute':prep('fill')
    if kind!='scale':prep('scaler')
    if kind!='select':prep('reducer',True)
    put(f'clf = {init}.fit({tr}, {a})')
    if kind=='tune':
        put("from sklearn.tree import DecisionTreeClassifier")
        put(f'other = DecisionTreeClassifier(max_depth=3, random_state=42).fit({tr}, {a})')
        put(f'clf = max([clf, other], key=lambda candidate: candidate.score({te}, {b}))',True)
    put(f'accuracy = clf.score({te}, {b})')
    return '\n'.join(L),label
def generate():
    data=[]
    for i,r in enumerate(seeds()):
        for n,kind in enumerate(['clean']+KINDS):
            src,ans=render(r,kind)
            data.append(dict(id=f'{i*10+n:04}',family=f'F{i:03}',split=r['split'],source=src,answer=ans))
    random.Random(45).shuffle(data)
    return data
def check(rows):
    import collections
    labels=Counter();seen=set();families={};files={};struct={};profiles=seeds()
    for row in rows:
        src=row['source'];s=row['split'];fam=row['family'];p=profiles[int(fam[1:])]
        assert src not in seen and families.setdefault(fam,s)==s and files.setdefault(p['file'],s)==s
        seen.add(src)
        tree=ast.parse(src)
        for n in ast.walk(tree):
            if isinstance(n,ast.Name):n.id='x'
            if isinstance(n,ast.Constant) and type(n.value) in (int,float):n.value=1
        key=hashlib.sha256(ast.dump(tree).encode()).hexdigest()
        assert struct.setdefault(key,s)==s, (row['id'],fam,struct[key])
        labels[s,row['answer'][0][1] if row['answer'] else 'clean']+=1
    assert len(seen)==5000 and len(families)==500
    for k in ['clean']+KINDS:
        for s,c in [('train',350),('dev',75),('test',75)]:assert labels[s,k]==c
    print('kod, aile, kaynak dosya, normalleştirilmiş yapı',len(seen),len(families),len(files),len(struct))
if __name__=='__main__':
    rows=generate()
    check(rows)
    Path('egitim/ornekler.json').write_text(json.dumps(rows,indent=1),encoding='utf8')

