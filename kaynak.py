"""scikit-learn testlerinden yalnız tanınan sınıflar ve güvenli sabit parametreler."""
import ast, sklearn, json, hashlib,random,shutil
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(sklearn.__file__).parent
mods=dict(linear_model=['LogisticRegression','SGDClassifier','RidgeClassifier','Perceptron'],
 tree=['DecisionTreeClassifier','ExtraTreeClassifier'],ensemble=['RandomForestClassifier','ExtraTreesClassifier','GradientBoostingClassifier','HistGradientBoostingClassifier','AdaBoostClassifier','BaggingClassifier'],
 svm=['LinearSVC','SVC'],neighbors=['KNeighborsClassifier'],naive_bayes=['GaussianNB','BernoulliNB'],discriminant_analysis=['LinearDiscriminantAnalysis'])
models={x:k for k,vs in mods.items() for x in vs}
def main():
    rng=random.Random(419)
    files=defaultdict(list)
    for p in sorted(ROOT.rglob('test*.py')):
        tree=ast.parse(p.read_text(encoding='utf8'))
        for fn in ast.walk(tree):
            if not isinstance(fn,ast.FunctionDef) or not fn.name.startswith('test'):continue
            for n in ast.walk(fn):
                if not (isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in models):continue
                name=n.func.id;params={}
                for arg in n.keywords:
                    if arg.arg not in ('C','kernel','max_depth','criterion','n_neighbors','max_features','n_estimators','alpha','class_weight','weights','splitter'):continue
                    v=getattr(arg.value,'value',None)
                    if arg.arg in ('C','alpha') and type(v) in (int,float) and 0.00001<=v<=100:params[arg.arg]=v
                    if arg.arg in ('max_depth','n_neighbors','n_estimators') and type(v)==int and 1<=v<=12:params[arg.arg]=v
                    if (arg.arg,str(v)) in [('kernel','linear'),('kernel','rbf'),('criterion','entropy'),('criterion','gini'),('weights','distance'),('splitter','random')]:params[arg.arg]=v
                f=str(p.relative_to(ROOT)).replace('\\','/')
                files[f].append(dict(file=f,function=fn.name,line=n.lineno,model=name,module=models[name],params=params))
                break
    keys=sorted(files); rng.shuffle(keys)
    print('Uygun fonksiyonlar',sum(map(len,files.values())),len(keys))
    out=[]
    for split,limit in [('test',75),('dev',75),('train',350)]:
        chosen=[]
        while len(chosen)<limit:
            key=min(keys,key=lambda f:abs(len(files[f])-min(18,limit-len(chosen))))
            keys.remove(key);vals=files[key];rng.shuffle(vals);chosen.extend(vals[:limit-len(chosen)])
        rng.shuffle(chosen)
        for i,v in enumerate(chosen):
            v.update(split=split,seed=rng.randrange(10**4,10**8),version=sklearn.__version__,layout=i)
            out.append(v)
    assert len({(v['file'],v['line']) for v in out})==500
    print(Counter(v['model'] for v in out));print(Counter(v['split'] for v in out))
    Path('egitim/kaynaklar.json').write_text(json.dumps(out,indent=1),encoding='utf8')
    shutil.copyfile(next(ROOT.parent.glob('scikit_learn*.dist-info/licenses/COPYING')),'SKLEARN-LICENSE.txt')
if __name__=='__main__':main()
