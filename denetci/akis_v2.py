"""Kullanıcı kodunu çalıştırmadan, düz akışta bilinen sklearn/NumPy işlemlerini izle."""
import ast
from dataclasses import dataclass, field


@dataclass(eq=False)
class Value:
    # Nesne kimliği atama takma adlarını korur; yeniden atama yeni değer oluşturur.
    role: str = ""
    split: int = 0
    columns: dict = field(default_factory=dict)
    scaled: tuple = ()
    fitted: tuple = ()
    fields: dict = field(default_factory=dict)
    parent: object = None
    origin: object = field(default_factory=object)
    steps: tuple = ()

    def converted(self, line):
        # Boyut değişse de değerlerin kaynağı aynı kalır. Sütun sözlüğünü paylaşma.
        return Value(role=self.role, split=self.split, columns=self.columns.copy(),
                     fields=self.fields.copy(), scaled=self.scaled, parent=self.parent,
                     origin=self.origin, steps=self.steps + (line,))


def argument(call, index, name):
    if len(call.args) > index:
        return call.args[index]
    return next((kw.value for kw in call.keywords if kw.arg == name), None)


def integer(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = integer(node.operand)
        if value is not None:
            return -value


def column_shape(args):
    if len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
        args = args[0].elts
    return len(args) == 2 and integer(args[0]) == -1 and integer(args[1]) == 1


def target_columns(x, y):
    # Bir tablo başka bir tabloya eklenmiş olabilir. Döngüleri bir kez ziyaret et.
    pending = [x]
    seen = set()
    while pending:
        table = pending.pop()
        if table in seen:
            continue
        seen.add(table)
        for col, anchor in table.columns.values():
            if col.origin is y.origin:
                yield anchor, col.steps
            elif col.columns:
                pending.append(col)


def analyze(source):
    lines = source.splitlines()
    env, imports, facts = {}, {}, []
    unknown = Value

    def symbol(node):
        if isinstance(node, ast.Name):
            return imports.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = symbol(node.value)
            return parent + "." + node.attr if parent else None

    def add(kind, state, anchor, path, reason):
        evidence = [{"line": n, "quote": lines[n-1]} for n in dict.fromkeys(path)]
        fact = dict(kind=kind, state=state, line=anchor, path=evidence, reason=reason)
        if fact not in facts:
            facts.append(fact)

    def val(node):
        if isinstance(node, ast.Name):
            return env.setdefault(node.id, Value())
        if isinstance(node, ast.Subscript):
            base = val(node.value)
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                return base.fields.setdefault(node.slice.value, Value())
            if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
                rows, axis = node.slice.elts
                if (isinstance(rows, ast.Slice) and not any((rows.lower, rows.upper, rows.step))
                        and ((isinstance(axis, ast.Constant) and axis.value is None)
                             or symbol(axis) == "numpy.newaxis")):
                    return base.converted(node.lineno)
            return unknown()
        if not isinstance(node, ast.Call):
            return unknown()
        fn = symbol(node.func)
        if fn == "sklearn.preprocessing.StandardScaler":
            return Value(role="scaler")
        if fn == "numpy.expand_dims" and integer(argument(node, 1, "axis")) in (1, -1):
            return val(argument(node, 0, "a")).converted(node.lineno)
        if fn in ("numpy.array", "numpy.asarray") and len(node.args) == 1 and not node.keywords:
            return val(node.args[0]).converted(node.lineno)
        if fn == "numpy.reshape" and column_shape(node.args[1:]):
            return val(node.args[0]).converted(node.lineno)
        axis_one = integer(argument(node, 1, "axis")) == 1
        if (fn in ("numpy.column_stack","numpy.hstack") or
                (fn in ("pandas.concat","numpy.concatenate","numpy.stack") and axis_one)) and node.args and isinstance(node.args[0], (ast.Tuple, ast.List)):
            parts = [val(e) for e in node.args[0].elts]
            return Value(columns={i:(v,node.lineno) for i,v in enumerate(parts)})
        if not isinstance(node.func, ast.Attribute):
            return unknown()
        base = val(node.func.value)
        method = node.func.attr
        if method == "copy" and not node.args:
            return base.converted(node.lineno)
        if method == "to_numpy" and not node.args and not node.keywords:
            return base.converted(node.lineno)
        if method == "reshape" and column_shape(node.args):
            return base.converted(node.lineno)
        if method == "assign":
            columns=base.columns.copy()
            for kw in node.keywords:
                if kw.arg is None:
                    return unknown()
                columns[kw.arg]=(val(kw.value),node.lineno)
            return Value(columns=columns)
        if method == "insert" and len(node.args)>=3 and isinstance(node.args[1],ast.Constant):
            base.columns[node.args[1].value]=(val(node.args[2]),node.lineno)
            return unknown()
        if method in ("drop","pop","update","dropna","rename","clear"):
            base.columns.clear()
            base.fields.clear()
            base.scaled=()
        if base.role != "scaler":
            return unknown()
        arg = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg=="X"),None)
        data = val(arg)
        n = node.lineno
        if method in ("fit", "fit_transform"):
            base.fitted = (data,n)
            if data.role in ("train","test"):
                test = data.role == "test"
                add("scale","destek" if test else "karsi",n,[data.split,n],
                    "Ölçekleyici test bölümünde öğreniyor." if test else
                    "Bu fit çağrısının girdisi eğitim bölümünden geliyor.")
            if method == "fit":
                return base
        if method in ("transform","fit_transform") and base.fitted:
            fit_data, fit_line = base.fitted
            if method=="transform" and data.role in ("train","test") and data.parent is fit_data:
                add("scale","destek",fit_line,[fit_line,data.split,n],
                    "Ölçekleyici ayrımın girdisinde öğrenip bir alt bölümü dönüştürüyor.")
            if method=="transform" and data.role=="test" and fit_data.role=="train" and fit_data.split==data.split:
                add("scale","karsi",n,[data.split,fit_line,n],
                    "Aynı ölçekleyici eğitime fit edilmiş; bu çağrı test verisini yalnız dönüştürüyor.")
            return Value(role=data.role,split=data.split,columns=data.columns.copy(),
                         scaled=data.scaled+(((fit_data,fit_line),) if fit_data is data else ()))
        return unknown()

    def bind(target, value):
        if isinstance(target,ast.Name):
            imports.pop(target.id,None)
            env[target.id]=value
        elif isinstance(target,(ast.Tuple,ast.List)):
            for part in target.elts:
                bind(part,Value())
        elif isinstance(target,ast.Subscript):
            if (isinstance(target.value,ast.Attribute) and target.value.attr=="loc"
                    and isinstance(target.slice,ast.Tuple) and len(target.slice.elts)==2
                    and isinstance(target.slice.elts[0],ast.Slice)
                    and not any((target.slice.elts[0].lower,target.slice.elts[0].upper,target.slice.elts[0].step))
                    and isinstance(target.slice.elts[1],ast.Constant) and isinstance(target.slice.elts[1].value,str)):
                base=val(target.value.value)
                column=target.slice.elts[1].value
                base.columns[column]=(value,target.lineno)
                base.fields[column]=value
            elif isinstance(target.slice,ast.Constant) and isinstance(target.slice.value,str):
                base=val(target.value)
                base.columns[target.slice.value]=(value,target.lineno)
                base.fields[target.slice.value]=value
            else:
                # An untracked mutation may invalidate column ancestry.
                env.clear()

    for stmt in ast.parse(source).body:
        if isinstance(stmt,(ast.Import,ast.ImportFrom)):
            for entry in stmt.names:
                name=entry.asname or entry.name.split('.')[0]
                env.pop(name,None)
                imports[name]=(stmt.module+"."+entry.name if isinstance(stmt,ast.ImportFrom) and stmt.module else
                               entry.name if entry.asname or isinstance(stmt,ast.ImportFrom) else name)
        elif isinstance(stmt,ast.Assign):
            expr=stmt.value
            if (isinstance(expr,ast.Call) and symbol(expr.func)=="sklearn.model_selection.train_test_split"
                    and len(expr.args)>=2):
                x,y=map(val,expr.args[:2])
                for anchor, steps in target_columns(x, y):
                    add("target","destek",anchor,[*steps,anchor,stmt.lineno],
                        "Hedef değişkenin değerleri girdi sütunlarına da eklenmiş.")
                for fitted,n in x.scaled:
                    if fitted.role != "test":
                        add("scale","destek",n,[n,stmt.lineno],
                            "Aynı girdi üzerinde öğrenilen dönüşüm ayrımdan önce özelliklere uygulanmış.")
                for target in stmt.targets:
                    bind(target,Value())
                    if isinstance(target,(ast.Tuple,ast.List)) and len(target.elts)==2*len(expr.args):
                        for i,part in enumerate(target.elts[:2]):
                            bind(part,Value(role=("train","test")[i],split=stmt.lineno,parent=x))
                continue
            produced=val(expr)
            for target in stmt.targets:
                bind(target,produced)
        elif isinstance(stmt,ast.Expr):
            val(stmt.value)
        elif not isinstance(stmt,ast.Pass):
            env.clear()
            imports.clear()
    return facts


def main():
    import sys
    from pathlib import Path
    from time import perf_counter

    paths = sys.argv[1:]
    if not paths:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        try:
            paths = filedialog.askopenfilenames(
                title="İncelenecek Python dosyasını seçin", parent=root,
                filetypes=[("Python", "*.py")])
        finally:
            root.destroy()
    print("Yerel akış denetimi • Hedef sızıntısı ve ölçekleme")
    print("Dosya çalıştırılmaz. Denetim çevrimdışı yapılır.")
    failed = False
    for name in paths:
        path = Path(name)
        print(f"\n{path.name}")
        try:
            if path.suffix.lower() != ".py":
                raise ValueError("Yalnızca Python kaynak dosyası seçin.")
            if path.stat().st_size > 1_000_000:
                raise ValueError("Dosya 1 MB sınırını aşıyor.")
            source = path.read_text(encoding="utf-8-sig")
            start = perf_counter()
            alerts = [f for f in analyze(source) if f["state"] == "destek"]
            elapsed = (perf_counter() - start) * 1000
        except (OSError, ValueError, SyntaxError, RecursionError) as exc:
            print("İnceleme tamamlanamadı.", exc)
            failed = True
            continue
        if not alerts:
            print("İzlenen işlemlerde sızıntı işareti bulunamadı. Diğer riskler için kodu kontrol edin.")
        for item in sorted(alerts, key=lambda a: a["line"]):
            print(f"  {item['line']}. satır • {item['reason']}")
            for step in item["path"]:
                print(f"    {step['line']:>4}  {step['quote'].strip()}")
        print(f"  {len(alerts)} bulgu, {elapsed:.2f} ms")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
