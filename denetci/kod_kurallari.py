"""Veri bölünmeden önce hedef sütununu ve ölçekleme işlemlerini izler."""
import ast

from inceleme import source_lines


def incele(source):
    lines = source_lines(source)
    env = {}
    findings = {}

    def value(node):
        if isinstance(node, ast.Name):
            return env.get(node.id, ("input", node.id))
        if isinstance(node, ast.Attribute):
            parent = value(node.value)
            if parent[0] == "symbol":
                return ("symbol", parent[1] + "." + node.attr)
        if isinstance(node, ast.Call):
            func = value(node.func)
            if func == ("symbol", "sklearn.preprocessing.StandardScaler"):
                return ("scaler", node.lineno)
            if func == ("symbol", "numpy.column_stack") and len(node.args) == 1:
                seq = node.args[0]
                if isinstance(seq, (ast.Tuple, ast.List)):
                    return ("stack", node.lineno, tuple(value(e) for e in seq.elts))
            if isinstance(node.func, ast.Attribute) and node.func.attr == "fit_transform" and node.args:
                if value(node.func.value)[0] == "scaler":
                    return ("scaled", node.lineno, value(node.args[0]))
        return ("other", node.lineno, node.col_offset)

    def record(kind, n, title, fix):
        findings[kind,n] = dict(kind=kind, line=n, quote=lines[n-1], title=title, fix=fix)

    def inspect(feature, target):
        if feature[0] == "scaled":
            record("scale", feature[1], "Ölçekleyici ayrımdan önce tüm girdiye uygulanıyor",
                   "Önce veriyi ayırın. Ölçekleyiciyi yalnızca X_train üzerinde eğitin. X_test için aynı ölçekleyicinin transform metodunu kullanın.")
            inspect(feature[2], target)
        elif feature[0] == "stack":
            if target in feature[2]:
                record("target", feature[1], "Hedef değişken özellikler arasında yer alıyor",
                       "Hedef sütununu X matrisinden çıkarın. y değişkenini ayrı tutun.")
            for child in feature[2]:
                inspect(child, target)

    for stmt in ast.parse(source).body:
        if isinstance(stmt, ast.Import):
            for entry in stmt.names:
                name = entry.asname or entry.name.split(".")[0]
                env[name] = ("symbol", entry.name if entry.asname else name)
        elif isinstance(stmt, ast.ImportFrom):
            for entry in stmt.names:
                env[entry.asname or entry.name] = ("symbol", f"{stmt.module}.{entry.name}")
        elif isinstance(stmt, ast.Assign):
            expr = stmt.value
            if isinstance(expr, ast.Call) and value(expr.func) == ("symbol","sklearn.model_selection.train_test_split") and len(expr.args) >= 2:
                inspect(value(expr.args[0]), value(expr.args[1]))
            result = value(expr)
            for dest in stmt.targets:
                if isinstance(dest, ast.Name):
                    env[dest.id] = result
                elif isinstance(dest, (ast.Tuple, ast.List)):
                    for i,part in enumerate(dest.elts):
                        if isinstance(part, ast.Name):
                            env[part.id] = ("component", stmt.lineno, i)
        elif not isinstance(stmt, (ast.Expr, ast.Pass)):
            # Belirsiz kontrol akışından önceki atamaları sonraya taşımayız.
            env.clear()
    return sorted(findings.values(), key=lambda f:f["line"])
