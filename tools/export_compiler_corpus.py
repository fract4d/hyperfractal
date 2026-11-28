"""Export portable expectations from gnofract4d's standalone compiler modules."""

import argparse
import ast
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys


KINDS = {
    ".frm": "orbit", ".ufm": "orbit",
    ".cfrm": "coloring", ".ucl": "coloring", ".uxf": "transform",
}
TEST_MODULES = (
    "test_preprocessor.py", "test_fractlexer.py", "test_fractparser.py",
    "test_fracttypes.py", "test_symbol.py", "test_translate.py", "test_codegen.py",
)
CATEGORIES = (
    "preprocessing", "syntax", "names_types", "parameters",
    "control_flow", "builtins", "execution",
)


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def load_compiler(root):
    sys.path.insert(0, str(root))
    return {
        name: importlib.import_module("fract4d_compiler." + name)
        for name in (
            "absyn", "fractlexer", "fractparser", "preprocessor", "fracttypes",
            "fsymbol", "function", "ir", "translate", "codegen",
        )
    }


class Oracle:
    def __init__(self, modules):
        self.m = modules

    def value(self, value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, (list, tuple)):
            return [self.value(item) for item in value]
        if isinstance(value, (self.m["ir"].Const, self.m["ir"].Enum)):
            return self.value(value.value)
        raise TypeError(f"Unrecognized oracle value: {type(value).__name__}")

    def type_name(self, datatype):
        return self.m["fracttypes"].strOfType(datatype)

    def syntax(self, node, positions=True):
        result = {"kind": node.type}
        if positions:
            result["line"] = node.pos
        if node.leaf is not None:
            result["value"] = self.value(node.leaf)
        if node.datatype is not None:
            result["datatype"] = self.type_name(node.datatype)
        if node.children:
            result["children"] = [self.syntax(child, positions) for child in node.children]
        if hasattr(node, "symmetry"):
            result["symmetry"] = node.symmetry
        return result

    def parameters(self, result):
        values, functions = [], []
        for key, param in sorted(result.symbols.parameters().items()):
            name = result.symbols.demangle(key)
            metadata = {}
            for attribute in ("caption", "hint", "min", "max", "enum"):
                if hasattr(param, attribute):
                    metadata[attribute] = self.value(getattr(param, attribute))
            if isinstance(param, self.m["function"].Func):
                functions.append({
                    "name": name,
                    "arguments": [self.type_name(t) for t in param.args],
                    "return_type": self.type_name(param.ret),
                    "default": param.fname,
                    "choices": sorted(set(result.symbols.available_param_functions(
                        param.ret, param.args))),
                    "metadata": metadata,
                })
            else:
                values.append({
                    "name": name,
                    "datatype": self.type_name(param.type),
                    "default": self.value(getattr(param, "default", param.value)),
                    "metadata": metadata,
                })
        return values, functions

    def semantic_facts(self, result):
        casts, operations = Counter(), Counter()
        for section in result.canon_sections.values():
            for statement in section:
                for node in statement:
                    if isinstance(node, self.m["ir"].Cast):
                        casts[(self.type_name(node.children[0].datatype),
                               self.type_name(node.datatype))] += 1
                    if isinstance(node, (self.m["ir"].Call, self.m["ir"].Binop,
                                         self.m["ir"].Unop)):
                        operations[(
                            result.symbols.demangle(node.op),
                            tuple(self.type_name(child.datatype) for child in node.children),
                            self.type_name(node.datatype),
                        )] += 1
        return {
            "casts": [
                {"from": source, "to": target, "count": count}
                for (source, target), count in sorted(casts.items())
            ],
            "operations": [
                {"operator": op, "arguments": list(args), "result": ret, "count": count}
                for (op, args, ret), count in sorted(operations.items())
            ],
        }

    def entry(self, formula, kind):
        errors = [node.leaf for node in formula if node.type == "error"]
        nodes = list(formula)
        facts = {
            "name": formula.leaf,
            "line": formula.pos,
            "sections": [node.leaf for node in formula.children
                         if node.type in ("stmlist", "setlist")],
            "node_counts": dict(sorted(Counter(node.type for node in nodes).items())),
            "parameters": [],
            "function_parameters": [],
            "parameter_schema_complete": False,
            "parse": {"status": "diagnostic" if errors else "success", "diagnostics": errors},
            "analyze": {"status": "not_run", "diagnostics": [], "warnings": []},
            "generate_c": {"status": "not_run", "diagnostics": []},
            "native_execution": "not_verified",
            "rust_backend": "not_implemented",
        }
        if errors or kind == "syntax":
            return facts
        constructors = {
            "orbit": lambda: self.m["translate"].T(formula),
            "coloring": lambda: self.m["translate"].ColorFunc(formula, "cf0"),
            "transform": lambda: self.m["translate"].Transform(formula, "t0"),
            "gradient": lambda: self.m["translate"].GradientFunc(formula, "g0"),
        }
        result = constructors[kind]()
        facts["analyze"] = {
            "status": "diagnostic" if result.errors else "success",
            "diagnostics": list(result.errors),
            "warnings": list(result.warnings),
        }
        if result.errors:
            return facts
        facts["parameters"], facts["function_parameters"] = self.parameters(result)
        facts["parameter_schema_complete"] = True
        facts["semantics"] = self.semantic_facts(result)
        # Follow fc.compile_one's isolated, default-binding code-generation path.
        try:
            self.m["codegen"].T(result.symbols).output_all(result)
            container = self.m["translate"].T(self.m["absyn"].Formula("", [], -1))
            generator = self.m["codegen"].T(container.symbols)
            generator.output_all(container)
            container.merge(result, "")
            generator.output_decls(container)
            generator.output_c(container, inserts={})
        except self.m["fracttypes"].TranslationError as error:
            facts["generate_c"] = {"status": "diagnostic", "diagnostics": [str(error)]}
        else:
            facts["generate_c"] = {"status": "success", "diagnostics": []}
        return facts

    def parse(self, source):
        self.m["fractlexer"].lexer.lineno = 1
        return self.m["fractparser"].parser.parse(
            source, lexer=self.m["fractlexer"].lexer)

    def evaluate(self, source, kind):
        if kind == "lexer":
            lexer = self.m["fractlexer"].lexer
            lexer.lineno = 1
            lexer.input(source)
            return {
                "preprocess": {"status": "not_run", "diagnostics": []},
                "tokens": [
                    {"kind": token.type, "value": self.value(token.value), "line": token.lineno}
                    for token in lexer
                ],
            }
        try:
            processed = self.m["preprocessor"].T(source).out()
        except self.m["preprocessor"].Error as error:
            return {"preprocess": {"status": "diagnostic", "diagnostics": [str(error)]}}
        facts = {"preprocess": {"status": "success", "output": processed, "diagnostics": []}}
        if kind == "preprocessing":
            return facts
        tree = self.parse(processed)
        facts["syntax"] = self.syntax(tree)
        facts["entries"] = [self.entry(formula, kind) for formula in tree.children]
        return facts

    def language(self):
        types = self.m["fracttypes"]
        symbols = self.m["fsymbol"].T()
        signatures = []
        for name, overloads in sorted(symbols.default_dict.items()):
            if isinstance(overloads, self.m["fsymbol"].OverloadList):
                signatures.append({
                    "name": symbols.demangle(name),
                    "overloads": [
                        {"arguments": [self.type_name(t) for t in func.args],
                         "return_type": self.type_name(func.ret)}
                        for func in overloads
                    ],
                })
        return {
            "types": [self.type_name(t) for t in types.typeList],
            "implicit_conversions": [
                {"from": self.type_name(source), "to": self.type_name(target)}
                for source in types.typeList for target in types.typeList
                if types.canBeCast(source, target)
            ],
            "overloads": signatures,
            "overload_resolution": "first_compatible_signature",
        }


def constant(node, bindings):
    if isinstance(node, ast.Str):
        return node.s
    if isinstance(node, ast.Num):
        return node.n
    if isinstance(node, ast.NameConstant):
        return node.value
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return bindings.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = constant(node.left, bindings), constant(node.right, bindings)
        if isinstance(left, str) and isinstance(right, str):
            return left + right
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "makeMinimalFormula" and len(node.args) == 1:
            source = constant(node.args[0], bindings)
            if isinstance(source, str):
                return "t2 {\ninit:\n%s\n}\n" % source
        if node.func.attr == "out" and not node.args:
            receiver = constant(node.func.value, bindings)
            if isinstance(receiver, dict) and "preprocessed" in receiver:
                return receiver["preprocessed"]
    return None


def categories(module, method, source):
    primary = {
        "test_preprocessor.py": "preprocessing",
        "test_fracttypes.py": "names_types", "test_symbol.py": "names_types",
        "test_translate.py": "names_types", "test_codegen.py": "builtins",
    }
    tags = {primary.get(module, "syntax")}
    if module == "test_preprocessor.py" or "$" in source or "\\" in source:
        tags.add("preprocessing")
    if module in ("test_fracttypes.py", "test_symbol.py", "test_translate.py"):
        tags.add("names_types")
    if "param" in source.lower() or "func" in source.lower():
        tags.add("parameters")
    if any(word in source.lower() for word in ("if ", "while ", "repeat", "&&", "||")):
        tags.add("control_flow")
    if any(word in method.lower() for word in ("func", "stdlib", "cast")) or "#" in source:
        tags.add("builtins")
    if method.startswith("assertCSays"):
        tags.add("execution")
    return sorted(tags)


class Inputs(ast.NodeVisitor):
    """Extract constant inputs without importing or executing platform-bound tests."""

    def __init__(self, filename, oracle):
        self.filename, self.oracle = filename, oracle
        self.cases, self.skipped, self.catalog = [], [], []
        self.class_name = ""
        self.method = ""
        self.bindings = {}

    def visit_ClassDef(self, node):
        self.class_name = node.name
        for child in node.body:
            if isinstance(child, ast.FunctionDef) and child.name.startswith("test"):
                self.method = child.name
                self.bindings = {}
                before = len(self.cases)
                self.generic_visit(child)
                self.catalog.append({
                    "id": f"{self.filename}::{node.name}.{child.name}",
                    "line": child.lineno,
                    "extracted_inputs": len(self.cases) - before,
                    "categories": sorted(
                        set(categories(self.filename, child.name, ""))
                        | {tag for case in self.cases[before:] for tag in case["categories"]}),
                })

    def visit_Assign(self, node):
        self.visit(node.value)
        value = constant(node.value, self.bindings)
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute):
            call = node.value
            if (call.func.attr == "T" and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == "preprocessor" and call.args):
                source = constant(call.args[0], self.bindings)
                if isinstance(source, str):
                    expected = self.cases[-1]["expected"]["preprocess"]
                    if expected["status"] == "success":
                        value = {"preprocessed": expected["output"]}
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.bindings[target.id] = value

    def visit_For(self, node):
        # Iteration-dependent inputs require explicit migration, not a guessed value.
        for target in ast.walk(node.target):
            if isinstance(target, ast.Name):
                self.bindings.pop(target.id, None)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):
            expression = ast.BinOp(left=node.target, op=node.op, right=node.value)
            self.bindings[node.target.id] = constant(expression, self.bindings)

    def visit_Call(self, node):
        if not isinstance(node.func, ast.Attribute):
            self.generic_visit(node)
            return
        method = node.func.attr
        helpers = {
            "tokensFromString": "lexer", "parse": "syntax",
            "assertIsBadFormula": "syntax", "assertParsesEqual": "syntax",
            "translate": "orbit", "translatecf": "coloring",
            "translateGradient": "gradient", "translateTransform": "transform",
            "assertCSays": "orbit", "sourceToAsm": "orbit",
        }
        kind = helpers.get(method)
        if method == "T" and isinstance(node.func.value, ast.Name):
            if node.func.value.id == "preprocessor":
                kind = "preprocessing"
        if kind is None or not node.args:
            self.generic_visit(node)
            return
        arguments = node.args[:2] if method == "assertParsesEqual" else node.args[:1]
        ids = []
        for index, argument in enumerate(arguments):
            origin = {
                "file": self.filename, "test": f"{self.class_name}.{self.method}",
                "line": node.lineno, "helper": method, "argument": index,
            }
            source = constant(argument, self.bindings)
            if not isinstance(source, str):
                self.skipped.append({**origin, "reason": "input is not a statically resolved string"})
                continue
            if method == "assertParsesEqual":
                source = "t2 {\ninit:\n%s\n}\n" % source
            identifier = f"{self.filename}::{origin['test']}::{node.lineno}:{index}"
            case = {
                "id": identifier, "origin": origin, "kind": kind, "source": source,
                "categories": categories(self.filename, self.method, source),
                "expected": self.oracle.evaluate(source, kind),
            }
            if self.method == "testRepeat" and kind == "syntax":
                case["known_legacy_gap"] = "repeat_until_analysis"
                case["expected"]["analysis_probe"] = self.oracle.evaluate(source, "orbit")["entries"]
            if method == "assertCSays":
                case["categories"] = sorted(set(case["categories"]) | {"execution"})
                case["execution_reference"] = {
                    "section": constant(node.args[1], self.bindings),
                    "stdout": constant(node.args[3], self.bindings),
                    "verification": "legacy_assertion_only_not_executed",
                }
            self.cases.append(case)
            ids.append(identifier)
        if method == "assertParsesEqual" and len(ids) == 2:
            left, right = self.cases[-2:]
            left["equivalent_to"] = right["id"]
            right["equivalent_to"] = left["id"]
            left_tree = self.oracle.parse(left["expected"]["preprocess"]["output"])
            right_tree = self.oracle.parse(right["expected"]["preprocess"]["output"])
            if self.oracle.syntax(left_tree, False) != self.oracle.syntax(right_tree, False):
                raise ValueError(f"Legacy parse equivalence assertion failed: {ids}")
        self.generic_visit(node)


def build(root):
    oracle = Oracle(load_compiler(root))
    artifacts, files, companions = {}, [], []
    for path in sorted((root / "formulas").iterdir()):
        if not path.is_file():
            continue
        data = path.read_bytes()
        record = {"path": path.name, "bytes": len(data), "sha256": fingerprint(data)}
        if path.suffix.lower() not in KINDS:
            companions.append({**record, "classification": "non_formula_companion"})
            continue
        source = data.decode("utf-8")
        expected = oracle.evaluate(source, KINDS[path.suffix.lower()])
        if expected["preprocess"]["status"] != "success":
            raise ValueError(f"Formula library preprocessing failed: {path.name}")
        entries = expected["entries"]
        for entry in entries:
            entry["id"] = f"{path.name}::{entry['name']}"
            entry["header"] = source.splitlines()[entry["line"] - 1]
        files.append({**record, "kind": KINDS[path.suffix.lower()], "entries": entries})
        artifacts["formulas/" + path.name] = data
    inputs, skipped, catalog, provenance = [], [], [], {}
    for filename in TEST_MODULES:
        path = root / "fract4d_compiler" / "tests" / filename
        data = path.read_bytes()
        extractor = Inputs(filename, oracle)
        extractor.visit(ast.parse(data, filename=filename))
        inputs.extend(extractor.cases)
        skipped.extend(extractor.skipped)
        catalog.extend(extractor.catalog)
        provenance["tests/" + filename] = fingerprint(data)
    for path in sorted((root / "fract4d_compiler").glob("*.py")):
        provenance[path.name] = fingerprint(path.read_bytes())
    entries = [entry for file in files for entry in file["entries"]]
    counts = {}
    for category in CATEGORIES:
        counts[category] = sum(category in case["categories"] for case in inputs)
    stages = {
        stage: dict(sorted(Counter(entry[stage]["status"] for entry in entries).items()))
        for stage in ("parse", "analyze", "generate_c")
    }
    features = {
        feature: {
            "parsed_entries": sum(feature in entry["node_counts"] for entry in entries),
            "c_generated_entries": sum(
                feature in entry["node_counts"] and entry["generate_c"]["status"] == "success"
                for entry in entries),
            "native_verified_entries": 0,
        }
        for feature in sorted({feature for entry in entries for feature in entry["node_counts"]})
    }
    coverage = {
        "formula_files": len(files), "formula_entries": len(entries),
        "stages": stages, "test_methods": len(catalog), "test_inputs": len(inputs),
        "unextracted_inputs": len(skipped), "categories": counts,
        "native_execution": "not_verified", "rust_backend": "not_implemented",
        "features": features,
        "entries_with_warnings": sum(bool(entry["analyze"]["warnings"]) for entry in entries),
        "known_legacy_gaps": [
            {"case": case["id"], "gap": case["known_legacy_gap"]}
            for case in inputs if "known_legacy_gap" in case
        ],
        "diagnostic_entries": [
            {"id": entry["id"], "stage": stage, "diagnostics": entry[stage]["diagnostics"]}
            for entry in entries for stage in stages
            if entry[stage]["status"] == "diagnostic"
        ],
    }
    artifacts["tests/compiler_corpus/manifest.json"] = encode({
        "schema_version": 1, "files": files, "companions": companions,
        "oracle_source_sha256": provenance,
    })
    artifacts["tests/compiler_corpus/cases.json"] = encode({
        "schema_version": 1, "cases": inputs, "test_catalog": catalog,
        "unextracted_inputs": skipped,
    })
    artifacts["tests/compiler_corpus/language.json"] = encode(oracle.language())
    artifacts["tests/compiler_corpus/coverage.json"] = encode(coverage)
    return artifacts, coverage


def check(output, artifacts):
    directories = {Path(name).parent for name in artifacts}
    documentation = {"README.md", "tests/compiler_corpus/README.md"}
    existing = {
        path.relative_to(output).as_posix()
        for directory in directories for path in (output / directory).rglob("*")
        if path.is_file() and path.relative_to(output).as_posix() not in documentation
    }
    differences = sorted(existing.symmetric_difference(artifacts))
    differences.extend(name for name, data in artifacts.items()
                       if name in existing and (output / name).read_bytes() != data)
    if differences:
        for name in sorted(set(differences)):
            print(f"Corpus mismatch: {name}", file=sys.stderr)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_repository", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1],
                        help="Destination repository root (default: hyperfractal)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare without changing fixtures (default)")
    mode.add_argument("--update", action="store_true", help="Regenerate fixtures for review")
    args = parser.parse_args()
    artifacts, coverage = build(args.legacy_repository.resolve())
    if args.update:
        for name, data in artifacts.items():
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if not check(args.output, artifacts):
        return 1
    print(json.dumps(coverage, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
