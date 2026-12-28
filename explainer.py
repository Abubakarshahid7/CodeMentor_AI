"""Rule-based, line-by-line explanations of Python code. Code is parsed, never executed."""
import ast
import re
from dataclasses import dataclass

MAX_CHARS = 10_000

BUILTINS = {
    "print": "displays {a}", "len": "gets the number of items in {a}",
    "input": "asks the user to type something", "int": "converts {a} to a whole number",
    "float": "converts {a} to a decimal number", "str": "converts {a} to text",
    "list": "makes a list from {a}", "dict": "makes a dictionary", "set": "makes a set from {a}",
    "tuple": "makes a tuple from {a}", "sum": "adds up the items in {a}",
    "max": "finds the largest of {a}", "min": "finds the smallest of {a}",
    "sorted": "makes a sorted copy of {a}", "enumerate": "pairs each item of {a} with its position",
    "zip": "pairs up the items of {a}", "open": "opens a file using {a}", "type": "gets the type of {a}",
    "abs": "gets the absolute value of {a}", "round": "rounds {a}",
    "isinstance": "checks a value's type, using {a}",
}
METHODS = {
    "append": "adds {a} to the end of {o}", "extend": "adds every item of {a} to {o}",
    "insert": "inserts into {o}, using {a}", "remove": "removes {a} from {o}",
    "pop": "removes and returns an item from {o}", "sort": "sorts {o} in place",
    "upper": "makes an uppercase copy of {o}", "lower": "makes a lowercase copy of {o}",
    "strip": "makes a copy of {o} with the ends trimmed", "split": "splits {o} into a list of pieces",
    "join": "joins the items of {a} into one string, with {o} between them",
    "replace": "makes a copy of {o} with text replaced, using {a}",
    "items": "gets the key-value pairs of {o}", "keys": "gets the keys of {o}",
    "values": "gets the values of {o}", "get": "looks up {a} in {o}",
    "read": "reads from {o}", "write": "writes {a} to {o}", "format": "fills {a} into {o}",
}
OPERATORS = {
    ast.Add: "plus", ast.Sub: "minus", ast.Mult: "times", ast.Div: "divided by",
    ast.FloorDiv: "divided (rounding down) by", ast.Mod: "modulo (the remainder after dividing by)",
    ast.Pow: "to the power of",
}
COMPARISONS = {
    ast.Eq: "equals", ast.NotEq: "does not equal", ast.Lt: "is less than", ast.LtE: "is at most",
    ast.Gt: "is greater than", ast.GtE: "is at least", ast.In: "is in", ast.NotIn: "is not in",
    ast.Is: "is the same object as", ast.IsNot: "is not the same object as",
}


@dataclass
class Step:
    line: int
    code: str
    text: str


def span(value):
    """Markdown code span that stays intact even if the value contains backticks."""
    value = " ".join(str(value).split())
    if len(value) > 80:
        value = value[:77] + "..."
    fence = "`" * (max((len(run) for run in re.findall(r"`+", value)), default=0) + 1)
    pad = " " if value.startswith("`") or value.endswith("`") else ""
    return f"{fence}{pad}{value}{pad}{fence}"


def raw(node):
    return span(ast.unparse(node))


def describe(node):
    """Short phrase for an expression; falls back to quoting the source."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return f"the text {raw(node)}"
        return raw(node)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        return f"{describe(node.left)} {OPERATORS[type(node.op)]} {describe(node.right)}"
    if isinstance(node, ast.Compare):
        parts, left = [], node.left
        for op, right in zip(node.ops, node.comparators):
            parts.append(f"{describe(left)} {COMPARISONS[type(op)]} {describe(right)}")
            left = right
        return " and ".join(parts)
    if isinstance(node, ast.BoolOp):
        word = " and " if isinstance(node.op, ast.And) else " or "
        return word.join(describe(v) for v in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return f"not ({describe(node.operand)})"
    if isinstance(node, ast.List):
        return f"the list {raw(node)}" if node.elts else "an empty list"
    if isinstance(node, ast.Dict):
        return f"the dictionary {raw(node)}" if node.keys else "an empty dictionary"
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        kind = {ast.ListComp: "a list", ast.SetComp: "a set", ast.DictComp: "a dictionary",
                ast.GeneratorExp: "a sequence"}[type(node)]
        return f"{kind} built by a one-line loop: {raw(node)}"
    if isinstance(node, ast.JoinedStr):
        return f"a formatted string {raw(node)}, with the {{}} parts filled in"
    if isinstance(node, ast.Call):
        return f"the result of {raw(node)}"
    return raw(node)


def describe_call(call):
    args = ", ".join(describe(a) for a in call.args) or "nothing extra"
    if isinstance(call.func, ast.Name) and call.func.id in BUILTINS:
        if call.func.id == "print" and not call.args:
            return "prints an empty line"
        return BUILTINS[call.func.id].format(a=args)
    if isinstance(call.func, ast.Attribute) and call.func.attr in METHODS:
        return METHODS[call.func.attr].format(a=args, o=raw(call.func.value))
    return f"calls {raw(call.func)}" + (f" with {args}" if call.args or call.keywords else "")


def describe_value(node):
    return f"what you get when Python {describe_call(node)}" if isinstance(node, ast.Call) else describe(node)


def describe_loop_source(node):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
        a = [raw(x) for x in node.args]
        if len(a) == 1:
            return f"each number from 0 up to, but not including, {a[0]}"
        if len(a) == 2:
            return f"each number from {a[0]} up to, but not including, {a[1]}"
        if len(a) == 3:
            return f"numbers from {a[0]} towards {a[1]} (not included), in steps of {a[2]}"
    return f"each item in {describe(node)}"


def describe_function(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    names += [a.arg for a in (args.vararg, args.kwarg) if a]
    takes = ", ".join(span(n) for n in names) or "no inputs"
    text = f"Defines a function {span(node.name)} that takes {takes}. Its body runs only when it is called."
    if any(isinstance(d, (ast.List, ast.Dict, ast.Set)) for d in args.defaults + args.kw_defaults):
        text += (" **Watch out:** a list, dictionary or set used as a default is created once "
                 "and shared by every call that relies on it.")
    if node.decorator_list:
        text += " It is modified by the decorator " + ", ".join(raw(d) for d in node.decorator_list) + "."
    return text


def describe_statement(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return describe_function(node)
    if isinstance(node, ast.ClassDef):
        base = f", based on {', '.join(raw(b) for b in node.bases)}" if node.bases else ""
        return f"Defines a class {span(node.name)}{base}: a blueprint for creating objects."
    if isinstance(node, ast.Assign):
        targets = " and ".join(raw(t) for t in node.targets)
        return f"Stores {describe_value(node.value)} in {targets}."
    if isinstance(node, ast.AnnAssign):
        if node.value is None:
            return f"Declares the type of {raw(node.target)} without giving it a value."
        return f"Stores {describe_value(node.value)} in {raw(node.target)}, noted as type {raw(node.annotation)}."
    if isinstance(node, ast.AugAssign):
        word = OPERATORS.get(type(node.op))
        if word:
            return f"Updates {raw(node.target)} to its current value {word} {describe(node.value)}."
        return f"Updates {raw(node.target)} using {raw(node.value)}."
    if isinstance(node, (ast.For, ast.AsyncFor)):
        return f"Loop: repeats the indented block for {describe_loop_source(node.iter)}, calling it {raw(node.target)}."
    if isinstance(node, ast.While):
        return f"Loop: keeps repeating the indented block while {describe(node.test)}."
    if isinstance(node, ast.If):
        return f"Runs the indented block only if {describe(node.test)}."
    if isinstance(node, ast.Return):
        if node.value is None:
            return "Leaves the function, returning `None`."
        return f"Leaves the function and hands back {describe_value(node.value)}."
    if isinstance(node, ast.Expr):
        value = node.value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return "A docstring or stand-alone text that describes the code."
        if isinstance(value, ast.Call):
            text = describe_call(value)
            return text[0].upper() + text[1:] + "."
        if isinstance(value, (ast.Yield, ast.YieldFrom)):
            return f"Hands a value out of the generator, then pauses: {raw(value)}."
        return f"Evaluates {describe(value)}."
    if isinstance(node, ast.Import):
        return "Loads the module " + ", ".join(span(a.name) for a in node.names) + " so its tools can be used."
    if isinstance(node, ast.ImportFrom):
        names = ", ".join(span(a.name) for a in node.names)
        return f"Takes {names} from the module {span('.' * node.level + (node.module or ''))}."
    if isinstance(node, (ast.With, ast.AsyncWith)):
        items = ", ".join(raw(i.context_expr) for i in node.items)
        return f"Uses {items} for the indented block and cleans it up automatically afterwards."
    if isinstance(node, ast.Try):
        return "Tries the indented block, so that errors in it can be handled."
    if isinstance(node, ast.Raise):
        return f"Raises an error: {raw(node.exc)}." if node.exc else "Raises the current error again."
    if isinstance(node, ast.Assert):
        return f"Stops with an error unless {describe(node.test)} (skipped when Python runs with -O)."
    simple = {ast.Break: "Exits the nearest loop immediately.",
              ast.Continue: "Skips to the next round of the loop.",
              ast.Pass: "Does nothing; a placeholder."}
    return simple.get(type(node), "A statement this explainer does not cover yet.")


def explain(code):
    """Return a list of Steps in line order. Raise ValueError if the code cannot be read."""
    code = code.replace("\r\n", "\n").replace("\r", "\n")
    if not code.strip():
        raise ValueError("Paste some Python code first.")
    if len(code) > MAX_CHARS:
        raise ValueError(f"Code is too long (limit {MAX_CHARS:,} characters).")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ValueError(f"Python cannot read this code. Line {exc.lineno}: {exc.msg}.") from None
    except (ValueError, RecursionError, MemoryError):
        raise ValueError("Python cannot read this code.") from None

    lines = code.split("\n")
    found, elifs = {}, set()
    try:
        for node in ast.walk(tree):
            if isinstance(node, ast.If) and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If):
                if lines[node.orelse[0].lineno - 1].lstrip().startswith("elif"):
                    elifs.add(node.orelse[0])
            if isinstance(node, ast.ExceptHandler):
                kind = f"a {raw(node.type)} error" if node.type else "any error"
                name = f", calling it {span(node.name)}" if node.name else ""
                found[node.lineno] = (node.body[0].lineno, f"If {kind} happens above, handles it here{name}.")
            elif isinstance(node, ast.stmt):
                body = getattr(node, "body", None)
                end = body[0].lineno if body else node.end_lineno + 1
                text = describe_statement(node)
                if node in elifs:
                    text = f"Otherwise, if {describe(node.test)}, runs this block."
                start = node.lineno
                if start in found:  # several statements on one line
                    found[start] = (max(found[start][0], end), found[start][1] + " Then: " + text)
                else:
                    found[start] = (end, text)
    except RecursionError:
        raise ValueError("This code is nested too deeply to explain.") from None

    keywords = {"else": "Runs this block when the condition or loop above did not take the other path.",
                "finally": "This block always runs, whether or not an error happened."}
    steps, covered_until = [], 0
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if number < covered_until or not stripped:
            continue
        if number in found:
            end, text = found[number]
            end = max(end, number + 1)  # one-line blocks such as "if x: y()"
            chunk = lines[number - 1:end - 1]
            while len(chunk) > 1 and (not chunk[-1].strip() or chunk[-1].lstrip().startswith(("#", "else", "finally"))):
                chunk.pop()
            steps.append(Step(number, "\n".join(chunk), text))
            covered_until = number + len(chunk)
        elif stripped.startswith("#"):
            steps.append(Step(number, line, "A comment: a note for people, ignored by Python."))
        elif stripped.startswith("@"):
            steps.append(Step(number, line, "A decorator that modifies the definition below it."))
        else:
            word = re.match(r"\w*", stripped)[0]
            if word in keywords:
                steps.append(Step(number, line, keywords[word]))
    return steps
