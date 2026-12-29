"""Exact arithmetic.  Small neural nets are bad at sums, so the agent uses this."""
from __future__ import annotations

import ast
import math
import operator
import re


class CalcError(ValueError):
    pass


def _factorial(n):
    if n != int(n) or not 0 <= n <= 2000:
        raise CalcError("Factorial works for whole numbers from 0 to 2000.")
    return math.factorial(int(n))


def _power(base, exponent):
    if isinstance(base, int) and isinstance(exponent, int) and exponent > 0:
        if abs(base) > 1 and base.bit_length() * exponent > 200_000:
            raise CalcError("That number is too big.")
    elif abs(exponent) > 10_000:
        raise CalcError("That number is too big.")
    result = base ** exponent
    if isinstance(result, complex):
        raise CalcError("That has no real answer.")
    return result


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: _power,
}
_FUNCTIONS = {
    "sqrt": math.sqrt, "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "log": math.log, "ln": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "sin": lambda d: math.sin(math.radians(d)), "cos": lambda d: math.cos(math.radians(d)),
    "tan": lambda d: math.tan(math.radians(d)), "min": min, "max": max, "factorial": _factorial,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def _walk(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Mult) and isinstance(left, int) and isinstance(right, int):
            if left.bit_length() + right.bit_length() > 200_000:
                raise CalcError("That number is too big.")
        return _BINARY[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _walk(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
            and not node.keywords and len(node.args) <= 8):
        return _FUNCTIONS[node.func.id](*[_walk(a) for a in node.args])
    raise CalcError("I can only do arithmetic.")


def evaluate(expression: str):
    if len(expression) > 200:
        raise CalcError("That sum is too long.")
    try:
        return _walk(ast.parse(expression.strip(), mode="eval").body)
    except CalcError:
        raise
    except ZeroDivisionError as error:
        raise CalcError("Dividing by zero is not possible.") from error
    except (OverflowError, MemoryError) as error:
        raise CalcError("That number is too big.") from error
    except (SyntaxError, ValueError, TypeError, RecursionError) as error:
        if "math domain error" in str(error).lower():
            raise CalcError("That is outside the real math domain (for example, sqrt or log of a negative number).") from error
        raise CalcError("I could not understand that sum.") from error


def format_number(value) -> str:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "undefined"
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.10g}"
    if value.bit_length() > 120:  # very large whole numbers: scientific form
        digits = int((value.bit_length() - 1) * math.log10(2))
        leading = abs(value) // 10 ** max(0, digits - 9)
        text = str(leading)
        exponent = digits - 9 + len(text) - 1
        return f"{'-' if value < 0 else ''}{text[0]}.{text[1:8]}e+{exponent} (rounded)"
    return str(value)


def expression_from(text: str) -> tuple[str, str] | None:
    """Turn 'what is 15% of 200?' into ('(15/100)*200', '').  None if not a sum."""
    t = text.strip().lower().rstrip("?=. ")
    t = re.sub(r"^(please )?(what is|what's|whats|calculate|compute|calc|solve|evaluate|how much is)\s*:?\s*", "", t)
    t = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", t)  # 1,000 and 1,00,000
    share = re.fullmatch(r"(.+?) is what (?:percent|percentage|%) of (.+)", t)
    if share:
        return f"(({share[1]})/({share[2]}))*100", "%"
    share = re.fullmatch(r"what (?:percent|percentage|%) of (.+?) is (.+)", t)
    if share:
        return f"(({share[2]})/({share[1]}))*100", "%"
    t = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)\s+of\s+", r"(\1/100)*", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%(?!\s*[\d(])", r"(\1/100)", t)
    t = re.sub(r"(?:the )?square root of\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    t = re.sub(r"(?:the )?cube root of\s*(\d+(?:\.\d+)?)", r"(\1)**(1/3)", t)
    t = re.sub(r"(\d+)\s*!", r"factorial(\1)", t)
    bare_fns = r"sqrt|abs|round|floor|ceil|log10|log2|log|ln|exp|sin|cos|tan|factorial"
    t = re.sub(rf"\b({bare_fns})\s+(-?\d+(?:\.\d+)?)", r"\1(\2)", t)
    for phrase, symbol in (
        (r"\bto the power(?: of)?\b", "**"), (r"\braised to\b", "**"), (r"\bmultiplied by\b", "*"),
        (r"\bdivided by\b", "/"), (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"),
        (r"\bmod(?:ulo)?\b", "%"), (r"\bsquared\b", "**2"), (r"\bcubed\b", "**3"),
    ):
        t = re.sub(phrase, symbol, t)
    t = re.sub(r"(?<=[\d)])\s*(?:x|\u00d7|into)\s*(?=[\d(])", "*", t)
    t = t.replace("\u00d7", "*").replace("\u00f7", "/").replace("^", "**").replace("\u2212", "-")
    names = "|".join(sorted(list(_FUNCTIONS) + list(_CONSTANTS), key=len, reverse=True))
    stripped = re.sub(rf"\b({names})\b", "", t)
    if not re.fullmatch(r"[\d\s+\-*/%().,]+", stripped or " "):
        return None
    has_work = re.search(rf"\b({names})\b|[\d)]\s*(\*\*|[+\-*/%])\s*[\d(a-z\-]", t)
    if not has_work or not re.search(r"\d|\bpi\b", t):
        return None
    return t.strip(), ""
