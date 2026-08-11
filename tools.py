import ast
import math
import operator


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
}

_ALLOWED_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _evaluate_node(node):
    if isinstance(node, ast.Expression):
        return _evaluate_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed.")

    if isinstance(node, ast.BinOp):
        operator_type = type(node.op)

        if operator_type not in _BINARY_OPERATORS:
            raise ValueError("Unsupported operator.")

        left = _evaluate_node(node.left)
        right = _evaluate_node(node.right)

        if operator_type is ast.Pow and abs(right) > 100:
            raise ValueError("Exponent is too large.")

        return _BINARY_OPERATORS[operator_type](left, right)

    if isinstance(node, ast.UnaryOp):
        operator_type = type(node.op)

        if operator_type not in _UNARY_OPERATORS:
            raise ValueError("Unsupported unary operator.")

        return _UNARY_OPERATORS[operator_type](
            _evaluate_node(node.operand)
        )

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]

        raise ValueError(f"Unknown name: {node.id}")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Unsupported function.")

        function_name = node.func.id

        if function_name not in _ALLOWED_FUNCTIONS:
            raise ValueError(f"Function not allowed: {function_name}")

        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")

        arguments = [_evaluate_node(arg) for arg in node.args]

        return _ALLOWED_FUNCTIONS[function_name](*arguments)

    raise ValueError("Unsupported expression.")


def calculator_tool(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    """

    expression = expression.strip()

    if not expression:
        return "Calculator error: empty expression."

    if len(expression) > 200:
        return "Calculator error: expression is too long."

    try:
        tree = ast.parse(expression, mode="eval")
        result = _evaluate_node(tree)

        return str(result)

    except Exception as exc:
        return f"Calculator error: {exc}"