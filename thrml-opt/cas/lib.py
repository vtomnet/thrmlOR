import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union


# Ensure the project root (which contains thingy.py) is importable even when
# executing from the cas/ directory directly.
_CURRENT_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from thingy import solve as discrete_solver  # noqa: E402

Number = Union[int, float]

@dataclass
class Node:
    op: str                       # "const", "var", "add", "mul", ...
    children: List["Expression"] = None
    value: Optional[float] = None # for constants
    name: Optional[str] = None    # for variables

    def __post_init__(self):
        if self.children is None:
            self.children = []


class Expression:
    def __init__(self, node: Node):
        self.node = node

    # ----- factory methods -----
    @staticmethod
    def const(v: Number) -> "Expression":
        return Expression(Node(op="const", value=float(v)))

    @staticmethod
    def var(name: str) -> "Expression":
        return Expression(Node(op="var", name=name))

    # ----- internal helper -----
    def _coerce(self, other: Union["Expression", Number]) -> "Expression":
        if isinstance(other, Expression):
            return other
        return Expression.const(other)

    # ----- operator overloading -----
    def __add__(self, other: Union["Expression", Number]) -> "Expression":
        other = self._coerce(other)
        return Expression(Node(op="add", children=[self, other]))

    def __radd__(self, other: Union["Expression", Number]) -> "Expression":
        # handles number + Expr
        return self._coerce(other).__add__(self)

    def __mul__(self, other: Union["Expression", Number]) -> "Expression":
        other = self._coerce(other)
        return Expression(Node(op="mul", children=[self, other]))

    def __rmul__(self, other: Union["Expression", Number]) -> "Expression":
        return self._coerce(other).__mul__(self)

    def __sub__(self, other: Union["Expression", Number]) -> "Expression":
        other = self._coerce(other)
        return Expression(Node(op="sub", children=[self, other]))

    def __rsub__(self, other: Union["Expression", Number]) -> "Expression":
        # handles number - Expr
        return self._coerce(other).__sub__(self)

    def __truediv__(self, other: Union["Expression", Number]) -> "Expression":
        other = self._coerce(other)
        return Expression(Node(op="div", children=[self, other]))

    def __rtruediv__(self, other: Union["Expression", Number]) -> "Expression":
        # handles number / Expr
        return self._coerce(other).__truediv__(self)

    def __pow__(self, other: Union["Expression", Number]) -> "Expression":
        other = self._coerce(other)
        return Expression(Node(op="pow", children=[self, other]))

    def __rpow__(self, other: Union["Expression", Number]) -> "Expression":
        # handles number ** Expr
        return self._coerce(other).__pow__(self)

    def __neg__(self) -> "Expression":
        return Expression(Node(op="neg", children=[self]))


    # ----- evaluation on a numeric environment -----
    def eval(self, env: Dict[str, Number]) -> float:
        n = self.node
        if n.op == "const":
            return n.value
        if n.op == "var":
            return float(env[n.name])
        if n.op == "add":
            return n.children[0].eval(env) + n.children[1].eval(env)
        if n.op == "sub":
            return n.children[0].eval(env) - n.children[1].eval(env)
        if n.op == "mul":
            return n.children[0].eval(env) * n.children[1].eval(env)
        if n.op == "div":
            return n.children[0].eval(env) / n.children[1].eval(env)
        if n.op == "pow":
            return n.children[0].eval(env) ** n.children[1].eval(env)
        if n.op == "neg":
            return -n.children[0].eval(env)
        raise ValueError(f"Unknown op {n.op}")

    # ----- pretty-printing -----
    def __repr__(self) -> str:
        n = self.node
        if n.op == "const":
            return f"{n.value}"
        if n.op == "var":
            return n.name
        if n.op == "add":
            return f"({n.children[0]} + {n.children[1]})"
        if n.op == "sub":
            return f"({n.children[0]} - {n.children[1]})"
        if n.op == "mul":
            return f"({n.children[0]} * {n.children[1]})"
        if n.op == "div":
            return f"({n.children[0]} / {n.children[1]})"
        if n.op == "pow":
            return f"({n.children[0]} ** {n.children[1]})"
        if n.op == "neg":
            return f"(-{n.children[0]})"
        return f"<Expr op={n.op}>"

    # ----- comparison methods that return Statement objects -----
    def __eq__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, "==", other)

    def __ne__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, "!=", other)

    def __lt__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, "<", other)

    def __le__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, "<=", other)

    def __gt__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, ">", other)

    def __ge__(self, other: Union["Expression", Number]) -> "Statement":
        return Statement(self, ">=", other)

    def get_variables(self) -> set:
        """Extract all variable names from this expression."""
        variables = set()

        def _collect_vars(node: Node):
            if node.op == "var":
                variables.add(node.name)
            for child in node.children:
                _collect_vars(child.node)

        _collect_vars(self.node)
        return variables

    def to_lambda(self):
        """
        Generate a lambda function from this expression.

        Returns:
            A lambda function that takes the expression's variables as keyword arguments
            and returns the evaluated result.

        Example:
            expr = x + 2 * y
            f = expr.to_lambda()
            result = f(x=3, y=4)  # Returns 11
        """
        variables = sorted(self.get_variables())  # Sort for consistent parameter order

        def _generate_code(node: Node) -> str:
            """Generate Python code string for the expression tree."""
            if node.op == "const":
                return str(node.value)
            elif node.op == "var":
                return node.name
            elif node.op == "add":
                left = _generate_code(node.children[0].node)
                right = _generate_code(node.children[1].node)
                return f"({left} + {right})"
            elif node.op == "sub":
                left = _generate_code(node.children[0].node)
                right = _generate_code(node.children[1].node)
                return f"({left} - {right})"
            elif node.op == "mul":
                left = _generate_code(node.children[0].node)
                right = _generate_code(node.children[1].node)
                return f"({left} * {right})"
            elif node.op == "div":
                left = _generate_code(node.children[0].node)
                right = _generate_code(node.children[1].node)
                return f"({left} / {right})"
            elif node.op == "pow":
                left = _generate_code(node.children[0].node)
                right = _generate_code(node.children[1].node)
                return f"({left} ** {right})"
            elif node.op == "neg":
                child = _generate_code(node.children[0].node)
                return f"(-{child})"
            else:
                raise ValueError(f"Unknown op {node.op}")

        # Generate the expression code
        expr_code = _generate_code(self.node)

        # Create lambda function string
        if variables:
            lambda_str = f"lambda {', '.join(variables)}: {expr_code}"
        else:
            # No variables, just return the constant value
            lambda_str = f"lambda: {expr_code}"

        # Evaluate and return the lambda
        return eval(lambda_str)


class Statement:
    """A statement represents a comparison between two expressions."""

    def __init__(self, left: Union[Expression, Number], op: str, right: Union[Expression, Number]):
        # self.expr is Expression
        if op == "==":
            self.expr = left - right
            self.op = "=="
        elif op == "!=":
            self.expr = left - right
            self.op = "!="
        elif op == ">=":
            self.expr = right - left
            self.op = "<="
        elif op == "<=":
            self.expr = left - right
            self.op = "<="
        # XXX note: lt and gt aren't supported by solve() yet
        elif op == "<":
            self.expr = left - right
            self.op = "<"
        elif op == ">":
            self.expr = right - left
            self.op = ">"

    def __repr__(self) -> str:
        return f"({self.expr} {self.op} 0)"


def vars(names: str, count: Optional[int] = None) -> tuple:
    """
    Create multiple variables either from a space-separated list or by
    specifying a base name and count.

    Args:
        names: Space-separated variable names (e.g., "x y z") or a base
            name (e.g., "x") when ``count`` is provided.
        count: Optional number of variables to create using the base name.

    Returns:
        Tuple of Expr variables

    Example:
        x, y = vars('x y')
        a, b, c = vars('a b c')
        q0, q1, q2 = vars('q', 3)
    """
    if count is None:
        name_list = names.split()
    else:
        if count < 0:
            raise ValueError("count must be non-negative")
        base = names.strip()
        if not base:
            raise ValueError("Base name must be non-empty when count is provided.")
        name_list = [f"{base}{i}" for i in range(count)]
    return tuple(Expression.var(name) for name in name_list)


class Solution:
    def __init__(self, variable_values: Dict[str, float], energy: Optional[float] = None):
        """Initialize Solution with a dictionary of variable names to values."""
        self.variable_values = variable_values
        self.energy = energy

    def __getattr__(self, name: str) -> float:
        """Allow accessing variables as attributes (e.g., solution.x, solution.y)."""
        if name in self.variable_values:
            return self.variable_values[name]
        raise AttributeError(f"Solution has no variable '{name}'")

    def __repr__(self) -> str:
        """Return a readable representation of the solution."""
        if not self.variable_values:
            return "Solution(no variables)"

        var_strs = [f"{name}={value}" for name, value in sorted(self.variable_values.items())]
        if self.energy is None:
            return f"Solution({', '.join(var_strs)})"
        return f"Solution({', '.join(var_strs)}, energy={self.energy})"


def _make_expression_evaluator(expr: Expression, var_index: Dict[str, int]):
    """Create a callable f(x_array) -> float for the given expression."""
    variables = sorted(expr.get_variables())
    if not variables:
        constant_value = expr.eval({})

        def _constant_eval(_x):
            return constant_value

        return _constant_eval

    indices = [var_index[name] for name in variables]

    def _evaluate(x):
        env = {name: float(x[idx]) for name, idx in zip(variables, indices)}
        return expr.eval(env)

    return _evaluate


def real_solve(
    objective: Expression,
    constraints: List[Statement],
    operation: Optional[str],
    num_states: int = 10,
    solver_kwargs: Optional[Dict] = None,
) -> Tuple[Dict[str, float], float]:
    """
    Solve the symbolic optimization problem with the discrete THRML solver.

    Args:
        objective: Expression to optimize.
        constraints: List of Statement objects.
        operation: 'minimize' or 'maximize'.
        num_states: Number of discrete states each variable can take (0..num_states-1).
        solver_kwargs: Optional overrides forwarded to thingy.solve().

    Returns:
        (variables dict, best energy)
    """
    if operation not in ("minimize", "maximize"):
        raise ValueError("operation must be 'minimize' or 'maximize'")

    solver_kwargs = dict(solver_kwargs or {})

    variable_names = set(objective.get_variables())
    for constraint in constraints:
        variable_names.update(constraint.expr.get_variables())

    if not variable_names:
        raise ValueError("No variables found in objective/constraints.")

    ordered_vars = sorted(variable_names)
    var_index = {name: idx for idx, name in enumerate(ordered_vars)}

    objective_expr = objective if operation == "minimize" else (-objective)
    objective_fn = _make_expression_evaluator(objective_expr, var_index)

    hx = []
    gx = []
    for constraint in constraints:
        if constraint.op == "<=":
            hx.append(_make_expression_evaluator(constraint.expr, var_index))
        elif constraint.op == "==":
            gx.append(_make_expression_evaluator(constraint.expr, var_index))
        else:
            raise NotImplementedError(f"Constraint operation '{constraint.op}' is not supported yet.")

    solve_kwargs = dict(
        num_variables=len(ordered_vars),
        num_states=num_states,
        hx=hx,
        gx=gx,
        f=objective_fn,
    )
    solve_kwargs.update(solver_kwargs)

    assignment, energy = discrete_solver(**solve_kwargs)
    result = {name: int(assignment[var_index[name]]) for name in ordered_vars}
    return result, energy


class Experiment:
    def __init__(self, num_states: int = 10):
        self.objective = None
        self.constraints = []
        self.operation = None
        self.num_states = num_states
        self.solver_kwargs: Dict = {
            "samples_per_iter": 256,
            "steps_per_sample": 6,
            "n_restarts": 2,
            "print_metrics": False,
        }
        self.last_energy: Optional[float] = None

    def set_num_states(self, num_states: int):
        """Configure the number of discrete states each variable can take."""
        if num_states <= 0:
            raise ValueError("num_states must be positive.")
        self.num_states = num_states

    def configure_solver(self, **kwargs):
        """Set keyword arguments forwarded to thingy.solve()."""
        self.solver_kwargs.update(kwargs)

    def subject_to(self, constraint: Statement):
        self.constraints.append(constraint)

    def minimize(self, objective: Expression):
        self.objective = objective
        self.operation = 'minimize'

    def maximize(self, objective: Expression):
        self.objective = objective
        self.operation = 'maximize'

    def solve(self) -> Solution:
        """
        Solve the optimization problem and return a Solution.
        """
        if self.objective is None:
            raise ValueError("No objective function specified. Use minimize()/maximize() first.")

        result, energy = real_solve(
            self.objective,
            self.constraints,
            self.operation,
            num_states=self.num_states,
            solver_kwargs=self.solver_kwargs,
        )
        self.last_energy = energy
        return Solution(result, energy=energy)

    def __repr__(self) -> str:
        """Return a readable representation of the experiment."""
        objective_str = f"minimize {self.objective}" if self.objective else "no objective"

        if not self.constraints:
            constraints_str = "no constraints"
        else:
            constraints_str = f"{len(self.constraints)} constraint(s): " + ", ".join(str(c) for c in self.constraints)

        return f"Experiment({objective_str}, {constraints_str})"
