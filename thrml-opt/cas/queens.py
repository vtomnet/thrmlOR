from typing import List, Tuple

from lib import Experiment, vars


def build_experiment(n: int) -> Tuple[Experiment, Tuple]:
    columns = vars('x', n)
    
    exp = Experiment(num_states=n)
    exp.configure_solver(
        samples_per_iter=2048,
        steps_per_sample=8,
        n_restarts=6,
        penalty_ineq=200.0,
        print_metrics=False,
    )

    for i in range(n):
        for j in range(i + 1, n):
            exp.subject_to((columns[i] - columns[j]) ** 2 >= 1)
            offset_sq = (j - i) ** 2
            exp.subject_to(((columns[i] - columns[j]) ** 2 - offset_sq) ** 2 >= 1)

    exp.minimize(columns[0] - columns[0])
    return exp, columns


def count_conflicts(solution: List[int]) -> int:
    n = len(solution)
    conflicts = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_col = solution[i] == solution[j]
            same_diag = abs(solution[i] - solution[j]) == abs(i - j)
            if same_col or same_diag:
                conflicts += 1
    return conflicts


def print_board(solution: List[int]):
    n = len(solution)
    border = "╔" + "═" * (2 * n + 1) + "╗"
    print(border)
    for r in range(n):
        row = " ".join("Q" if c == solution[r] else "." for c in range(n))
        print(f"║ {row} ║")
    print("╚" + "═" * (2 * n + 1) + "╝")


def main():
    
    N = 8

    experiment, columns = build_experiment(N)
    experiment.configure_solver(print_metrics=True)

    solution = experiment.solve()
    assignment = [int(solution.variable_values[col.node.name]) for col in columns]

    print(solution)
    print_board(assignment)

    conflicts = count_conflicts(assignment)
    if conflicts == 0:
        print(f"✓ Valid {N}-Queens placement.")
    else:
        print(f"⚠ {conflicts} conflicts remain.")


if __name__ == "__main__":
    main()

