import argparse
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
from rich.console import Console
from rich.panel import Panel

from thingy import solve


GRID_SIZE = 9
BOX_SIZE = 3
NUM_VARS = GRID_SIZE * GRID_SIZE
NUM_STATES = GRID_SIZE  # digits 1..9 encoded as states 0..8

DEFAULT_PUZZLE = """
530070000
600195000
098000060
800060003
400803001
700020006
060000280
000419005
000080079
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Solve 9x9 Sudoku puzzles using THRML-based discrete optimization."
    )
    parser.add_argument(
        "--puzzle",
        type=str,
        default=None,
        help="Inline puzzle description (81 chars). Use 0 or . for blanks.",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a text file containing a puzzle grid.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=8,
        help="Block-Gibbs steps per sample (default: 8).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=1536,
        help="Samples per restart/iteration (default: 1536).",
    )
    parser.add_argument(
        "--restarts",
        type=int,
        default=5,
        help="Number of random restarts (default: 5).",
    )
    parser.add_argument(
        "--penalty-ineq",
        type=float,
        default=500.0,
        help="Penalty weight for inequality violations (default: 500).",
    )
    parser.add_argument(
        "--penalty-eq",
        type=float,
        default=1500.0,
        help="Penalty weight for equality (given) violations (default: 1500).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress THRML timing table.",
    )
    return parser.parse_args()


def parse_puzzle_text(raw_text: str) -> np.ndarray:
    cells: List[int] = []
    for ch in raw_text:
        if ch in "0123456789.":
            cells.append(0 if ch in "0." else int(ch))
    if len(cells) != NUM_VARS:
        raise ValueError(
            f"Expected 81 digits/dots describing the grid, got {len(cells)} entries."
        )
    board = np.array(cells, dtype=np.int32).reshape(GRID_SIZE, GRID_SIZE)
    if np.any((board < 0) | (board > GRID_SIZE)):
        raise ValueError("Cells must be between 0 and 9.")
    return board


def load_puzzle(args: argparse.Namespace) -> np.ndarray:
    if args.file:
        text = Path(args.file).read_text()
    elif args.puzzle:
        text = args.puzzle
    else:
        text = DEFAULT_PUZZLE
    return parse_puzzle_text(text)


def format_board(board: np.ndarray, show_zero: bool = False) -> str:
    lines: List[str] = []
    for r in range(GRID_SIZE):
        if r % BOX_SIZE == 0:
            lines.append("+-------+-------+-------+")
        row_cells = []
        for c in range(GRID_SIZE):
            if c % BOX_SIZE == 0:
                row_cells.append("|")
            value = board[r, c]
            cell = str(value) if value != 0 or show_zero else "."
            row_cells.append(cell)
        row_cells.append("|")
        lines.append(" ".join(row_cells))
    lines.append("+-------+-------+-------+")
    return "\n".join(lines)


def compute_sudoku_edges() -> List[Tuple[int, int]]:
    edges = set()
    # Rows
    for r in range(GRID_SIZE):
        base = r * GRID_SIZE
        for c1 in range(GRID_SIZE):
            for c2 in range(c1 + 1, GRID_SIZE):
                edges.add((base + c1, base + c2))
    # Columns
    for c in range(GRID_SIZE):
        for r1 in range(GRID_SIZE):
            for r2 in range(r1 + 1, GRID_SIZE):
                edges.add((r1 * GRID_SIZE + c, r2 * GRID_SIZE + c))
    # Boxes
    for br in range(0, GRID_SIZE, BOX_SIZE):
        for bc in range(0, GRID_SIZE, BOX_SIZE):
            cells = [(r, c) for r in range(br, br + BOX_SIZE) for c in range(bc, bc + BOX_SIZE)]
            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    r1, c1 = cells[i]
                    r2, c2 = cells[j]
                    edges.add((r1 * GRID_SIZE + c1, r2 * GRID_SIZE + c2))
    return sorted(edges)


def build_clamp_values(board: np.ndarray) -> dict:
    flat = board.reshape(-1)
    clamp = {}
    for idx, value in enumerate(flat):
        if value > 0:
            clamp[idx] = int(value) - 1
    return clamp


def duplicate_penalty(x: np.ndarray) -> float:
    grid = x.reshape(GRID_SIZE, GRID_SIZE) + 1  # map states to digits

    def pair_conflicts(values: np.ndarray) -> int:
        uniques, counts = np.unique(values, return_counts=True)
        return int(np.sum(counts * (counts - 1) // 2))

    penalty = 0
    for i in range(GRID_SIZE):
        penalty += pair_conflicts(grid[i, :])
        penalty += pair_conflicts(grid[:, i])
    for br in range(0, GRID_SIZE, BOX_SIZE):
        for bc in range(0, GRID_SIZE, BOX_SIZE):
            block = grid[br : br + BOX_SIZE, bc : bc + BOX_SIZE].reshape(-1)
            penalty += pair_conflicts(block)
    return float(penalty)


def decode_assignment(solution: Sequence[int]) -> np.ndarray:
    arr = np.array(solution, dtype=np.int32).reshape(GRID_SIZE, GRID_SIZE)
    return arr + 1


def validate_solution(puzzle: np.ndarray, solved: np.ndarray) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    # Givens
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            given = puzzle[r, c]
            if given and solved[r, c] != given:
                errors.append(
                    f"Cell ({r+1},{c+1}) should be {given} but solver produced {solved[r, c]}"
                )
    digits = np.arange(1, GRID_SIZE + 1)
    for r in range(GRID_SIZE):
        if not np.array_equal(np.sort(solved[r, :]), digits):
            errors.append(f"Row {r+1} is not a permutation of 1..9.")
    for c in range(GRID_SIZE):
        if not np.array_equal(np.sort(solved[:, c]), digits):
            errors.append(f"Column {c+1} is not a permutation of 1..9.")
    for br in range(0, GRID_SIZE, BOX_SIZE):
        for bc in range(0, GRID_SIZE, BOX_SIZE):
            block = np.sort(
                solved[br : br + BOX_SIZE, bc : bc + BOX_SIZE].reshape(-1)
            )
            if not np.array_equal(block, digits):
                errors.append(
                    f"Box ({br//BOX_SIZE+1},{bc//BOX_SIZE+1}) is not a permutation of 1..9."
                )
    return (len(errors) == 0), errors


def main():
    args = parse_args()
    console = Console()
    puzzle = load_puzzle(args)

    console.print(Panel.fit("Given Puzzle", border_style="cyan"))
    console.print(format_board(puzzle))

    edges = compute_sudoku_edges()
    clamp = build_clamp_values(puzzle)

    console.print(
        Panel.fit(
            f"Variables: {NUM_VARS} | Edges: {len(edges)} | Clamped: {len(clamp)}",
            border_style="magenta",
        )
    )

    solution, energy = solve(
        num_variables=NUM_VARS,
        num_states=NUM_STATES,
        hx=[],                         # no generic constraints (fast path)
        gx=[],                         # no generic equalities (use clamp instead)
        f=None,                        # no objective; rely on pairwise factors
        edge_list=edges,
        clamp_values=clamp,
        same_value_penalty=-4.0,       # penalize equal digits on connected cells
        steps_per_sample=max(4, args.steps),
        samples_per_iter=max(512, args.samples),
        n_restarts=args.restarts,
        print_metrics=not args.quiet,
    )

    solved_board = decode_assignment(solution)
    valid, errors = validate_solution(puzzle, solved_board)

    console.print(Panel.fit(f"Solved (Energy {energy:.3f})", border_style="green"))
    console.print(format_board(solved_board, show_zero=True))

    if valid:
        console.print("[bold green]✓ Sudoku solved successfully![/bold green]")
    else:
        console.print("[bold yellow]⚠ Solver did not satisfy all constraints[/bold yellow]")
        for err in errors:
            console.print(f" - {err}")


if __name__ == "__main__":
    main()

