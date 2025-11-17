import matplotlib.pyplot as plt
import numpy as np

from lib import Experiment, Expression, vars

cities = np.array(
    [
        [0, 0],
        [3, -1],
        [6, 1],
        [2, 4],
        [0, 2],
        [1, 6],
        [3, 2],
    ],
    dtype=np.float32,
)

N = len(cities)
diff = cities[:, None, :] - cities[None, :, :]
dist = np.sqrt((diff**2).sum(axis=2))

route = vars("q", N)
experiment = Experiment(num_states=N)
experiment.configure_solver(
    penalty_ineq=2000.0,
    samples_per_iter=200,
    steps_per_sample=8,
    n_restarts=16,
    print_metrics=True,
)

for i in range(N):
    for j in range(i + 1, N):
        experiment.subject_to((route[i] - route[j]) ** 2 >= 1)


def delta(var: Expression, value: int) -> Expression:
    num = Expression.const(1.0)
    denom = 1.0
    for k in range(N):
        if k == value:
            continue
        num = num * (var - k)
        denom *= (value - k)
    return num / denom


cost = Expression.const(0.0)
for i in range(N):
    j = (i + 1) % N
    for a in range(N):
        da = delta(route[i], a)
        for b in range(N):
            weight = dist[a, b]
            if weight == 0:
                continue
            db = delta(route[j], b)
            cost = cost + Expression.const(float(weight)) * da * db

experiment.minimize(cost)

solution = experiment.solve()
tour = [int(solution.variable_values[var.node.name]) for var in route]
tour_cost = sum(float(dist[tour[i], tour[(i + 1) % N]]) for i in range(N))

print(solution)
print(f"Tour: {tour}")
print(f"Cost: {tour_cost:.2f}")
print("Order:", " -> ".join(str(c) for c in tour + [tour[0]]))

coords = cities[[*tour, tour[0]]]
plt.figure(figsize=(7, 5))
plt.plot(coords[:, 0], coords[:, 1], "o-", linewidth=2, markersize=9)
for idx, (x, y) in enumerate(cities):
    plt.text(x, y, f" {idx}", fontsize=11, ha="left")
plt.title(f"TSP Tour (cost={tour_cost:.2f})")
plt.axis("equal")
plt.grid(True, alpha=0.35)
plt.tight_layout()
plt.show()

