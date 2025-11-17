from lib import Experiment, vars

x, y = vars('x y')

C = Experiment()

C.configure_solver(print_metrics=True, rng_seed=42)

C.subject_to(x + y >= 5)
C.subject_to(x == y)
C.minimize(x**2 + y**2)

s = C.solve()

print(C, s, sep='\n')

if s.x == 3 and s.y == 3:
    print("✓ Reached expected optimum (3, 3)")
else:
    print(f"⚠ Solver returned {s} (energy={s.energy})")
