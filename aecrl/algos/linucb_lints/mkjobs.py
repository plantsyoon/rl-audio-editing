# writes jobs_grid.txt (pruned v2).
#  bandit feedback: full grid alpha/v x lambda; lambda 100/1000 (off-spec, exploratory) only seeds 0-2.
#  full feedback  : the learned theta (= online ridge) does not depend on alpha/v (they only change which arm is
#                   played, not what is updated), so alpha=1 / v=0.5 for all seeds; other alpha/v only seed 0
#                   (online-regret illustration + invariance check).
L = []
for fold in range(5):
    for seed in range(5):
        for fb in ("bandit", "full"):
            for lam in (0.1, 1, 10, 100, 1000):
                if lam >= 100 and seed >= 3:
                    continue
                for al in (0.1, 0.5, 1, 2):
                    if fb == "full" and al != 1 and seed != 0:
                        continue
                    L.append("--fold %d --mode ucb --feedback %s --alpha %g --lam %g --seed %d" % (fold, fb, al, lam, seed))
                for v in (0.1, 0.5, 1):
                    if fb == "full" and v != 0.5 and seed != 0:
                        continue
                    L.append("--fold %d --mode ts --feedback %s --v %g --lam %g --seed %d" % (fold, fb, v, lam, seed))
L.sort(key=lambda s: (" ts " not in s))
open("jobs_grid.txt", "w").write("\n".join(L) + "\n")
print(len(L))
