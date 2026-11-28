"""Quick reproducibility check (a few minutes on one CPU core).

Re-runs the headline comparison of the paper -- PHR-DRL-C (three trained policies) against
3GPP CHO at 60 km/h on the eight held-out test deployments -- with the released models, and
compares the result with the stored values in results/main.json (Table 5 of the paper).

    python quick_check.py            # 60 km/h
    python quick_check.py 120        # another speed (3, 30, 60 or 120)
"""
import sys, json, time
from evaluate import evaluate, by_speed, drl_factory, make_baseline, SEEDS
from names import TAG, MAIN_KEY

sp = int(sys.argv[1]) if len(sys.argv) > 1 else 60
stored = json.load(open("results/main.json"))
K = [("hof_per_min", "HOF /UE-min"), ("pp_ratio", "ping-pong"), ("interruption_ms_per_s", "interruption ms/UE-s"),
     ("thr_mbps", "throughput Mbps"), ("ho_latency_ms", "HO latency ms")]

t0 = time.time()
rows = []
for ms in (0, 1, 2):
    rows += evaluate(drl_factory(TAG["PHR-DRL-C"], ms), SEEDS, [sp], drl=True)
ours = by_speed(rows)[sp]
cho = by_speed(evaluate(lambda e: make_baseline("CHO", e), SEEDS, [sp]))[sp]

print(f"\nSpeed {sp} km/h, {len(SEEDS)} test deployments, PHR-DRL-C averaged over 3 trained policies\n")
print(f"{'metric':24s}{'PHR-DRL-C (now)':>18s}{'stored':>10s}{'CHO (now)':>12s}{'stored':>10s}")
ok = True
for k, lab in K:
    a, b = ours[k][0], stored[MAIN_KEY["PHR-DRL-C"]][str(sp)][k][0]
    c, d = cho[k][0], stored["CHO"][str(sp)][k][0]
    ok &= abs(a - b) < 1e-6 and abs(c - d) < 1e-6
    print(f"{lab:24s}{a:18.3f}{b:10.3f}{c:12.3f}{d:10.3f}")
print(f"\n{'MATCH: results reproduced exactly' if ok else 'DIFFERENT: see README, Determinism'}  ({time.time() - t0:.0f} s)")
