"""Print the 10 census tables of stewaudit-lab (exact Fractions)."""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stewaudit_lab.core import (  # noqa: E402
    abstract_checks, base_rate_census, channel_selection_census,
    drift_census, inflation_census, normalisation_census,
    normalisation_noisy_census, overlap_probability,
    rest_task_baseline_ceiling, retention_census, split_census,
    three_level_census,
)


def main():
    print("== 1. Random-split subject overlap ==")
    for s, w in [(4, 4), (10, 20), (48, 10), (48, 100)]:
        p = overlap_probability(s, w, s * w // 2)
        print(f"subjects={s} windows/subject={w}: P(test window has kin in train)"
              f" = {float(p):.6f}")
    total, clean, full, hist = split_census()
    print(f"4x4 half splits: total={total} clean={clean} full-overlap={full} hist={hist}")

    print("\n== 2. Identity-only classifier, base-rate census ==")
    rows, balanced = base_rate_census()
    print(f"assignments={len(rows)} balanced-overall={len(balanced)}")
    print(f"max raw (balanced)={max(r[1] for r in balanced)}"
          f" mean raw (balanced)={sum(r[1] for r in balanced)/len(balanced)}"
          f" mean raw (all)={sum(r[1] for r in rows)/len(rows)}")

    print("\n== 3. Rest-vs-task baseline ceiling, 3-level ==")
    tl = three_level_census()
    print(f"grid={len(tl)} mean ceiling={sum(r[1] for r in tl)/len(tl)}"
          f" ceiling>=4/5: {sum(1 for r in tl if r[1] >= F(4,5))}/{len(tl)}")
    print(f"(1/2,1/4,1/4) ceiling={rest_task_baseline_ceiling((F(1,2),F(1,4),F(1,4)))}")

    print("\n== 4. Artefact vs cortical retention (additive model) ==")
    for a, c, ra, rc in retention_census():
        if a and c:
            print(f"art={a} cort={c}: retention art={ra} cort={rc} sum={ra+rc}")

    print("\n== 5. Test-set normalisation, clean feature ==")
    for pi, bal in normalisation_census():
        print(f"pi={pi}: balanced acc={bal}")

    print("\n== 6. Test-set vs calibration normalisation, noisy ==")
    for pi, bt, bc in normalisation_noisy_census():
        print(f"pi={pi}: test-norm={bt} calibration={bc}")

    print("\n== 7. Accuracy inflation decomposition ==")
    for loso, ov, acc, infl in inflation_census():
        print(f"LOSO={loso} overlap={ov}: random-split={acc} inflation={infl}")

    print("\n== 8. Drift vs label classifiability ==")
    for e, drift_acc, label_acc in drift_census():
        print(f"label effect={e}: early/late acc={drift_acc} label acc={label_acc}")

    print("\n== 9. Nested channel-selection stability (6 choose 2) ==")
    rows, exp_ov, p_same, p_disj = channel_selection_census()
    for s, p in rows:
        print(f"S={s}: P(all pick same pair | random) = {float(p):.3e}")
    print(f"E[overlap]={exp_ov} P(same)={p_same} P(disjoint)={p_disj}")

    print("\n== 10. Abstract arithmetic ==")
    for k, v in abstract_checks().items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
