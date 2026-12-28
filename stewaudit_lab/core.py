"""Exact rational census of EEG workload-classifier auditing pitfalls.

Inspired by arXiv:2612.40910 (abstract only). All models/numbers here are
this lab's own formalisation, not a reproduction of the paper.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb

F = Fraction


# --- 1. Split leakage: random window split vs leave-one-subject-out ---
def overlap_probability(subjects, windows_per_subject, train_size):
    """P(a given test window has >=1 same-subject window in train),
    random split of subjects*windows_per_subject windows, train_size train.
    Condition on the window being in test; remaining train slots are drawn
    from the other N-1 windows, of which windows_per_subject-1 are kin."""
    n = subjects * windows_per_subject
    kin = windows_per_subject - 1
    others = n - 1 - kin
    # P(no kin in train) = C(others, train_size)/C(n-1, train_size)
    if train_size > others:
        return F(1)
    return 1 - F(comb(others, train_size), comb(n - 1, train_size))


def split_census(subjects=4, windows_per_subject=4):
    """Enumerate all half/half window splits; count subject overlap."""
    n = subjects * windows_per_subject
    half = n // 2
    total = clean = full_overlap = 0
    overlap_hist = {}
    for train in combinations(range(n), half):
        train_subj = {i // windows_per_subject for i in train}
        test_subj = {i // windows_per_subject for i in range(n) if i not in set(train)}
        ov = len(train_subj & test_subj)
        overlap_hist[ov] = overlap_hist.get(ov, 0) + 1
        total += 1
        if ov == 0:
            clean += 1
        if ov == subjects:
            full_overlap += 1
    return total, clean, full_overlap, overlap_hist


# --- 2. Identity-only classifier under subject base-rate skew ---
def identity_only_accuracy(task_rates):
    """Classifier knows subject identity only, predicts each subject's
    majority class. task_rates: per-subject P(task). Balanced accuracy
    and raw accuracy, exact."""
    s = len(task_rates)
    # raw accuracy: mean of max(rate, 1-rate)
    raw = sum(max(r, 1 - r) for r in task_rates) / s
    # sensitivity: subjects predicted task contribute their task mass
    task_mass = sum(task_rates) / s
    rest_mass = 1 - task_mass
    tp = sum((r for r in task_rates if r > F(1, 2)), F(0)) / s
    tn = sum((1 - r for r in task_rates if r < F(1, 2)), F(0)) / s
    # ties (rate=1/2) predict rest by convention: counted in tn? rate<1/2 excludes;
    # add tie subjects as rest predictions
    tn += sum((1 - r for r in task_rates if r == F(1, 2)), F(0)) / s
    sens = tp / task_mass if task_mass else F(0)
    spec = tn / rest_mass if rest_mass else F(0)
    return raw, (sens + spec) / 2


def base_rate_census(subjects=4, rates=(F(1, 4), F(1, 2), F(3, 4))):
    """All assignments of per-subject task rates; identity-only accuracy.
    Also restrict to perfectly balanced overall (mean rate = 1/2)."""
    rows = []
    for assign in product(rates, repeat=subjects):
        raw, bal = identity_only_accuracy(assign)
        rows.append((assign, raw, bal))
    balanced = [r for r in rows if sum(r[0]) / subjects == F(1, 2)]
    return rows, balanced


# --- 3. Rest-vs-task baseline vs three-level workload ---
def rest_task_baseline_ceiling(class_props):
    """Labels (rest, low, high). A classifier that only knows rest-vs-task
    (perfectly) and guesses the majority workload level: exact accuracy.
    Compare with chance and with a true 3-level classifier ceiling 1."""
    rest, low, high = class_props
    return rest + max(low, high)


def three_level_census(step=F(1, 10)):
    """Grid of (rest, low, high) proportions; baseline ceiling stats."""
    vals = [step * i for i in range(int(1 / step) + 1)]
    rows = []
    for rest in vals:
        for low in vals:
            high = 1 - rest - low
            if high < 0:
                continue
            rows.append(((rest, low, high), rest_task_baseline_ceiling((rest, low, high))))
    return rows


# --- 4. Artefact vs cortical feature retention ---
def retention_census(strengths=(F(0), F(1, 4), F(1, 2), F(3, 4), F(1))):
    """Above-chance accuracy a = (s_art + s_cort)/2 style additive model:
    full acc = 1/2 + (a_art + a_cort)/2 where a_* in strengths are
    above-chance contributions. Retention of a group alone =
    (acc_group - 1/2)/(acc_full - 1/2). Census over contribution pairs."""
    rows = []
    for a_art in strengths:
        for a_cort in strengths:
            if a_art + a_cort == 0:
                continue
            rows.append((a_art, a_cort,
                         a_art / (a_art + a_cort),
                         a_cort / (a_art + a_cort)))
    return rows


# --- 5. Per-subject normalisation using test statistics + balance ---
def normalisation_census():
    """Discrete feature: rest windows at 0, task windows at 2 (perfectly
    separable). Classifier threshold learned on train centred at 1.
    Per-subject test-set normalisation subtracts test mean mu(pi)=2*pi
    where pi = task proportion in test; threshold stays at 1-mu_train
    with mu_train=1 (50/50 train). Balanced accuracy vs pi, exact.
    Calibration normalisation subtracts rest mean 0: unaffected."""
    rows = []
    for pi_num in range(0, 11):
        pi = F(pi_num, 10)
        mu_test = 2 * pi
        # normalised values: rest -> -mu_test, task -> 2-mu_test
        # threshold 0 (train-centred: values -1/+1, threshold 0)
        rest_ok = F(1) if -mu_test < 0 else F(0)   # pi>0
        task_ok = F(1) if 2 - mu_test > 0 else F(0)  # pi<1
        # ties at pi=0 (rest=0) / pi=1 (task=0): predict rest on tie
        if pi == 0:
            rest_ok = F(1)
        if pi == 1:
            task_ok = F(0)
        bal = (rest_ok + task_ok) / 2
        rows.append((pi, bal))
    return rows


def normalisation_noisy_census():
    """Noisy version: rest feature in {0,1/4,1/2,3/4,1}, task in {1,5/4,3/2,7/4,2},
    each value prob 1/5 within class (means 1/2 and 3/2).
    Train 50/50 threshold raw>1. Test-set normalisation shifts the
    effective raw threshold to mu(pi)=1/2+pi; calibration (rest-mean)
    normalisation keeps raw>1 for every pi. Balanced accuracy exact."""
    rows = []
    for pi_num in range(0, 11):
        pi = F(pi_num, 10)
        def bal(thr):
            spec = sum((F(1, 5) for v in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)) if not v > thr), F(0))
            sens = sum((F(1, 5) for v in (F(1), F(5, 4), F(3, 2), F(7, 4), F(2)) if v > thr), F(0))
            return (sens + spec) / 2
        rows.append((pi, bal(F(1, 2) + pi), bal(F(1))))
    return rows


# --- 6. Identity identification: chance, information, window scaling ---
def identity_chance(subjects=48):
    return F(1, subjects)


def identity_accuracy_model(subjects, per_window_match):
    """Toy: window carries identity bits; classifier correct iff all
    k independent identity cues match... kept simple: accuracy =
    chance + (1-chance)*q where q = fraction of identity signal retained."""
    return identity_chance(subjects) + (1 - identity_chance(subjects)) * per_window_match


# --- 7. Accuracy inflation decomposition ---
def inflation_census(loso_accs=(F(3, 4), F(39, 50), F(4, 5)),
                     overlaps=(F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(1)),
                     memorised_acc=F(99, 100)):
    """Random-split accuracy = overlap*memorised + (1-overlap)*loso.
    Census of inflation over LOSO."""
    rows = []
    for loso in loso_accs:
        for ov in overlaps:
            acc = ov * memorised_acc + (1 - ov) * loso
            rows.append((loso, ov, acc, acc - loso))
    return rows


# --- 8. Drift / time-split classifiability ---
def drift_census():
    """Feature drifts linearly: value = t + label_effect, t in {0,1,2,3}
    (quarters of recording), label effect e in {0, 1/2, 1, 2}.
    Best threshold classifier for early-vs-late (t<2 vs t>=2) ignoring
    label, and for label ignoring time: exact accuracies (uniform cells)."""
    rows = []
    for e in (F(0), F(1, 2), F(1), F(2), F(4)):
        cells = [(t, lab, t + e * lab) for t in range(4) for lab in (0, 1)]
        def best_acc(key):
            vals = sorted({c[2] for c in cells})
            thresholds = [vals[0] - 1] + [(a + b) / 2 for a, b in zip(vals, vals[1:])] + [vals[-1] + 1]
            best = F(0)
            for thr in thresholds:
                for flip in (False, True):
                    correct = 0
                    for t, lab, v in cells:
                        pred = 1 if v > thr else 0
                        if flip:
                            pred = 1 - pred
                        if pred == key(t, lab):
                            correct += 1
                    best = max(best, F(correct, len(cells)))
            return best
        rows.append((e, best_acc(lambda t, lab: 1 if t >= 2 else 0),
                     best_acc(lambda t, lab: lab)))
    return rows


# --- 9. Nested channel selection stability ---
def channel_selection_census(channels=6, pick=2):
    """Each held-out subject picks `pick` channels by nested selection.
    If selection were random per subject, P(all S subjects pick the same
    set) = C(channels,pick)^(1-S). Census S=2..48 exact + expected
    pairwise overlap of two random picks."""
    sets = comb(channels, pick)
    rows = [(s, F(1, sets ** (s - 1))) for s in (2, 3, 4, 6, 8, 12, 24, 48)]
    # E[overlap] two random k-subsets of n = k^2/n
    exp_overlap = F(pick * pick, channels)
    # P(identical) and P(disjoint) for two picks
    p_same = F(1, sets)
    p_disjoint = F(comb(channels - pick, pick), sets) if channels - pick >= pick else F(0)
    return rows, exp_overlap, p_same, p_disjoint


# --- 10. Abstract arithmetic checks ---
def abstract_checks():
    return {
        "loso_drop_points": (F(6, 100), F(17, 100)),
        "loso_range": (F(75, 100), F(78, 100)),
        "random_split_implied": (F(75, 100) + F(6, 100), F(78, 100) + F(17, 100)),
        "identity_acc": F(96, 100),
        "identity_chance_48": F(1, 48),
        "identity_lift": F(96, 100) / F(1, 48),
        "three_level_random": (F(71, 100), F(80, 100)),
        "three_level_chance": F(1, 3),
        "artefact_retention": (F(79, 100), F(94, 100)),
        "cortical_retention": (F(64, 100), F(65, 100)),
        "drift_acc": F(53, 100),
        "drift_above_chance": F(53, 100) - F(1, 2),
        "balance_drop": (F(5, 100), F(6, 100)),
        "calibration_seconds": 30,
        "window_seconds": 2,
        "calibration_windows": 15,
    }
