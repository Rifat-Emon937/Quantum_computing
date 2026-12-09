# EEE 6516 midterm assignment -- Family S: superdense coding over a
# weakly entangled pair.  Student ID 0426062413.
# Structure follows assignment_skeleton.py (S. M. Choudhury, 2026); the
# encoding/decoding follows Simulation 4.5 of the Chapter 4 handout.

"""Superdense coding with |R_a> = cos(a)|00> + sin(a)|11>.

Run with:   python midterm.py

Keep eee6516_helpers.py in the same folder.  The script prints every
number used in the report and writes the figures to ./figures/.
Every bit string is reported in textbook order (qubit 0 leftmost):
counts are converted with hp.to_textbook (inside hp.run_counts) and
state vectors with Statevector.reverse_qargs().
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                  # write figures to files
import matplotlib.pyplot as plt         # noqa: E402
from qiskit import QuantumCircuit       # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

import eee6516_helpers as hp           # noqa: E402

# ---- 1. Personal parameters (copied exactly from the issued table) ----
STUDENT_ID = "0426062413"
FAMILY = "S"                       # superdense coding
PARAMS = {"alpha": np.pi / 10, "message": "01"}
SHOTS = 2000                       # issued N
SEED = 95302                       # issued seed (first run)
P_ERR = 0.02                       # issued error rate p

ALPHA = PARAMS["alpha"]
MSG = PARAMS["message"]
MESSAGES = ("00", "01", "10", "11")
FIGDIR = "figures"


# ---------------------------------------------------------------- seeds
class SeedCounter:
    """Issued seed for the first run, +1 for every further run."""

    def __init__(self, first):
        self.next = first

    def take(self, label):
        s = self.next
        self.next += 1
        print(f"    [run '{label}': seed {s}]")
        return s


# --------------------------------------------------------------- circuit
def build_circuit(alpha=ALPHA, message=MSG, measure=True):
    """Prepare |R_alpha>, encode `message` (b0 b1), decode.

    Preparation: Ry(2 alpha) on qubit 0, then CNOT 0->1.
    Encoding (Alice, qubit 0): X^b1 first, then Z^b0.
    Decoding (Bob): CNOT 0->1, then H on qubit 0; measure q0 -> c0,
    q1 -> c1, so the textbook string is b0 b1.
    Only the gates that are needed are applied (no identity padding),
    so the noise model sees exactly these gates.
    """
    b0, b1 = message
    qc = QuantumCircuit(2, 2 if measure else 0)
    qc.ry(2 * alpha, 0)          # cos(a)|0> + sin(a)|1>  on qubit 0
    qc.cx(0, 1)                  # cos(a)|00> + sin(a)|11>
    qc.barrier()
    if b1 == "1":
        qc.x(0)                  # Alice: X^b1
    if b0 == "1":
        qc.z(0)                  # Alice: Z^b0
    qc.barrier()
    qc.cx(0, 1)                  # Bob: Bell measurement
    qc.h(0)
    if measure:
        qc.measure([0, 1], [0, 1])
    return qc


def strip_barriers(qc):
    """Copy of qc without barriers (for exact_probabilities)."""
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name != "barrier":
            out.append(inst)
    return out


# ----------------------------------------------------------- predictions
def p_success(alpha):
    """Task 1: P(decoded = sent) = (1 + sin 2a)/2 for every message."""
    return 0.5 * (1.0 + np.sin(2 * alpha))


def predicted_distribution(alpha, message):
    """Task 1: decoded strings -> probability (textbook order).

    The sent string b0 b1 occurs with (1 + sin 2a)/2; the only wrong
    string is (1-b0) b1 (b0 flipped) with (1 - sin 2a)/2.
    """
    b0, b1 = message
    wrong = ("1" if b0 == "0" else "0") + b1
    ps = p_success(alpha)
    dist = {message: ps, wrong: 1.0 - ps}
    return {k: v for k, v in sorted(dist.items()) if v > 1e-12}


def p_success_noisy_model(alpha, r):
    """Hand model for message 01 under the course noise (Ry,CX,X,CX,H).

    An error in CX(prep), X or CX(decode) leaves Bob a uniform result
    (1/4); an error in Ry or H alone gives 1/2; no error gives P_s.
    """
    ps = p_success(alpha)
    q = 1 - (1 - r) ** 3
    return (1 - q) * ((1 - r) ** 2 * ps + (1 - (1 - r) ** 2) * 0.5) \
        + q * 0.25


def predictions():
    print("\n=== Task 1: predictions (typed-in formulas) ===")
    c, s = np.cos(ALPHA), np.sin(ALPHA)
    print(f"alpha = pi/10 = {ALPHA:.6f} rad, cos a = {c:.6f}, "
          f"sin a = {s:.6f}, sin 2a = {np.sin(2 * ALPHA):.6f}")
    print(f"|R_a> = {(c + s) / np.sqrt(2):.6f}|Phi+> + "
          f"{(c - s) / np.sqrt(2):.6f}|Phi->")
    for m in MESSAGES:
        print(f"  message {m}: predicted {fmt(predicted_distribution(ALPHA, m))}")
    ps = p_success(ALPHA)
    print(f"P_success(alpha) = {ps:.6f}, P_wrong = {1 - ps:.6f}, "
          f"SE at N={SHOTS}: {hp.se_probability(ps, SHOTS):.6f}")
    for lab, a in alpha_scan_points():
        print(f"  P_success({lab}) = {p_success(a):.6f}")


def alpha_scan_points():
    return [("0", 0.0), ("pi/10", ALPHA), ("pi/4", np.pi / 4),
            ("2pi/5", np.pi / 2 - ALPHA), ("pi/2", np.pi / 2)]


def fmt(d, nd=4):
    return "{" + ", ".join(f"{k}: {v:.{nd}f}" for k, v in d.items()) + "}"


# ----------------------------------------------------------- exact check
def exact_check():
    print("\n=== Task 2: exact check with Statevector (textbook order) ===")
    prep = QuantumCircuit(2)
    prep.ry(2 * ALPHA, 0)
    prep.cx(0, 1)
    amps = Statevector(prep).reverse_qargs().data   # index = q0 q1
    print("prepared state (|00>,|01>,|10>,|11>):",
          np.array2string(amps.real, precision=6, suppress_small=True))
    print(f"  expected cos a, 0, 0, sin a = {np.cos(ALPHA):.6f}, 0, 0, "
          f"{np.sin(ALPHA):.6f}")
    worst = 0.0
    for m in MESSAGES:
        sv = Statevector(build_circuit(ALPHA, m, measure=False))
        probs = {k: float(v) for k, v in
                 sv.reverse_qargs().probabilities_dict().items() if v > 1e-12}
        pred = predicted_distribution(ALPHA, m)
        dev = max(abs(probs.get(k, 0) - pred.get(k, 0))
                  for k in set(probs) | set(pred))
        worst = max(worst, dev)
        print(f"  message {m}: Statevector {fmt(probs, 6)}  "
              f"max |diff| = {dev:.1e}")
    print(f"largest deviation from prediction: {worst:.1e}")
    print("\nCircuit for the issued message (Qiskit drawing, qubit 0 on top):")
    qc = build_circuit(ALPHA, MSG)
    print(qc.draw(output="text"))
    try:
        fig = qc.draw(output="mpl", fold=-1, scale=0.8)
        fig.savefig(os.path.join(FIGDIR, "circuit.pdf"), bbox_inches="tight")
        plt.close(fig)
    except Exception as err:                       # drawer optional
        print("  (mpl circuit drawing skipped:", err, ")")


# ------------------------------------------------------------- sampling
def report_run(counts, alpha, message, label):
    pred = predicted_distribution(alpha, message)
    freq = hp.probabilities(counts)
    print(f"  {label}: counts {counts}")
    for k in sorted(set(counts) | set(pred)):
        p = pred.get(k, 0.0)
        est = freq.get(k, 0.0)
        se = hp.se_probability(p, SHOTS)
        z = hp.z_score(est, p, se)
        ztxt = f"z = {z:+.2f}" if se > 0 else "SE = 0 (exact)"
        print(f"     {k}: freq {est:.4f}  pred {p:.4f}  SE {se:.4f}  {ztxt}")
    ps = pred.get(message, 0.0)
    est = freq.get(message, 0.0)
    se = hp.se_probability(ps, SHOTS)
    return est, se, ps


def sampled_run(seeds):
    print(f"\n=== Task 3a: four messages, N = {SHOTS}, alpha = pi/10 ===")
    zs = []
    for m in MESSAGES:
        c = hp.run_counts(build_circuit(ALPHA, m), SHOTS,
                          seeds.take(f"message {m}"))
        est, se, ps = report_run(c, ALPHA, m, f"message {m}")
        print(f"     -> P_success = {est:.4f} +/- {se:.4f} "
              f"(pred {ps:.4f}, z = {hp.z_score(est, ps, se):+.2f})")
        zs.append(abs(hp.z_score(est, ps, se)))

    print(f"\n=== Task 3b: message {MSG} at five alphas, N = {SHOTS} ===")
    scan = []
    for lab, a in alpha_scan_points():
        c = hp.run_counts(build_circuit(a, MSG), SHOTS,
                          seeds.take(f"alpha {lab}"))
        est, se, ps = report_run(c, a, MSG, f"alpha = {lab}")
        z = hp.z_score(est, ps, se)
        extra = (f"z = {z:+.2f}" if se > 0 else
                 f"SE = 0: all {SHOTS} shots must give {MSG}; "
                 f"observed {c.get(MSG, 0)}")
        print(f"     -> P_success = {est:.4f} +/- {se:.4f} "
              f"(pred {ps:.4f}, {extra})")
        if se > 0:
            zs.append(abs(z))
        scan.append((a, est, se))
    print(f"  largest |z| over the {len(zs)} runs with 0 < P < 1: "
          f"{max(zs):.2f}")
    # symmetry alpha <-> pi/2 - alpha: difference and its combined SE
    for i, j, lab in ((1, 3, "pi/10 vs 2pi/5"), (0, 4, "0 vs pi/2")):
        d = scan[j][1] - scan[i][1]
        print(f"  symmetry {lab}: difference {d:.4f} +/- "
              f"{hp.se_sum(scan[i][2], scan[j][2]):.4f}")
    return scan


def plot_alpha_scan(scan, ax):
    a = np.linspace(0, np.pi / 2, 300)
    ax.plot(a, p_success(a), "-", color="#1f5fa8", lw=1.4,
            label=r"prediction $(1+\sin 2\alpha)/2$")
    x, y, e = zip(*scan)
    ax.errorbar(x, y, yerr=e, fmt="o", ms=4, color="#c0392b", capsize=3,
                label=f"sampled, $N={SHOTS}$")
    ax.set_xticks([0, np.pi / 10, np.pi / 4, 2 * np.pi / 5, np.pi / 2])
    ax.set_xticklabels(["0", r"$\frac{\pi}{10}$", r"$\frac{\pi}{4}$",
                        r"$\frac{2\pi}{5}$", r"$\frac{\pi}{2}$"])
    ax.set_xlabel(r"resource angle $\alpha$")
    ax.set_ylabel(f"$P$(decode {MSG})")
    ax.set_ylim(0.45, 1.05)
    ax.legend(fontsize=7, loc="lower center")
    ax.set_title("(a) success vs. entanglement", fontsize=9)


# ------------------------------------------------------ error against N
def error_against_shots(seeds, ax):
    print(f"\n=== Task 3c: error against N (message {MSG}, alpha = pi/10) ===")
    ps = p_success(ALPHA)
    ns = [100, 1000, 10000]
    errs = []
    for n in ns:
        c = hp.run_counts(build_circuit(ALPHA, MSG), n, seeds.take(f"N={n}"))
        est = c.get(MSG, 0) / n
        se = hp.se_probability(ps, n)
        errs.append(abs(est - ps))
        print(f"  N = {n:5d}: P_hat = {est:.4f}, |P_hat - P| = "
              f"{abs(est - ps):.4f}, SE = {se:.4f}, "
              f"z = {hp.z_score(est, ps, se):+.2f}")
    nn = np.logspace(1.8, 4.2, 50)
    ax.loglog(nn, np.sqrt(ps * (1 - ps) / nn), "-", color="#1f5fa8",
              lw=1.4, label=r"SE $=\sqrt{P(1-P)/N}$")
    ax.loglog(nn, 2 * np.sqrt(ps * (1 - ps) / nn), ":", color="#1f5fa8",
              lw=1.0, label=r"$2\,$SE")
    ax.loglog(ns, errs, "o", ms=5, color="#c0392b",
              label=r"$|\hat P-P|$ (one run each)")
    ax.set_xlabel("shots $N$")
    ax.set_ylabel("absolute error")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("(b) error vs. shots", fontsize=9)


# ----------------------------------------------------------- noise study
def noise_study(seeds, ax):
    print(f"\n=== Task 4: noise, message {MSG}, alpha = pi/10, N = {SHOTS} ===")
    rates = [0.0, P_ERR / 2, P_ERR, 2 * P_ERR]
    qc_m = build_circuit(ALPHA, MSG)
    qc_u = strip_barriers(build_circuit(ALPHA, MSG, measure=False))
    qc_u4 = strip_barriers(build_circuit(np.pi / 4, MSG, measure=False))
    print("  gates simulated:", dict(qc_u.count_ops()))
    rows = []
    for r in rates:
        c = hp.run_counts(qc_m, SHOTS, seeds.take(f"rate {r:g}"), p=r)
        exact = hp.exact_probabilities(qc_u, p=r)
        pe = exact.get(MSG, 0.0)
        est = c.get(MSG, 0) / SHOTS
        se = hp.se_probability(pe, SHOTS)
        p4 = hp.exact_probabilities(qc_u4, p=r).get(MSG, 0.0)
        rows.append((r, est, se, pe, p4))
        print(f"  r = {r:<5g}: counts {c}")
        # b1 can only be wrong after a gate error (weak entanglement
        # flips b0 only): model predicts a fraction q/2, q = 1-(1-r)^3
        nb1 = sum(v for k, v in c.items() if k[1] != MSG[1])
        f_b1 = sum(v for k, v in exact.items() if k[1] != MSG[1])
        q = 1 - (1 - r) ** 3
        print(f"     b1 wrong: {nb1} shots = {nb1 / SHOTS:.4f} +/- "
              f"{hp.se_probability(f_b1, SHOTS):.4f}; exact {f_b1:.4f}, "
              f"model q/2 = {q / 2:.4f}")
        print(f"     P_success sampled {est:.4f} +/- {se:.4f}, exact {pe:.4f}"
              f" (hand model {p_success_noisy_model(ALPHA, r):.4f}), "
              f"z = {hp.z_score(est, pe, se):+.2f};  exact at alpha=pi/4: "
              f"{p4:.4f}")
    ps = p_success(ALPHA)
    pe_p = rows[2][3]
    print(f"  loss from weak entanglement (r=0): 1 - {ps:.4f} = {1 - ps:.4f}")
    print(f"  loss from gate errors at r=p: {ps:.4f} - {pe_p:.4f} = "
          f"{ps - pe_p:.4f}")
    print(f"  loss from gate errors at r=p for alpha=pi/4: "
          f"1 - {rows[2][4]:.4f} = {1 - rows[2][4]:.4f}")
    print(f"  loss from gate errors at r=2p: {ps - rows[3][3]:.4f}")
    slope = (rows[0][3] - rows[3][3]) / (2 * P_ERR) * 0.01
    print(f"  average fall of exact P_success per 0.01 of r: "
          f"{100 * slope:.1f} percentage points")
    print(f"  P_success at r = 0 in percent: {100 * ps:.1f} %")

    rr = np.linspace(0, 2 * P_ERR, 41)
    ax.plot(rr, [p_success_noisy_model(ALPHA, x) for x in rr], "-",
            color="#1f5fa8", lw=1.4, label=r"hand model, $\alpha=\pi/10$")
    ax.plot(rr, [p_success_noisy_model(np.pi / 4, x) for x in rr], "--",
            color="#7f7f7f", lw=1.2, label=r"hand model, $\alpha=\pi/4$")
    r_, est, se, pe, p4 = zip(*rows)
    ax.errorbar(r_, est, yerr=se, fmt="o", ms=4, color="#c0392b",
                capsize=3, label=f"sampled, $N={SHOTS}$")
    ax.plot(r_, pe, "x", color="k", ms=5, label="exact (noisy)")
    ax.set_xticks(rates)
    ax.set_xticklabels(["0", "$p/2$", "$p$", "$2p$"])
    ax.set_xlabel(f"gate error rate $r$ ($p={P_ERR}$)")
    ax.set_ylabel(f"$P$(decode {MSG})")
    ax.set_ylim(0.6, 1.02)
    ax.legend(fontsize=7, loc="center right")
    ax.set_title("(c) success vs. gate error", fontsize=9)
    # check: hand noise model against the exact density-matrix values
    dev = max(abs(p_success_noisy_model(ALPHA, r) - pe_)
              for r, pe_ in zip(r_, pe))
    print(f"  max |hand model - exact_probabilities| = {dev:.1e}")


def main():
    hp.print_environment(seed=SEED)
    print("matplotlib ", matplotlib.__version__)
    print("student", STUDENT_ID, "family", FAMILY,
          f"alpha = pi/10, message {MSG}, N = {SHOTS}, seed {SEED}, "
          f"p = {P_ERR}")
    os.makedirs(FIGDIR, exist_ok=True)
    seeds = SeedCounter(SEED)
    predictions()
    exact_check()
    scan = sampled_run(seeds)
    plt.rcParams.update({"font.size": 9})
    fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.9))
    plot_alpha_scan(scan, axs[0])
    error_against_shots(seeds, axs[1])
    noise_study(seeds, axs[2])
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "results.pdf"))
    fig.savefig(os.path.join(FIGDIR, "results.png"), dpi=200)
    print(f"\nfigures written to ./{FIGDIR}/ ; last seed used "
          f"{seeds.next - 1}")


if __name__ == "__main__":
    main()
