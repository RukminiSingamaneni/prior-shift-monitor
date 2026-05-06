"""Command line interface: simulate, train, estimate, correct, diagnose, monitor."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .correct import DEFAULT_THRESHOLD, evaluate_correction
from .diagnose import NOT_LABEL_SHIFT, diagnose_target
from .estimate import (
    METHODS,
    bootstrap_priors,
    confusion_condition,
    em_prior,
    estimate_priors,
    percentile_interval,
)
from .metrics import expected_calibration_error, nll
from .model import SourceBundle, build_source
from .monitor import first_alert_week, monitor_stream
from .simulate import CLASSES, SITES, TARGET_SITES, generate_site, weekly_priors, weekly_stream

DEFAULT_SEED = 7
METHOD_LABELS = {"cc": "CC", "bbse": "BBSE", "em": "EM"}
SHORT = ("no_growth", "gram_neg", "gram_pos")


def _fmt_ci(point: float, lo: float, hi: float) -> str:
    return f"{point:.3f} [{lo:.3f}, {hi:.3f}]"


def cmd_simulate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in SITES:
        frame = generate_site(name, args.seed)
        frame.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(frame)} specimens -> {out / (name + '.csv')}")
    stream = weekly_stream(args.seed)
    stream.to_csv(out / "weekly_stream.csv", index=False)
    print(f"weekly_stream: {len(stream)} specimens -> {out / 'weekly_stream.csv'}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    bundle = build_source(args.seed)
    y = bundle.test["culture"].to_numpy()
    raw = bundle.model.predict_proba_uncalibrated(bundle.test)
    cal = bundle.test_probs
    print(f"train {len(bundle.train)} | calibration {len(bundle.calibration)} | test {len(y)}")
    print(
        "source priors: "
        + ", ".join(f"{c}={p:.3f}" for c, p in zip(CLASSES, bundle.priors, strict=True))
    )
    print(
        f"temperature {bundle.model.temperature:.3f}, biases "
        + ", ".join(f"{b:+.3f}" for b in bundle.model.bias)
    )
    print(f"test accuracy {(cal.argmax(axis=1) == y).mean():.3f}")
    print(f"test NLL     raw {nll(raw, y):.4f}  calibrated {nll(cal, y):.4f}")
    print(
        f"test ECE-15  raw {expected_calibration_error(raw, y):.4f}  "
        f"calibrated {expected_calibration_error(cal, y):.4f}"
    )
    print(f"confusion matrix condition number {confusion_condition(bundle.confusion):.2f}")
    return 0


def _site_probs(bundle: SourceBundle, site: str, seed: int):
    frame = generate_site(site, seed)
    return frame, bundle.score(frame)


def cmd_estimate(args: argparse.Namespace) -> int:
    bundle = build_source(args.seed)
    frame, probs = _site_probs(bundle, args.site, args.seed)
    truth = np.asarray(SITES[args.site].priors)
    level = 0.95
    print(f"site {args.site}: {len(frame)} specimens, {args.boot} bootstrap resamples")
    print(f"{'class':<10} {'truth':>6}  " + "  ".join(f"{METHOD_LABELS[m]:^22}" for m in METHODS))
    cells = {}
    for method in METHODS:
        point = estimate_priors(method, bundle, probs)
        draws = bootstrap_priors(method, bundle, probs, args.boot, seed=args.seed)
        lo, hi = percentile_interval(draws, level)
        cells[method] = (point, lo, hi)
    for i, name in enumerate(SHORT):
        row = "  ".join(f"{_fmt_ci(*(c[i] for c in cells[m])):^22}" for m in METHODS)
        print(f"{name:<10} {truth[i]:>6.3f}  {row}")
    print(
        "max abs error  "
        + "  ".join(f"{METHOD_LABELS[m]} {np.abs(cells[m][0] - truth).max():.3f}" for m in METHODS)
    )
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    bundle = build_source(args.seed)
    print(f"{'site':<14} {'energy':>9} {'p-value':>8}  verdict")
    for site in args.sites or TARGET_SITES:
        _, probs = _site_probs(bundle, site, args.seed)
        result = diagnose_target(bundle, probs, seed=args.seed)
        print(f"{site:<14} {result.statistic:>9.5f} {result.p_value:>8.3f}  {result.verdict}")
    return 0


def cmd_correct(args: argparse.Namespace) -> int:
    bundle = build_source(args.seed)
    frame, probs = _site_probs(bundle, args.site, args.seed)
    diagnosis = diagnose_target(bundle, probs, seed=args.seed)
    print(f"diagnosis: {diagnosis.verdict} (p = {diagnosis.p_value:.3f})")
    if diagnosis.verdict == NOT_LABEL_SHIFT and not args.force:
        print(
            "refusing to correct: the shift is not pure label shift, so prior correction "
            "would be wrong. Use --force to override.",
            file=sys.stderr,
        )
        return 2
    estimated = em_prior(probs, bundle.priors).priors
    report = evaluate_correction(
        frame["culture"].to_numpy(), probs, bundle.priors, estimated, args.threshold
    )
    print("estimated target priors: " + ", ".join(f"{p:.3f}" for p in estimated))
    print(f"{'':<22} {'uncorrected':>12} {'corrected':>10}")
    print(f"{'NLL':<22} {report.nll_uncorrected:>12.4f} {report.nll_corrected:>10.4f}")
    print(f"{'ECE (15 bins)':<22} {report.ece_uncorrected:>12.4f} {report.ece_corrected:>10.4f}")
    print(
        f"{'culture workload':<22} {report.workload_uncorrected:>12.3f} "
        f"{report.workload_corrected:>10.3f}"
    )
    print(
        f"{'predicted PPV':<22} {report.ppv_predicted_uncorrected:>12.3f} "
        f"{report.ppv_predicted_corrected:>10.3f}"
    )
    print(f"{'observed PPV':<22} {'':>12} {report.ppv_true:>10.3f}")
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    bundle = build_source(args.seed)
    stream = weekly_stream(args.seed)
    weeks = monitor_stream(bundle, stream, n_boot=args.boot, seed=args.seed)
    alert = first_alert_week(weeks)
    print("training prior (no_growth) " + f"{bundle.priors[0]:.3f}; 99% bootstrap CI")
    print(f"{'week':>4} {'planted':>8} {'estimate':>9} {'99% CI':^17} {'outside':>8}  alert")
    for w in weeks:
        planted = weekly_priors(w.week)[0]
        flag = "yes" if w.outside else "no"
        mark = "ALERT" if w.week == alert else ""
        print(
            f"{w.week:>4} {planted:>8.3f} {w.priors[0]:>9.3f} "
            f"[{w.lo[0]:.3f}, {w.hi[0]:.3f}] {flag:>8}  {mark}"
        )
    print(f"first alert: week {alert}" if alert else "no alert")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="prior-shift-monitor", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, func, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="simulation seed")
        p.set_defaults(func=func)
        return p

    p = add("simulate", cmd_simulate, "write the simulated sites and weekly stream as CSV")
    p.add_argument("--out", default="data", help="output directory")
    add("train", cmd_train, "train and calibrate the source classifier")
    p = add("estimate", cmd_estimate, "estimate target priors with CC, BBSE and EM")
    p.add_argument("--site", choices=TARGET_SITES, required=True)
    p.add_argument("--boot", type=int, default=200, help="bootstrap resamples")
    p = add("correct", cmd_correct, "correct posteriors and report PPV and workload")
    p.add_argument("--site", choices=TARGET_SITES, required=True)
    p.add_argument(
        "--threshold", type=float, default=DEFAULT_THRESHOLD, help="culture rule on P(growth)"
    )
    p.add_argument("--force", action="store_true", help="correct even if not label shift")
    p = add("diagnose", cmd_diagnose, "test whether each target site is pure label shift")
    p.add_argument("--sites", nargs="+", choices=TARGET_SITES)
    p = add("monitor", cmd_monitor, "weekly prior estimates with an alert rule")
    p.add_argument("--boot", type=int, default=300, help="bootstrap resamples per week")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
