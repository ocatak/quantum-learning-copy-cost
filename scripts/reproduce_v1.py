"""Regenerate the data and figures of paper v1 from the package and compare with reference/.

Replaces the standalone scripts of the v1 paper source (see ``copycost.reproduce``):

    python scripts/reproduce_v1.py                     # all parts (about 10 minutes)
    python scripts/reproduce_v1.py sdp_eta sim_pairs   # selected parts
    python scripts/reproduce_v1.py --figures           # also fig_scaling, fig_b90, fig_pairs

Outputs go to results/v1/<name>.json (and figures/ with --figures). Every part is compared with
reference/<name>.json; the script prints IDENTICAL or the list of differences and exits with status 1
if any part differs.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    from copycost import reproduce as rp
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", default=["verify_povm"] + list(rp.DRIVERS),
                   help="any of: verify_povm " + " ".join(rp.DRIVERS))
    p.add_argument("--out", default=str(ROOT / "results" / "v1"))
    p.add_argument("--figures", action="store_true", help="redraw fig_scaling, fig_b90, fig_pairs into figures/")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    status = 0
    for name in args.parts:
        t0 = time.time()
        if name == "verify_povm":
            rows = rp.verify_povm()
            print(f"verify_povm: all checks passed for G = {[r['G'] for r in rows]} ({time.time() - t0:.0f} s)")
            continue
        fn = rp.DRIVERS[name]
        kw = {} if name in ("sdp_eta", "born_rule_check", "b90_reps") else {"progress": not args.quiet}
        res = fn(**kw)
        (out / f"{name}.json").write_text(json.dumps(res, indent=1))
        diff = rp.compare(json.loads(json.dumps(res)), rp.load_reference(name, ROOT))
        verdict = "IDENTICAL to reference" if not diff else f"{len(diff)} differences, e.g. {diff[:3]}"
        print(f"{name}: {verdict} ({time.time() - t0:.0f} s)", flush=True)
        status |= bool(diff)
    if args.figures:
        import matplotlib
        matplotlib.use("pdf")
        from copycost import figures, style
        style.setup()
        load = lambda n: json.loads(((out / f"{n}.json") if (out / f"{n}.json").exists()
                                     else ROOT / "reference" / f"{n}.json").read_text())
        figdir = ROOT / "figures"
        r = load("sim_anticommuting")
        for fname, fig in (("fig_scaling", figures.fig_scaling(r)), ("fig_b90", figures.fig_b90(r)),
                           ("fig_pairs", figures.fig_pairs(load("sim_pairs"), load("sdp_eta")))):
            fig.savefig(figdir / f"{fname}.pdf"); fig.savefig(figdir / f"{fname}.png", dpi=200)
            print(f"wrote figures/{fname}.pdf")
    return status


if __name__ == "__main__":
    sys.exit(main())
