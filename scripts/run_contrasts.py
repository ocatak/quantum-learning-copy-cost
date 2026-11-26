"""Experiments E1-E3 (Q5-Q7 of the paper) (contrasts, tilted family, coplanar family).

    python scripts/run_contrasts.py              # all three (about 4 minutes), JSON + figures
    python scripts/run_contrasts.py e2           # one experiment
    python scripts/run_contrasts.py --figures-only

Writes results/e1_pair_selection.json, results/e2_tilted.json, results/e3_coplanar.json (copied to
reference/ with --update-reference) and figures/fig_pair_selection.pdf, fig_tilted.pdf, fig_coplanar.pdf.
All seeds are fixed (see copycost.experiments); a rerun gives identical JSON.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"e1": "e1_pair_selection", "e2": "e2_tilted", "e3": "e3_coplanar"}
FIGS = {"e1": "fig_pair_selection", "e2": "fig_tilted", "e3": "fig_coplanar"}


def to_json(x):
    return json.loads(json.dumps(x, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", default=list(FILES), help="e1 e2 e3")
    p.add_argument("--figures-only", action="store_true", help="redraw from results/ without recomputing")
    p.add_argument("--update-reference", action="store_true", help="copy the JSON files to reference/")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    from copycost import experiments as ex, figures, style
    import matplotlib
    matplotlib.use("pdf")
    style.setup()
    runners = {"e1": ex.run_e1, "e2": ex.run_e2, "e3": ex.run_e3}
    draw = {"e1": figures.fig_pair_selection, "e2": figures.fig_tilted, "e3": figures.fig_coplanar}
    (ROOT / "results").mkdir(exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
    for part in args.parts:
        out = ROOT / "results" / f"{FILES[part]}.json"
        if not args.figures_only:
            t0 = time.time()
            res = to_json(runners[part](progress=not args.quiet))
            out.write_text(json.dumps(res, indent=1))
            print(f"{part}: wrote {out.relative_to(ROOT)} ({time.time() - t0:.0f} s)", flush=True)
            if args.update_reference:
                shutil.copy(out, ROOT / "reference" / out.name)
        res = json.loads(out.read_text())
        fig = draw[part](res)
        fig.savefig(ROOT / "figures" / f"{FIGS[part]}.pdf")
        fig.savefig(ROOT / "figures" / f"{FIGS[part]}.png", dpi=200)
        print(f"{part}: wrote figures/{FIGS[part]}.pdf", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
