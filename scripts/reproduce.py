"""Reproduce Section 6 of "The Copy Cost of Incompatibility" end to end.

    python scripts/reproduce.py                  # all of Section 6: JSON in results/, figures in figures/
    python scripts/reproduce.py blocks           # one part: blocks (6.1), pairs (6.2), tilted (6.3),
                                                 # blocks_adaptive (6.1, Algorithm 6 against the cover learner)
    python scripts/reproduce.py --figures-only   # redraw the figures from results/

Writes results/blocks.json, results/pairs.json, results/tilted.json, results/blocks_adaptive.json and
figures/fig_scaling.pdf, figures/fig_pair_selection.pdf, figures/fig_tilted.pdf, figures/fig_blocks_adaptive.pdf. All seeds are fixed (see ``copycost.simulations``): a rerun
gives bit-identical JSON. About 4 minutes on a laptop core, plus about 3 minutes for blocks_adaptive.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {"blocks": "blocks", "pairs": "pairs", "tilted": "tilted", "blocks_adaptive": "blocks_adaptive"}
FIGS = {"blocks": "fig_scaling", "pairs": "fig_pair_selection", "tilted": "fig_tilted",
        "blocks_adaptive": "fig_blocks_adaptive"}


def to_json(x):
    return json.loads(json.dumps(x, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="*", choices=list(FILES), help="blocks pairs tilted blocks_adaptive")
    p.add_argument("--figures-only", action="store_true", help="redraw from the JSON files without recomputing")
    p.add_argument("--results-dir", default=str(ROOT / "results"))
    p.add_argument("--figures-dir", default=str(ROOT / "figures"))
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv or sys.argv[1:])
    import matplotlib
    matplotlib.use("pdf")
    from copycost import figures, simulations as sim, style
    style.setup()
    runners = {"blocks": sim.run_blocks, "pairs": sim.run_pairs, "tilted": sim.run_tilted,
               "blocks_adaptive": sim.run_blocks_adaptive}
    draw = {"blocks": figures.fig_scaling, "pairs": figures.fig_pair_selection, "tilted": figures.fig_tilted,
            "blocks_adaptive": figures.fig_blocks_adaptive}
    res_dir, fig_dir = Path(args.results_dir), Path(args.figures_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for part in (args.parts or list(FILES)):
        out = res_dir / f"{FILES[part]}.json"
        if not args.figures_only:
            t0 = time.time()
            res = to_json(runners[part](progress=not args.quiet))
            out.write_text(json.dumps(res, indent=1))
            print(f"{part}: wrote {out} ({time.time() - t0:.0f} s)", flush=True)
        fig = draw[part](json.loads(out.read_text()))
        fig.savefig(fig_dir / f"{FIGS[part]}.pdf")
        print(f"{part}: wrote {fig_dir / (FIGS[part] + '.pdf')}", flush=True)
    print(f"total {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
