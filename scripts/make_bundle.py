#!/usr/bin/env python
"""Make a themes bundle for trialling (see dialogue_interviews/themes.py).

From the earlier pub-dialogue code's output folder:
    python scripts/make_bundle.py from-pub-dialogue path/to/outputs themes/nov-run
    python scripts/make_bundle.py from-pub-dialogue path/to/outputs themes/nov-run --checkpoints path/to/checkpoints

From a dods-pub-dialogue clone whose stages have been saved:
    python scripts/make_bundle.py from-dods ../dods-pub-dialogue themes/dods-export
    (add --final only if this is the paper's final run)
"""

import argparse
from pathlib import Path

from dialogue_interviews import dods, themes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("from-pub-dialogue", help="convert a pub-dialogue outputs/ folder")
    a.add_argument("outputs", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--checkpoints", type=Path, default=None)
    a.add_argument("--name", default=None)
    b = sub.add_parser("from-dods", help="export a dods-pub-dialogue clone's stores")
    b.add_argument("dods_repo", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--index", default="pub-dialogue-v1")
    b.add_argument("--name", default=None)
    b.add_argument("--final", action="store_true", help="mark as the paper's run (not a trial)")
    args = ap.parse_args()

    if args.cmd == "from-pub-dialogue":
        out = themes.bundle_from_pub_dialogue_outputs(args.outputs, args.out, name=args.name,
                                                      checkpoints=args.checkpoints)
    else:
        pipe = dods.load_pipeline(args.dods_repo, args.index)
        out = themes.bundle_from_dods(pipe, args.out, name=args.name, trial=not args.final)
    th = themes.read_bundle(out)
    print(f"Wrote {out}: {th.source}, trial={th.trial}")
    for k in themes.KINDS:
        t = th[k]
        print(f"  {k}: {len(t.phrases):,} phrases, {t.n_clusters} clusters, {len(t.lens_names)} lenses, "
              f"centroids {'included' if t.centroids is not None else 'rebuilt in notebook 01'}")


if __name__ == "__main__":
    main()
