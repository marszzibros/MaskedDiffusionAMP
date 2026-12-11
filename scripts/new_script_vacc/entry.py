"""Run training.train or training.sample after checking that the data root is consistent.

    python scripts/dbaasp1210/entry.py check                 # verify the data root, train nothing (works on a login node)
    python scripts/dbaasp1210/entry.py train  --tokenizer amide --order dfs --schedule two ...
    python scripts/dbaasp1210/entry.py sample --checkpoint_path output/dbaasp1210/<run>/model-final.ckpt ...

The root is data/ (set AMP_DATA to check another), where xh is the plain-BRICS corpus and amide_brics the amide corpus,
both built from the 2026-12-10 DBAASP rebuild, next to that rebuild's peptide and activity tables. The training itself is
the real training.train / training.sample, unmodified.

Why the check: the corpora use the amp_id of the rebuild, and the pre-rebuild tables use the same ids for other molecules
(of the molecules both have, 23 of 10,656 kept the same amp_id). Pairing a corpus with the wrong tables runs without an
error and gives almost every molecule another molecule's species, MIC and target labels. So every run first verifies that,
for each corpus molecule, the table's SMILES for its amp_id is the corpus's SMILES.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODES = ("check", "train", "sample")
FOLDERS = ("xh", "amide_brics")        # xh = plain BRICS, amide_brics; both are the new data in this root


def verify(root):
    """Raise SystemExit unless every corpus molecule is the molecule the tables call by that amp_id."""
    import pandas as pd

    tables = root / "dbaasp"
    needed = [tables / "amp.csv", tables / "amp_activity.csv"]
    for f in FOLDERS:
        needed += [root / f / "corpus" / "modified_amp_safe.csv", root / f / "vocab" / "safe_vocab.csv"]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise SystemExit(f"data root {root} is missing {missing}")

    smiles_of = pd.read_csv(tables / "amp.csv", usecols=["amp_id", "smiles"]).dropna().set_index("amp_id")["smiles"]
    bad = []
    for f in FOLDERS:
        corpus = pd.read_csv(root / f / "corpus" / "modified_amp_safe.csv", usecols=["amp_id", "smiles"])
        vocab = pd.read_csv(root / f / "vocab" / "safe_vocab.csv")
        same = corpus["amp_id"].map(smiles_of).eq(corpus["smiles"])
        n_bad = int((~same).sum())
        print(f"[dbaasp1210] {f:12s} {len(corpus):6d} molecules, vocab {len(vocab):4d} "
              f"({', '.join(f'{k} {v}' for k, v in vocab['type'].value_counts().items())}), "
              f"{len(corpus) - n_bad} of {len(corpus)} amp_ids match the table's molecule", flush=True)
        if n_bad:
            bad.append(f"{f}: {n_bad} of {len(corpus)}")
    if bad:
        raise SystemExit("corpus and peptide table disagree on which molecule an amp_id is (" + "; ".join(bad) + "). "
                         "Training would attach other molecules' species and MIC labels. Not starting.")


if len(sys.argv) < 2 or sys.argv[1] not in MODES:
    raise SystemExit(__doc__)

root = Path(os.environ.get("AMP_DATA", ROOT / "data"))
print(f"[dbaasp1210] data root: {root}", flush=True)
verify(root)

mode = sys.argv[1]
if mode == "check":
    print("[dbaasp1210] data root ok")
    raise SystemExit(0)

from training import variants  # noqa: E402

variants.DATA = root
sys.argv = [f"training.{mode}", *sys.argv[2:]]
runpy.run_module(f"training.{mode}", run_name="__main__")
