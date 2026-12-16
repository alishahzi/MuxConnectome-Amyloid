#!/usr/bin/env python3
"""Compare FA-weighted and streamline-count 84-region connectomes.
Author: Shahzad Ali | Last modified: 2026-11-16."""
import argparse
import numpy as np

def load_matrix(path):
    # Accept comma-separated files and whitespace-delimited TSV matrices.
    delim = "," if path.endswith(".csv") else None
    return np.loadtxt(path, delimiter=delim)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fa_path", help="FA-weighted 84-region connectome.")
    parser.add_argument("count_path", help="Matching streamline-count connectome.")
    args = parser.parse_args()
    fa_path, count_path = args.fa_path, args.count_path
    fa = load_matrix(fa_path)
    count = load_matrix(count_path)

    print(f"FA matrix shape:    {fa.shape}")
    print(f"Count matrix shape: {count.shape}")
    assert fa.shape == count.shape == (84, 84), "Expected 84x84 for both matrices"

    print()
    print("--- FA-weighted connectome ---")
    print(f"min / mean / max (nonzero entries): "
          f"{fa[fa > 0].min():.3f} / {fa[fa > 0].mean():.3f} / {fa[fa > 0].max():.3f}")
    print(f"symmetric? {np.allclose(fa, fa.T)}")
    print(f"zero diagonal? {np.allclose(np.diag(fa), 0)}")
    print(f"nonzero edges (upper triangle): {np.count_nonzero(np.triu(fa, k=1))}")

    print()
    print("--- Streamline-count connectome (existing) ---")
    print(f"symmetric? {np.allclose(count, count.T)}")
    print(f"nonzero edges (upper triangle): {np.count_nonzero(np.triu(count, k=1))}")

    print()
    fa_mask = np.triu(fa, k=1) > 0
    count_mask = np.triu(count, k=1) > 0
    agree = np.count_nonzero(fa_mask == count_mask)
    total = fa_mask.size
    print(f"Nonzero-pattern agreement between FA and count matrices: "
          f"{agree}/{total} cells ({100*agree/total:.1f}%)")
    only_fa = np.count_nonzero(fa_mask & ~count_mask)
    only_count = np.count_nonzero(count_mask & ~fa_mask)
    print(f"Edges nonzero in FA but not count: {only_fa}")
    print(f"Edges nonzero in count but not FA: {only_count}")
    print()
    print("Expect near-100% agreement -- both come from the exact same tractography,")
    print("just weighted differently. Large disagreement would indicate a mismatch")
    print("(e.g. wrong parcellation file, or a node-ordering issue).")

if __name__ == "__main__":
    main()
