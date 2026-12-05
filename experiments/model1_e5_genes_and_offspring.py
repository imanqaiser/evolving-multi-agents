# Model 1, experiment 5: genes and offspring.
# Question: which genes go with having more children?
# No new simulations: uses the dead-agent records from experiment 2 and measures, per run,
# the rank correlation and a regression between each gene and the number of offspring.
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import RESULTS
import config

BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001]

if __name__ == "__main__":
    lifetimes = pd.read_csv(os.path.join(RESULTS, "e2_lifetimes.csv.gz"))
    lifetimes = lifetimes[lifetimes["generation"] > 0]
    rows = []
    bin_rows = []
    for (level, seed), run in lifetimes.groupby(["level", "seed"]):
        offspring = run["offspring"].to_numpy(dtype=float)
        genes = run[config.GENES].to_numpy(dtype=float)
        standardized = (genes - genes.mean(axis=0)) / genes.std(axis=0)
        design = np.column_stack([np.ones(len(run)), standardized])
        coefficients = np.linalg.lstsq(design, offspring, rcond=None)[0][1:]
        for index, gene in enumerate(config.GENES):
            rows.append({
                "level": level, "seed": seed, "gene": gene, "agents": len(run),
                "mean_offspring": offspring.mean(),
                "gene_std": genes[:, index].std(),
                "spearman": spearmanr(genes[:, index], offspring)[0],
                "regression": coefficients[index],
            })
            binned = pd.cut(run[gene], BINS, right=False, labels=False)
            for bin_index, group in run.groupby(binned):
                bin_rows.append({
                    "level": level, "seed": seed, "gene": gene,
                    "bin_middle": BINS[int(bin_index)] + 0.1, "agents": len(group),
                    "mean_offspring": group["offspring"].mean(),
                    "relative_offspring": group["offspring"].mean() / offspring.mean(),
                })
    path = os.path.join(RESULTS, "e5_selection.csv")
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.5g")
    print(f"Saved {path}")
    path = os.path.join(RESULTS, "e5_offspring_by_gene.csv")
    pd.DataFrame(bin_rows).to_csv(path, index=False, float_format="%.5g")
    print(f"Saved {path}")
