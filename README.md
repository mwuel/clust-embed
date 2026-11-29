# embclust

Framework to apply HDBSCAN and PLSCAN to protein language model embeddings. Clustering was tested on ~4M pangenome protein embeddings, evaluated against an MMseqs2 family clustering as reference.

## Installation

```bash
conda env create -f environment.yml
conda activate embclust
```

Requires an NVIDIA GPU (RAPIDS/cuML) for PCA, UMAP and HDBSCAN.

## Pipeline

```bash
# 1. Dimensionality reduction
embclust pca  -i embeddings.npy -c 50 -o pca_50d
embclust umap -i embeddings.npy -c 10 -o umap_10d

# 2. Clustering
embclust hdbscan -i umap_10d.npy -g gene_ids.txt -c 5 -s 5 -o hdbscan.tsv
embclust plscan  -i umap_10d.npy -g gene_ids.txt -s 5 -o plscan.tsv

# 3. Evaluation
embclust analyze -i hdbscan.tsv -n 76 -o hdbscan
embclust fam-recov -r mmseqs_ref.tsv -f families.txt \
    -e hdbscan.tsv -e plscan.tsv -l HDBSCAN -l PLSCAN -o results/recovery
```

`plscan` reads the thread count from `SLURM_CPUS_PER_TASK` (default 1).

## Input formats

| File | Format |
|---|---|
| embeddings | `.npy`, shape (n_genes, dim) |
| gene IDs | one ID per line, same order as embeddings; IDs look like `<x>.<genome>.<...>` (`analyze` uses the second field as the genome) |
| clustering output | TSV without header: `cluster<TAB>gene`, noise is labelled `Noise` |
| MMseqs2 reference | TSV with header: `family<TAB>member<TAB>sampleID` |
| families | one family ID per line |
