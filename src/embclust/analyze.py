import click
import numpy as np
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt


@click.command('ANALYZE')
@click.option('--input_file', '-i', type=click.Path(exists=True))
@click.option('--output_file', '-o')
@click.option('--n_genomes', '-n', type=int, default=76, show_default=True, help="Number of genomes in the pangenome.")
def analyze(input_file, output_file, n_genomes):
    """Analyze Clusterings."""
    click.echo("Loading clusterings")
    clusters = pd.read_csv(input_file,delimiter='\t',names=["cluster","sample"]).values.tolist()
    cluster_list = defaultdict(list)

    for label, value in clusters:
        cluster_list[label].append(value)

    counts_per_cluster = []
    sccg_flag = []

    for key in cluster_list:
        l = [s.split(".")[1] for s in cluster_list[key]]
        distr = round(len(np.unique(l))/n_genomes)
        if len(set(l))==len(l):
            if distr == 1:
                sccg_flag.append("single copy core")
            elif len(set(l)) > 1:
                sccg_flag.append("single copy shell")
            else:
                sccg_flag.append("single copy cloud")
        else:
            if distr == 1:
                sccg_flag.append("multi copy core")
            elif len(set(l)) > 1:
                sccg_flag.append("multi copy shell")
            else:
                sccg_flag.append("multi copy cloud")
        counts_per_cluster.append(len(np.unique(l)))

    plt.figure(figsize=(10, 6))
    plt.hist(counts_per_cluster, bins=n_genomes, edgecolor='black', color='skyblue')
    plt.title(f'Unique genomes per Cluster {output_file}')
    plt.xlabel('Genome count')
    plt.ylabel('Frequency')
    plt.savefig(f"{output_file}_1.pdf")
    plt.figure(figsize=(10, 6))
    plt.hist(sccg_flag, edgecolor='black', color='skyblue')
    plt.title('Cluster types')
    plt.xlabel('Cluster type')
    plt.ylabel('Frequency')
    plt.savefig(f"{output_file}_2.pdf")
    print("Results saved")