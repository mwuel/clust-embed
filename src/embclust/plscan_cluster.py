import click
import numpy as np
from fast_plscan import PLSCAN
from fast_plscan import compute_medoid_indices_from_features
import matplotlib.pyplot as plt
import os
import time


def compute_medoids(X, core, probs, labels, max_exact=20_000):
    order = np.argsort(labels, kind="stable")
    groups = np.split(order, np.searchsorted(labels[order], np.arange(labels.max() + 1)))[1:]
    out = np.empty(len(groups), dtype=np.intp)
    for c, idx in enumerate(groups):
        if len(idx) <= max_exact:
            out[c] = idx[compute_medoid_indices_from_features(
                X[idx], core[idx], probs[idx], np.zeros(len(idx), np.int64))[0]]
        else:
            cen = probs[idx] @ X[idx] / probs[idx].sum()
            out[c] = idx[np.argmin(((X[idx] - cen) ** 2).sum(1))]
    return out

@click.command('PLSCAN')
@click.option('--input_file', '-i', type=click.Path(exists=True))
@click.option('--input_file_gen_id', '-g', type=click.Path(exists=True))
@click.option('--output', '-o', type=str)
@click.option('--min_samples', '-s', type=int, default=5, required=False, help="Amount of samples that are needed to form a cluster")
@click.option('--layers', '-l', type=int, default=1, required=False, help="Amount of clustering layers that should be extracted.")

def plscan(input_file, min_samples, input_file_gen_id, output, layers):
    """Apply plscan clustering algorithm to input (reduced) embeddings."""
    click.echo("Running PLSCAN...")
    click.echo(output)
    n = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    embeddings = np.load(input_file).astype(np.float32)
    genes = np.loadtxt(input_file_gen_id, dtype=str)
    start = time.time()
    plscan = PLSCAN(min_samples = min_samples, num_threads=n).fit(embeddings)
    end = time.time()
    core_distances = plscan.core_distances_

    if layers > 1:
        layers_data = plscan.cluster_layers(max_peaks=5)
    
        for layer_idx, (min_cluster, labels, probs) in enumerate(layers_data):
            #medoids = compute_medoid_indices_from_features(embeddings, core_distances, probs, labels)
            medoids = compute_medoids(embeddings, core_distances, probs, labels)
            sorted_indices = np.argsort(labels)
            easy_cluster = np.column_stack((labels[sorted_indices],genes[sorted_indices]))
            cluster_reps = np.append(genes[medoids],"Noise")
            easy_cluster[:, 0] = cluster_reps[easy_cluster[:,0].astype(int)]
                
            unique_clusters = labels[labels != -1]
            num_clusters = len(np.unique(unique_clusters)) if len(unique_clusters) > 0 else 0
            noise_pct = round((np.sum(labels == -1) / len(labels)) * 100, 1)
            avg_size = int(len(unique_clusters) / num_clusters) if num_clusters > 0 else 0
            
            filename = f"{output}_lyr{layer_idx}_minC{min_cluster}_k{num_clusters}_avgSz{avg_size}_noise{noise_pct}pct.csv"
            np.savetxt(filename,easy_cluster, delimiter="\t", fmt='%s')
            click.echo(f"Layer {layer_idx} clustering results saved")
            
    else:
        labels = plscan.labels_
        probs = plscan.probabilities_
        medoids = compute_medoids(embeddings, core_distances, probs, labels)
        sorted_indices = np.argsort(labels)
        easy_cluster = np.column_stack((labels[sorted_indices],genes[sorted_indices]))
        cluster_reps = np.append(genes[medoids],"Noise")
        easy_cluster[:, 0] = cluster_reps[easy_cluster[:,0].astype(int)]
        np.savetxt(output, easy_cluster,delimiter="\t", fmt='%s')
        click.echo("Clustering results saved")

    click.echo(f"Clustering took {end-start} seconds")

    # sorted_indices = np.argsort(clustering)
    # easy_cluster = np.column_stack((clustering[sorted_indices],genes[sorted_indices]))

    # medoids = plscan.compute_medoid_indices()
    # cluster_reps = np.append(genes[medoids],"Noise")

    # easy_cluster[:, 0] = cluster_reps[easy_cluster[:,0].astype(int)]

    # np.savetxt(output,easy_cluster, delimiter="\t", fmt='%s')
    # click.echo("PLSCAN clustering results saved")

    # click.echo("Checking mind_dist values.")

    # layers = plscan.cluster_layers(max_peaks=4)
    # for i, (size, labels, probs) in enumerate(layers):
    #     plt.scatter(
    #         embeddings[:,0], embeddings[:,1],
    #         c=labels % 10,
    #         alpha=np.maximum(0.1, probs),
    #         s=1,
    #         linewidth=0,
    #         cmap="tab10",
    #     )
    #     plt.title(f"min_cluster_size={int(size)}")
    #     plt.axis("off")
    #     plt.savefig(f"min_cluster_size={int(size)}_protbert.pdf")
