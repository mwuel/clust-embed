import click
import numpy as np
from cuml.cluster import HDBSCAN
from time import time


@click.command('HDBSCAN')
@click.option('--input_file_embed', '-i', type=click.Path(exists=True))
@click.option('--input_file_genids', '-g', type=click.Path(exists=True))
@click.option('--min_samples', '-s', type=int, default=5, required=False, help="Amount of samples that are needed to form a cluster")
@click.option('--eps', '-e', type=float, default=0, required=False, help="Cluster selection epsilon")
@click.option('--output', '-o', type=str)
@click.option('--cluster_selection_method', '-m', type=str, default="eom", required=False, help="Method used to select clusters from condensed tree.")
@click.option('--min_cluster_size', '-c', type=int, default=5, required=False, help="Method used to select clusters from condensed tree.")
@click.option('--jitter', '-j', type=float, default=0.0, required=False, help="Artificial noise to increase distance between identical sequences > 0.")


def hdbscan(input_file_embed,input_file_genids, min_samples, eps, output, min_cluster_size,cluster_selection_method, jitter):
    """Apply HDBSCAN clustering algorithm to input (reduced) embeddings."""
    start = time()
    click.echo("Running HDBSCAN...")
    embeddings = np.load(input_file_embed)
    if jitter > 0:
        rng = np.random.default_rng(0)
        noise = rng.normal(0, jitter * embeddings.std(), embeddings.shape)
        embeddings = embeddings + noise.astype(embeddings.dtype)
    genes = np.loadtxt(input_file_genids, dtype='str')

    dbscan = HDBSCAN(cluster_selection_epsilon = eps, min_samples=min_samples, allow_single_cluster = False, min_cluster_size=min_cluster_size,cluster_selection_method=cluster_selection_method)
    clustering = dbscan.fit_predict(embeddings)
    probabilities = dbscan.probabilities_
    cluster_map = [0] * (np.unique(clustering).size)
    for cluster in np.unique(clustering):
        if cluster == -1:
            cluster_map[cluster] = "Noise"
            continue
        cluster_mask = (clustering == cluster)
        cluster_indices = np.where(cluster_mask)
        cluster_map[cluster] = genes[cluster_indices[0][np.argmax(probabilities[cluster_mask])]]
    cluster_map = np.array(cluster_map)

    sorted_indices = np.argsort(clustering)
    easy_cluster = np.column_stack((clustering[sorted_indices],genes[sorted_indices]))

    click.echo(len(cluster_map))
    easy_cluster[:,0] = cluster_map[easy_cluster[:,0].astype(int)] 

    np.savetxt(output,easy_cluster, delimiter="\t", fmt='%s')
    click.echo("HDBSCAN clustering results saved")
    click.echo(f"Took {time()-start} seconds")