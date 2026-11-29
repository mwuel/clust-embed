import click
import numpy as np
import cudf
import cupy as cp
from cuml.manifold import UMAP
from cuml.preprocessing import normalize
from datetime import datetime


@click.command('UMAP')
@click.option('--input_file', '-i', type=click.Path(exists=True))
@click.option('--n_components', '-c', type=int, required=True, help="Number of components to reduce data to.")
@click.option('--n_neigbours', '-n', type=int, default=10, required=False, help="Neighbourhood parameter")
@click.option('--min_dist', '-d', type=float, default=0.1, required=False, help="min_dist")
@click.option('--out_file', '-o', type=str, required=True, help="output file")

def umap(n_components, n_neigbours, min_dist,input_file, out_file):
    """Apply UMAP to input embedding"""
    click.echo("Loading dataset...")
    embeddings = cp.load(input_file)
    click.echo("Done")
    embeddings = normalize(embeddings)
    #embedding_df = cudf.DataFrame(embeddings)
    #print(embedding_df.head())
    #del embeddings
    click.echo("Running UMAP...")
    umap_model = UMAP(n_components = n_components, n_neighbors=n_neigbours, min_dist=min_dist)
    reduced_embed = umap_model.fit_transform(embeddings)
    print(reduced_embed.shape)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cp.save(f"{out_file}.npy",reduced_embed)
    print("UMAP results saved")