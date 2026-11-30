import click
import numpy as np
import cudf
from cuml.decomposition import PCA
from cuml.preprocessing import normalize


@click.command('PCA')
@click.option('--input_file', '-i', type=click.Path(exists=True))
@click.option('--n_components', '-c', type=int, required=True, help="Number of components to reduce data to.")
@click.option('--iterated_power', '-p', type=int, default=3, required=False, help="Iterated power used in solving.")
@click.option('--out_file', '-o', type=str, required=True, help="Output file")
def pca(n_components, iterated_power, input_file, out_file):
    """Apply PCA to input embedding"""
    click.echo("Running PCA...")
    embeddings = np.load(input_file)
    embeddings = normalize(embeddings)
    embedding_df = cudf.DataFrame(embeddings)
    del embeddings
    pca = PCA(n_components= n_components, svd_solver='full', iterated_power=iterated_power)
    reduced_embed = pca.fit_transform(embedding_df).to_numpy()
    np.save(f"{out_file}.npy",reduced_embed)
    print("PCA results saved")