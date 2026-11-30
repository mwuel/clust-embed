import click
from .pca_reduce import pca
from .umap_reduce import umap
from .plscan_cluster import plscan
from .hdbscan_cluster import hdbscan
from .analyze import analyze
from .family_recovery import recov

@click.group()
def cli():
    pass

cli.add_command(pca)
cli.add_command(umap)
cli.add_command(plscan)
cli.add_command(hdbscan)
cli.add_command(analyze)
cli.add_command(recov)

if __name__ == '__main__':
    cli()