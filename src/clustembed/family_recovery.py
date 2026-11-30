from pathlib import Path

import click
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

COLORS = ["#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
NOISE_COLOR = "#d9d9d9"


def analyse(ref, families, input_emb, prefix, noise_handling):
    emb_all = pd.read_csv(input_emb, sep="\t", names=["cluster", "member"], header=None)
    cluster_sizes = emb_all["cluster"].value_counts()
    cluster_of = emb_all.set_index("member")["cluster"]
    emb = emb_all[emb_all["cluster"] != "Noise"] if noise_handling else emb_all

    tsv = ref[ref["family"].isin(families)].copy()
    tsv["label"] = tsv["member"].map(emb.set_index("member")["cluster"])
    tsv.to_csv(f"{prefix}_family_clusters.csv", index=False, na_rep="Noise")

    cl = tsv["member"].map(cluster_of)
    status = np.select(
        [cl.isna(), cl == "Noise", cl.map(cluster_sizes) == 1],
        ["missing", "noise", "singleton"],
        "clustered",
    )
    click.echo("General cluster information:")
    click.echo(pd.crosstab(tsv["family"], status, margins=True).to_string())

    rows = []
    for fam, g in tsv.groupby("family"):
        n = len(g)
        assigned = g["label"].value_counts()   # NaN (noise) is excluded
        best = assigned.index[0] if len(assigned) else None
        inter = assigned.iloc[0] if len(assigned) else 0
        csize = cluster_sizes.get(best, 0)
        rows.append(dict(
            family=fam, size=n,
            completeness=inter / n,
            purity=inter / csize if csize else np.nan,
            jaccard=inter / (n + csize - inter),
            noise=g["label"].isna().mean(),
            n_clusters=len(assigned),
            best_cluster=best, best_cluster_size=csize,
        ))
    metrics = pd.DataFrame(rows).set_index("family").sort_values("jaccard")
    click.echo("Family metrics:")
    click.echo(metrics.round(3).to_string())

    fam_sizes = tsv.groupby("family").size()
    splits = (tsv.dropna(subset=["label"])
                 .groupby(["family", "label"]).size().rename("n").reset_index()
                 .rename(columns={"label": "cluster"}))
    splits["cluster_size"] = splits["cluster"].map(cluster_sizes)
    splits["frac_of_family"] = splits["n"] / splits["family"].map(fam_sizes)
    splits["purity"] = splits["n"] / splits["cluster_size"]
    splits = splits.sort_values(["family", "n"], ascending=[True, False])
    click.echo("Splits")
    click.echo(splits.to_string())

    fam_of = ref.drop_duplicates("member").set_index("member")["family"]
    members = emb_all[emb_all["cluster"].isin(splits["cluster"].unique())].copy()
    members["mmseqs_family"] = members["member"].map(fam_of).fillna("unassigned")
    members = (members.rename(columns={"cluster": "embedding_cluster", "member": "gene"})
                      [["embedding_cluster", "gene", "mmseqs_family"]]
                      .sort_values(["embedding_cluster", "mmseqs_family", "gene"]))
    members.to_csv(f"{prefix}_cluster_members.csv", index=False)
    click.echo("Genes in embedding clusters:")
    click.echo(members.to_string(index=False))

    return tsv, cluster_sizes, metrics


def plot_grouped(results, families, path, ncols, pair, title):
    """Families split over ncols panels; one stacked bar per method inside each family block."""
    m = len(results)
    offs = [j + (j // pair) * 0.4 for j in range(m)]  # extra gap between method pairs
    step = offs[-1] + 2.2                               # block height incl. header gap
    order = list(families)
    per_col = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(1, ncols, sharey=True, squeeze=False,
                             figsize=(4.2 * ncols + 1.5, 0.22 * step * per_col + 1))
    axes = axes[0]
    fig.subplots_adjust(wspace=0.06)
    used = set()

    for i, fam in enumerate(order):
        ax, y0 = axes[i // per_col], (i % per_col) * step
        n = (results[0][1]["family"] == fam).sum()
        ax.text(0, y0 - 0.8, f"{fam}  (n={n})", fontsize=8, fontweight="bold", va="center")
        for off, (name, tsv, cluster_sizes, _) in zip(offs, results):
            y = y0 + off
            g = tsv.loc[tsv["family"] == fam, "label"]
            left = 0
            for rank, (c, k) in enumerate(g.value_counts().items()):
                f = k / len(g)
                used.add(min(rank, 3))
                ax.barh(y, f, left=left, height=0.8, color=COLORS[min(rank, 3)], edgecolor="white", linewidth=0.5)
                if f > 0.25:
                    ax.text(left + f / 2, y, f"n={cluster_sizes[c]} · p={k / cluster_sizes[c]:.2f}",
                            ha="center", va="center", fontsize=6)
                left += f
            ax.barh(y, g.isna().mean(), left=left, height=0.8, color=NOISE_COLOR, edgecolor="white", linewidth=0.5)

    yticks = [r * step + off for r in range(per_col) for off in offs]
    axes[0].set_yticks(yticks)
    axes[0].set_yticklabels([r[0] for r in results] * per_col, fontsize=7)
    axes[0].set_ylim((per_col - 1) * step + offs[-1] + 0.6, -1.3)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.xaxis.grid(True, color="#e5e5e5", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

    # shared x-label, legend and title, centred over all panels
    xc = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    below = blended_transform_factory(fig.transFigure, axes[0].transAxes)
    fig.text(xc, 0, "Anteil der MMseqs-Familie", ha="center", va="top",
             transform=below + ScaledTranslation(0, -0.3, fig.dpi_scale_trans))
    labels = ["Größtes Cluster", "Zweitgrößtes Cluster", "Drittgrößtes Cluster", "Rest"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[r]) for r in sorted(used)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=NOISE_COLOR))
    fig.legend(handles, [labels[r] for r in sorted(used)] + ["Rauschen"],
               loc="upper center", bbox_to_anchor=(xc, 0),
               bbox_transform=below + ScaledTranslation(0, -0.55, fig.dpi_scale_trans),
               ncol=5, fontsize=8, frameon=False)
    fig.text(xc, 1, title, ha="center", va="bottom", fontsize=12,
             transform=below + ScaledTranslation(0, 0.1, fig.dpi_scale_trans))
    fig.savefig(path, bbox_inches="tight")


@click.command('FAM_RECOV')
@click.option('--input_ref', '-r', type=click.Path(exists=True), required=True)
@click.option('--input_emb', '-e', type=click.Path(exists=True), required=True, multiple=True,
              help="Embedding clustering(s). Repeat -e for several inputs.")
@click.option('--names', '-l', multiple=True,
              help="Short display name per -e input, same order. Default: file name.")
@click.option('--title', '-t', default="Cluster-Kompositionen im Embedding-Raum", show_default=True, help="Figure title.")
@click.option('--ncols', '-c', type=int, default=2, show_default=True, help="Number of side-by-side panels.")
@click.option('--pair', '-p', type=int, default=2, show_default=True,
              help="Insert a small gap after every N methods (e.g. PCA/UMAP pairs). 1 = no grouping.")
@click.option('--families', '-f', type=click.Path(exists=True), required=True)
@click.option('--out_file', '-o', type=str, required=True, help="output file")
@click.option('--noise_handling', '-n', type=bool, default=True, help="Handling of noise in clustering. Setting to True removes Noise as a cluster. Default: True")
def recov(input_ref, input_emb, names, title, ncols, pair, out_file, families, noise_handling):
    click.echo("Loading reference clustering...")
    ref = pd.read_csv(input_ref, sep="\t", names=["family", "member", "sampleID"], header=0)
    families = np.loadtxt(families, dtype=str, ndmin=1)
    missing = set(families) - set(ref["family"])
    if missing:
        click.echo(f"Families not found: {missing}")
        return

    names = names or [Path(p).stem for p in input_emb]
    if len(names) != len(input_emb) or len(set(names)) != len(names):
        raise click.UsageError("Need one unique --names entry per -e input (file names collide or counts differ).")

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    results = []
    for name, emb_path in zip(names, input_emb):
        click.echo(f"\n=== {name} ===")
        results.append((name, *analyse(ref, families, emb_path, f"{out_file}_{name.replace('/', '_')}", noise_handling)))
    plot_grouped(results, families, f"{out_file}_cluster_compositions.pdf", ncols, pair, title)

if __name__ == "__main__":
    recov()