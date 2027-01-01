import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def visualize_latent_space(
    embeddings_path,
    labels_path,
    output_dir,
    method="all",
    random_state=42
):
    os.makedirs(output_dir, exist_ok=True)

    # Load latent space
    features = np.load(embeddings_path)
    labels = np.load(labels_path)

    print("Loaded features:", features.shape)
    print("Loaded labels:", labels.shape)

    # Normalize
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    # Silhouette score
    sil_score = silhouette_score(features_scaled, labels)
    print(f"Silhouette score: {sil_score:.4f}")

    with open(os.path.join(output_dir, "silhouette_score.txt"), "w") as f:
        f.write(f"Silhouette score: {sil_score:.6f}\n")

    # PCA
    if method in ("pca", "all"):
        pca = PCA(n_components=2, random_state=random_state)
        emb_pca = pca.fit_transform(features_scaled)

        print("PCA explained variance:", pca.explained_variance_ratio_)

        plot_2d(
            emb_pca,
            labels,
            title="PCA Latent Space",
            save_path=os.path.join(output_dir, "pca_latent_space.png")
        )

    # t-SNE
    if method in ("tsne", "all"):
        tsne = TSNE(
            n_components=2,
            perplexity=30,
            learning_rate=200,
            n_iter=1000,
            random_state=random_state
        )
        emb_tsne = tsne.fit_transform(features_scaled)

        plot_2d(
            emb_tsne,
            labels,
            title="t-SNE Latent Space",
            save_path=os.path.join(output_dir, "tsne_latent_space.png")
        )

    # UMAP
    if method in ("umap", "all"):
        if not HAS_UMAP:
            print("UMAP not installed. Skipping.")
        else:
            umap_model = umap.UMAP(
                n_neighbors=15,
                min_dist=0.1,
                n_components=2,
                metric="euclidean",
                random_state=random_state
            )
            emb_umap = umap_model.fit_transform(features_scaled)

            plot_2d(
                emb_umap,
                labels,
                title="UMAP Latent Space",
                save_path=os.path.join(output_dir, "umap_latent_space.png")
            )


def plot_2d(embeddings, labels, title, save_path):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=embeddings[:, 0],
        y=embeddings[:, 1],
        hue=labels,
        palette="tab10",
        s=15,
        alpha=0.7,
        legend="full"
    )
    plt.title(title)
    plt.xlabel("Dim 1")
    plt.ylabel("Dim 2")
    plt.legend(title="Class", bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved: {save_path}")


# CLI entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latent Space Visualization")
    parser.add_argument("--embeddings", required=True, help="Path to *_embeddings.npy")
    parser.add_argument("--labels", required=True, help="Path to *_labels.npy")
    parser.add_argument("--out", default="latent_plots", help="Output directory")
    parser.add_argument(
        "--method",
        choices=["pca", "tsne", "umap", "all"],
        default="all",
        help="Visualization method"
    )

    args = parser.parse_args()

    visualize_latent_space(
        embeddings_path=args.embeddings,
        labels_path=args.labels,
        output_dir=args.out,
        method=args.method
    )
