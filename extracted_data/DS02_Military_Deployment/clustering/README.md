# Microbiome Clustering & Unsupervised Dataset

### Overview
Used for community typing, enterotype discovery, and manifold learning.

### Files
- `pcoa_coordinates.csv`: Top Principal Coordinates (PCoA 1, 2, 3) derived from Bray-Curtis dissimilarity.
- `braycurtis_distance_matrix.csv`: Full sample-by-sample pairwise dissimilarity matrix.
- `clr_abundance_for_clustering.csv`: Top 100 CLR-transformed ASV features.
- `sample_metadata_for_viz.csv`: Metadata (subject, timepoint, deployment phase) for coloring clusters.

### Recommended Algorithms
- K-Means / K-Medoids (PAM)
- Hierarchical Clustering (Ward's linkage, average linkage)
- DBSCAN / HDBSCAN
- UMAP / t-SNE dimensionality reduction
