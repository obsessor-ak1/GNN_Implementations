import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.manifold import TSNE
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    import torch
    import torch.nn.functional as F
    from torch_geometric.datasets import KarateClub
    from torch_geometric.nn import Node2Vec
    from torch_geometric.utils import to_networkx
    import umap

    return (
        F,
        KarateClub,
        Node2Vec,
        RandomForestClassifier,
        TSNE,
        accuracy_score,
        np,
        nx,
        plt,
        to_networkx,
        torch,
        train_test_split,
        umap,
    )


@app.cell
def _(KarateClub):
    dataset = KarateClub()
    return (dataset,)


@app.cell
def _(dataset):
    data = dataset[0]
    return (data,)


@app.cell
def _(data, np, nx):
    G_nx = nx.karate_club_graph()
    labels = np.array([
        1 if G_nx.nodes[n]["club"] == "Officer" else 0
        for n in G_nx.nodes
    ])
    print(f"Nodes: {data.num_nodes}, Edges: {data.num_edges}")
    return (labels,)


@app.cell
def _(data, labels, nx, plt, to_networkx):
    G = to_networkx(data, to_undirected=True)
    plt.figure(figsize=(12, 12), dpi=300)
    plt.axis('off')
    nx.draw_networkx(
        G,
        pos=nx.spring_layout(G, seed=0),
        node_color=labels.tolist(),
        node_size=800,
        cmap="coolwarm",
        font_size=14,
        font_color="white"
    )
    plt.legend()
    plt.show()


@app.cell
def _(Node2Vec, data, torch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = Node2Vec(
        data.edge_index,
        embedding_dim=128,
        walk_length=10,
        context_size=10,
        walks_per_node=80,
        num_negative_samples=5,
        p=1.0, q=1.0,
        sparse=True
    ).to(device)

    with torch.no_grad():
        model.embedding.weight.uniform_(-0.5 / 128, 0.5 / 128)

    loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)

    return device, loader, model, optimizer


@app.cell
def _(device, loader, model, optimizer):
    def train_epoch():
        model.train()
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)
    

    return (train_epoch,)


@app.cell
def _(train_epoch):
    loss_vals = []
    for epoch in range(1, 101):
        loss = train_epoch()
        loss_vals.append(loss)
        if epoch == 1 or epoch % 20 == 0:
            print(f'Epoch {epoch:3d} | Loss: {loss:.4f}')
    return (loss_vals,)


@app.cell
def _(loss_vals, plt):
    plt.plot(range(1, 101), loss_vals)
    plt.title("Training loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")


@app.cell
def _(F, model, torch):
    model.eval()
    with torch.no_grad():
        embeddings = model().detach()
    emb_norm = F.normalize(embeddings, dim=1)
    sim_score = (emb_norm @ emb_norm[0]).cpu().numpy() # Already unit norm vectors, dot product will do
    return embeddings, sim_score


@app.cell
def _(np, sim_score):
    top10 = np.argsort(-sim_score)[1:11]
    print('Nodes most similar to node 0:')
    for n in top10:
        print(f' ({n}, {sim_score[n]:.4f})')


@app.cell
def _(TSNE, embeddings, umap):
    emb_np = embeddings.cpu().numpy()
    tsne_proj = TSNE(
        n_components=2,
        init='pca',
        perplexity=10,
        learning_rate='auto', 
        random_state=0
    ).fit_transform(emb_np)

    umap_proj = umap.UMAP(
        n_components=2,
        random_state=0
    ).fit_transform(emb_np)
    return emb_np, tsne_proj, umap_proj


@app.cell
def _(labels, plt, tsne_proj, umap_proj):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    for ax, proj, title in zip(
        axes, [tsne_proj, umap_proj], ['t-SNE', 'UMAP']
    ):
        ax.scatter(proj[:, 0], proj[:, 1], s=100, c=labels, cmap='coolwarm')
        ax.set_title(title)
        ax.axis('off')
    plt.tight_layout()
    plt.show()


@app.cell
def _(emb_np, labels, train_test_split):
    X_train, X_test, y_train, y_test = train_test_split(
        emb_np, labels,
        test_size=0.5, stratify=labels, random_state=0
    )
    return X_test, X_train, y_test, y_train


@app.cell
def _(RandomForestClassifier, X_train, y_train):
    clf = RandomForestClassifier(random_state=0)
    clf.fit(X_train, y_train)
    return (clf,)


@app.cell
def _(X_test, accuracy_score, clf, y_test):
    y_pred = clf.predict(X_test)
    print(accuracy_score(y_test, y_pred))


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
