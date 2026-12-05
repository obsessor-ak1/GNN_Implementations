import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", auto_download=["html"])


@app.cell
def _():
    import numpy as np
    import torch
    from torch_geometric.datasets import KarateClub
    from torch_geometric.nn import Node2Vec
    from torch_geometric.utils import from_networkx, to_networkx

    return KarateClub, Node2Vec, np, torch


@app.cell
def _(KarateClub):
    dataset = KarateClub()
    data = dataset[0]
    data
    return (data,)


@app.cell
def _(Node2Vec, np, torch):
    def train_node2vec(data, p, q, walks_per_node=80, length=10, context_size=10, dim=128, epoch=5, seed=0):
        np.random.seed(seed)
        torch.manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Node2Vec(
            data.edge_index,
            embedding_dim=dim,
            context_size=context_size,
            walk_length=length,
            walks_per_node=walks_per_node,
            p=p,
            q=q,
            sparse=True
        ).to(device)
        with torch.no_grad():
            model.embedding.weight.uniform_(-0.5 / dim, 0.5 / dim)
        optimizer = torch.optim.SparseAdam(model.parameters(), lr=0.01)
        loader = model.loader(batch_size=128, shuffle=True, num_workers=0)
        model.train()

        loss_hist = []
        for e in range(1, epoch+1):
            losses = []
            sample_count = 0
            for pos_rw, neg_rw in loader:
                pos_rw, neg_rw = pos_rw.to(device), neg_rw.to(device)
                optimizer.zero_grad()
                loss = model.loss(pos_rw, neg_rw)
                n_samples = pos_rw.size(0)
                losses.append(loss.item() * n_samples)
                sample_count += n_samples
                loss.backward()
                optimizer.step()
            final_loss = sum(losses) / sample_count
            print(f"Epoch {e}: loss - {final_loss}")
            loss_hist.append(final_loss)
        model.eval()
        return model, loss_hist

    return (train_node2vec,)


@app.cell
def _(data, train_node2vec):
    model1, hist1 = train_node2vec(data, p=1, q=1, epoch=10)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    p and q other than 1 are currently not supported.
    """)


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
