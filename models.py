import numpy as np
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import hstack
from torch import nn

from features import CATS, features


def prepare(df, end):
    raw = features(df)
    scaler = StandardScaler().fit(raw.iloc[:end])
    numeric = scaler.transform(raw)
    encoder = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    encoder.fit(df.iloc[:end][CATS])
    sparse = hstack([encoder.transform(df[CATS]), numeric], format="csr")
    ids = np.column_stack([df[name].map(dict(zip(values, range(1, len(values)+1))))
                           .fillna(0).astype("int64")
                           for name, values in zip(CATS, encoder.categories_)])
    return sparse, torch.from_numpy(ids), torch.from_numpy(numeric), encoder, scaler


class ClickNet(nn.Module):
    def __init__(self, sizes, width):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, 8, padding_idx=0) for n in sizes)
        self.head = nn.Sequential(nn.Linear(8*len(sizes)+width, 48), nn.ReLU(),
                                  nn.Dropout(.1), nn.Linear(48, 1))

    def forward(self, ids, x):
        vectors = [table(ids[:, i]) for i, table in enumerate(self.tables)]
        return self.head(torch.cat([x, *vectors], 1)).flatten()


def train(net, ids, x, labels):
    y = torch.tensor(labels, dtype=torch.float32)
    loss = nn.BCEWithLogitsLoss(pos_weight=(len(y)-y.sum())/y.sum())
    optimizer = torch.optim.AdamW(net.parameters(), lr=.005)
    for _ in range(5):
        for batch in torch.randperm(len(y)).split(1024):
            optimizer.zero_grad()
            loss(net(ids[batch], x[batch]), y[batch]).backward()
            optimizer.step()
    net.eval()


@torch.inference_mode()
def predict(net, ids, x):
    return net(ids, x).sigmoid().numpy()
