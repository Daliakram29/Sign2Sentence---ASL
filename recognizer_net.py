# recognizer_net.py - the recognizer model, identical to the one trained
# in train_recognizer.py (same layer names, so recognizer.pt loads into it).
import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    def __init__(self, d_in, n_cls, h=128, p=0.3):
        super().__init__()
        self.c1 = nn.Conv1d(d_in, h, 5, padding=2)
        self.b1 = nn.BatchNorm1d(h)
        self.c2 = nn.Conv1d(h, h, 5, padding=2)
        self.b2 = nn.BatchNorm1d(h)
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(4 * h, n_cls)

    def forward(self, x):                       # x: (B,T,D)
        z = x.transpose(1, 2)
        z = self.drop(F.relu(self.b1(self.c1(z))))
        z = F.relu(self.b2(self.c2(z)))
        z = z.transpose(1, 2)
        z, _ = self.gru(z)                      # (B,T,2h)
        z = torch.cat([z.mean(1), z.max(1).values], dim=1)
        return self.fc(self.drop(z))
