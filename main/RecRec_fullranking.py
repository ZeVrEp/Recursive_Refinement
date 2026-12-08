import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle
import random
import copy
import math


seed = 37
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


HIST_LEN = "max length of interactions"
NUM_SUP = "no of outer loops"
NUM_INNER = "no of inner loops"
GAMMA = 0.7
TRM_EPOCHS = "no of epochs"
BATCH_SIZE = 512
TRM_LR = 1e-3
TEMP = 0.07

CAND_SIZE = 100
NUM_NEG = CAND_SIZE - 1
TOPK = [1, 5, 10]


USER_ITEMS_PATH = "path_to_user_item_interaction_file"
EMB_PATH = "path_to_sbert_embeddings"



from pathlib import Path
from collections import defaultdict


EMBEDDING_ROW_IDS_PATH = None

input_type = Path(USER_ITEMS_PATH).suffix.lower()
if input_type in (".pkl", ".pickle"):
    with open(USER_ITEMS_PATH, "rb") as f:
        user_items_raw = pickle.load(f)
elif input_type == ".txt":
    user_items_raw = defaultdict(list)
    with open(USER_ITEMS_PATH, "r") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) < 2:
                raise ValueError(f"Missing user/item ID at line {line_number}")
            u, i = map(int, fields[:2])
            user_items_raw[u].append(i)
else:
    raise ValueError("USER_ITEMS_PATH must end with .pkl, .pickle, or .txt")

item_embs_raw = torch.load(EMB_PATH, map_location="cpu")
if not isinstance(item_embs_raw, torch.Tensor) or item_embs_raw.ndim != 2:
    raise ValueError("EMB_PATH must contain a 2D item embedding tensor")
item_embs_raw = item_embs_raw.float()
num_items = item_embs_raw.shape[0]
EMB_DIM = 384

if EMBEDDING_ROW_IDS_PATH is not None:
    with open(EMBEDDING_ROW_IDS_PATH, "rb") as f:
        row_ids = list(pickle.load(f))
    if len(row_ids) != num_items or len(set(row_ids)) != num_items:
        raise ValueError("Embedding row-ID list must contain one unique ID per row")
    i2id = {raw: row for row, raw in enumerate(row_ids)}
elif input_type == ".txt":
    
    items = sorted({i for seq in user_items_raw.values() for i in seq})
    if len(items) != num_items:
        raise ValueError("TXT items and embedding rows differ; provide the exact "
                         "EMBEDDING_ROW_IDS_PATH. Do not truncate embeddings.")
    i2id = {raw: row for row, raw in enumerate(items)}
else:
    
    i2id = None

user_items = {}
for u, seq in user_items_raw.items():
    if i2id is not None:
        missing = [i for i in seq if i not in i2id]
        if missing:
            raise ValueError(f"User {u}: items missing from embedding mapping: {missing[:5]}")
        mapped = [i2id[i] for i in seq]
    else:
        mapped = list(seq)
        if any(not isinstance(i, (int, np.integer)) or i < 0 or i >= num_items
               for i in mapped):
            raise ValueError(f"User {u}: pickle IDs do not match embedding rows; "
                             "provide the matching data or EMBEDDING_ROW_IDS_PATH")
    
    minimum = 10 if input_type == ".txt" else 2
    if len(mapped) >= minimum:
        user_items[u] = mapped
if not user_items:
    raise ValueError("No users remain after loading")




class TRM_Sequential(nn.Module):
    def __init__(self, item_embs, dim, num_sup, num_inner):
        super().__init__()

        self.item_embs = nn.Embedding.from_pretrained(item_embs, freeze=False)

        self.core = nn.Sequential(
            nn.Linear(dim * 3, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim)
        )

        self.correction_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )

        self.num_sup = num_sup
        self.num_inner = num_inner
        self.step_scale = 0.7  

    def forward(self, hist_ids, cand_ids, hist_mask):
        h_embs = self.item_embs(hist_ids)

        mask = hist_mask.unsqueeze(-1)
        x = (h_embs * mask).sum(1) / (mask.sum(1) + 1e-8)

        y = x.clone()
        z = torch.zeros_like(x)

        logits_history = []

        for _ in range(self.num_sup):

            # Inner recursion
            for _ in range(self.num_inner):
                z = self.core(torch.cat([x, y, z], dim=-1))

            # Correction gate
            gate = self.correction_gate(torch.cat([x, y], dim=-1))
            z = z * (1 - gate) + x * gate

            # Update
            delta = self.core(torch.cat([x, y, z], dim=-1))
            y = y + self.step_scale * torch.tanh(delta)

            # Score candidates
            c_embs = self.item_embs(cand_ids)
            logits = torch.einsum("bd,bnd->bn", y, c_embs)
            logits_history.append(logits)

        self.y_final = y.detach()
        return torch.stack(logits_history, dim=0)


def sample_candidates(hist_set, target):
    negatives = []
    while len(negatives) < NUM_NEG:
        neg = random.randint(0, num_items - 1)
        if neg != target and neg not in hist_set:
            negatives.append(neg)

    candidates = negatives + [target]
    random.shuffle(candidates)
    return candidates, candidates.index(target)

def split_sequences(user_items):
    
    train, val, test = [], [], []
    skipped = 0
    for seq in user_items.values():
        if len(seq) < 4:
            skipped += 1
            continue
        a = min(8 * len(seq) // 10, len(seq) - 2)
        b = a + max(1, len(seq) // 10)
        train.append(seq[:a])
        
        val.extend((seq, t) for t in range(a, b))
        test.extend((seq, t) for t in range(b, len(seq)))
    if not train or not val or not test:
        raise ValueError("Not enough interactions for train/validation/test")
    
    return train, val, test

train_seqs, val_seqs, test_seqs = split_sequences(user_items)


class TRMTrainDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = [seq for seq in sequences if len(seq) >= 2]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        t = np.random.randint(1, len(seq))
        hist = seq[:t]
        tgt = seq[t]
        return hist, tgt


class TRMTestDataset(Dataset):
    def __init__(self, test_pairs):
        self.test_pairs = test_pairs

    def __len__(self):
        return len(self.test_pairs)

    def __getitem__(self, idx):
        seq, position = self.test_pairs[idx]
        return seq[:position], seq[position]




def collate_fn(batch):
    B = len(batch)

    h_ids = torch.zeros(B, HIST_LEN, dtype=torch.long)
    h_mask = torch.zeros(B, HIST_LEN, dtype=torch.float32)
    c_ids = torch.zeros(B, CAND_SIZE, dtype=torch.long)
    t_pos = torch.zeros(B, dtype=torch.long)

    for i, (hist, tgt) in enumerate(batch):
        hist = hist[-HIST_LEN:]
        L = len(hist)

        
        for hid in hist:
            assert 0 <= hid < num_items, f"BAD HIST ID: {hid} (num_items={num_items}), user hist={hist}, target={tgt}"

        assert 0 <= tgt < num_items, f"BAD TARGET ID: {tgt} (num_items={num_items})"

        if L > 0:
            h_ids[i, -L:] = torch.tensor(hist, dtype=torch.long)
            h_mask[i, -L:] = 1.0

        candidates, tgt_idx = sample_candidates(set(hist), tgt)

        
        for cid in candidates:
            assert 0 <= cid < num_items, f"BAD CANDIDATE ID: {cid} (num_items={num_items}), candidates={candidates}"

        c_ids[i] = torch.tensor(candidates, dtype=torch.long)
        t_pos[i] = tgt_idx

    return h_ids, c_ids, h_mask, t_pos


train_loader = DataLoader(
    TRMTrainDataset(train_seqs),
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    TRMTestDataset(test_seqs),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)



class EMA:
    def __init__(self, model, decay=0.999):
        self.model = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, model):
        for ema_p, model_p in zip(self.model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1 - self.decay)


def collate_fn_full(batch):
    
    B = len(batch)
    h_ids = torch.zeros(B, HIST_LEN, dtype=torch.long)
    h_mask = torch.zeros(B, HIST_LEN, dtype=torch.float32)
    targets = torch.zeros(B, dtype=torch.long)
    hist_sets = []  

    for i, (hist, tgt) in enumerate(batch):
        hist_trunc = hist[-HIST_LEN:]
        L = len(hist_trunc)
        if L > 0:
            h_ids[i, -L:] = torch.tensor(hist_trunc, dtype=torch.long)
            h_mask[i, -L:] = 1.0
        targets[i] = tgt
        hist_sets.append(set(hist))  

    return h_ids, h_mask, targets, hist_sets


val_loader_full = DataLoader(
    TRMTestDataset(val_seqs),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn_full,
    generator=torch.Generator().manual_seed(seed)
)

test_loader_full = DataLoader(
    TRMTestDataset(test_seqs),
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn_full
)


@torch.no_grad()
def evaluate(model, loader, ks):
    model.eval()
    hits = {k: 0 for k in ks}
    ndcgs = {k: 0 for k in ks}
    precs = {k: 0 for k in ks}
    total = 0

    
    total_latency_ms = 0.0
    is_cuda = device.type == "cuda"

    for h, c, m, t in loader:
        h, c, m, t = h.to(device), c.to(device), m.to(device), t.to(device)
        
        
        if is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            import time
            start_time = time.time()

        # --- Inference Pass ---
        logits = model(h, c, m)[-1]
        # ----------------------

        if is_cuda:
            end_event.record()
            torch.cuda.synchronize()  # Wait for GPU to finish execution
            batch_latency = start_event.elapsed_time(end_event) # Returns milliseconds
        else:
            batch_latency = (time.time() - start_time) * 1000.0 # Convert seconds to ms

        total_latency_ms += batch_latency

        
        ranks = logits.argsort(dim=1, descending=True)
        for i in range(h.size(0)):
            rank = (ranks[i] == t[i]).nonzero(as_tuple=True)[0].item() + 1
            for k in ks:
                if rank <= k:
                    hits[k] += 1
                    ndcgs[k] += 1 / math.log2(rank + 1)
                    precs[k] += 1 / k
        total += h.size(0)

    
    avg_latency_per_user = total_latency_ms / total

    return {
        **{f"HR@{k}": hits[k]/total for k in ks},
        **{f"NDCG@{k}": ndcgs[k]/total for k in ks},
        **{f"Prec@{k}": precs[k]/total for k in ks},
        "Total_Latency_ms": total_latency_ms,
        "Avg_Latency_Per_User_ms": avg_latency_per_user
    }



@torch.no_grad()
def evaluate_full_ranking(model, loader, ks, num_items, chunk_size=4096):
    
    model.eval()
    hits = {k: 0 for k in ks}
    ndcgs = {k: 0 for k in ks}
    precs = {k: 0 for k in ks}
    total = 0
    total_latency_ms = 0.0
    is_cuda = device.type == "cuda"

    
    all_item_embs = model.item_embs.weight  

    for h, m, targets, hist_sets in loader:
        h = h.to(device)
        m = m.to(device)
        targets = targets.to(device)
        B = h.size(0)

        if is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            import time
            start_time = time.time()

        
        h_embs = model.item_embs(h)
        mask_ = m.unsqueeze(-1)
        x = (h_embs * mask_).sum(1) / (mask_.sum(1) + 1e-8)

        y = x.clone()
        z = torch.zeros_like(x)

        for _ in range(model.num_sup):
            for _ in range(model.num_inner):
                z = model.core(torch.cat([x, y, z], dim=-1))
            gate = model.correction_gate(torch.cat([x, y], dim=-1))
            z = z * (1 - gate) + x * gate
            delta = model.core(torch.cat([x, y, z], dim=-1))
            y = y + model.step_scale * torch.tanh(delta)
        
        scores = torch.empty(B, num_items, device=device)
        for start in range(0, num_items, chunk_size):
            end = min(start + chunk_size, num_items)
            scores[:, start:end] = y @ all_item_embs[start:end].T

        
        for i, hset in enumerate(hist_sets):
            banned = hset - {int(targets[i].item())}
            if banned:
                idx = torch.tensor(list(banned), device=device, dtype=torch.long)
                scores[i, idx] = float('-inf')

        
        target_scores = scores.gather(1, targets.unsqueeze(1))  
        ranks = (scores > target_scores).sum(dim=1) + 1  

        if is_cuda:
            end_event.record()
            torch.cuda.synchronize()
            batch_latency = start_event.elapsed_time(end_event)
        else:
            batch_latency = (time.time() - start_time) * 1000.0
        total_latency_ms += batch_latency

       
        ranks_cpu = ranks.cpu().numpy()
        for r in ranks_cpu:
            for k in ks:
                if r <= k:
                    hits[k] += 1
                    ndcgs[k] += 1.0 / math.log2(r + 1)
                    precs[k] += 1.0 / k
        total += B

    

    return {
        **{f"HR@{k}": hits[k] / total for k in ks},
        **{f"NDCG@{k}": ndcgs[k] / total for k in ks},
        **{f"Prec@{k}": precs[k] / total for k in ks},
        
    }


model = TRM_Sequential(item_embs_raw.to(device), EMB_DIM, NUM_SUP, NUM_INNER).to(device)
ema = EMA(model)

optimizer = torch.optim.Adam(model.parameters(), lr=TRM_LR)
criterion = nn.CrossEntropyLoss()



all_ids = []
for u, seq in user_items.items():
    all_ids.extend(seq)

all_ids = np.array(all_ids)


print("\nTraining")

best_val = float('-inf')
best_state = None
best_epoch = None

for epoch in range(TRM_EPOCHS):
    model.train()

    for h, c, m, t in train_loader:
        h, c, m, t = h.to(device), c.to(device), m.to(device), t.to(device)
        logits = model(h, c, m)

        loss = sum(
            (GAMMA ** (NUM_SUP - 1 - k)) *
            criterion(logits[k] / TEMP, t)
            for k in range(NUM_SUP)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update(model)

    metrics = evaluate_full_ranking(
        ema.model, val_loader_full, TOPK, num_items, chunk_size=4096)
    print(f"Epoch {epoch+1} | VAL | " +
          " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
    if metrics["NDCG@10"] > best_val:
        best_val = metrics["NDCG@10"]
        best_epoch = epoch + 1
        best_state = {k: v.detach().cpu().clone()
                      for k, v in ema.model.state_dict().items()}

if best_state is None:
    raise RuntimeError("No validation-selected checkpoint")
ema.model.load_state_dict(best_state)
metrics = evaluate_full_ranking(
    ema.model, test_loader_full, TOPK, num_items, chunk_size=4096)
print(f"TEST | selected epoch={best_epoch} | " +
      " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))
print("\nTraining complete.")
