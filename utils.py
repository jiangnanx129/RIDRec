import os
import copy
import math
import numpy as np
import pandas as pd
from collections import deque
import torch.nn as nn
import torch
import torch.nn.functional as F

def calculate_hit_loader(sorted_list,topk,true_items,hit_purchase,ndcg_purchase,mrr_purchase):
    true_items = true_items.tolist()
    for i in range(len(topk)):
        rec_list = sorted_list[:, -topk[i]:]
        # print(rec_list)
        # print(true_items)
        # print('...........')
        # break
        for j in range(len(true_items)):
            if true_items[j] in rec_list[j]:
                rank = topk[i] - np.argwhere(rec_list[j] == true_items[j])[0,0]
                # total_reward[i] += rewards[j]
                # if rewards[j] == r_click:
                #     hit_click[i] += 1.0
                #     ndcg_click[i] += 1.0 / np.log2(rank + 1)
                # else:
                hit_purchase[i] += 1.0
                ndcg_purchase[i] += 1.0 / np.log2(rank + 1)
                mrr_purchase[i] += 1.0/ rank

  
def evaluate_diff(model, diff, val_loader, device):

    total_purchase = 0.0
    hit_purchase=[0,0,0,0,0]
    ndcg_purchase=[0,0,0,0,0]
    mrr_purchase = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in val_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]

        #_, prediction = model.predict(seq, diff)
        _, prediction = model.predict(seq,  diff) # args.linespace
        #print(prediction.shape)
        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2=np.flip(topK,axis=1)
        calculate_hit_loader(sorted_list2,topk,target,hit_purchase,ndcg_purchase,mrr_purchase)
        total_purchase+=len(seq)

    hr_list = []
    ndcg_list = []
    mrr_list = []
    for i in range(len(topk)):
        hr_purchase=hit_purchase[i]/total_purchase
        ng_purchase=ndcg_purchase[i]/total_purchase
        mr_purchase=mrr_purchase[i]/total_purchase
        hr_list.append(hr_purchase)
        ndcg_list.append(ng_purchase)
        mrr_list.append(mr_purchase)
    print('{:<10s} {:<10s} {:<10s} '.format("ACC","ACC","ACC"))
    print('{:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0], (ndcg_list[0]), mrr_list[0]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('HR@'+str(topk[1]), 'HR@'+str(topk[2]), 'HR@'+str(topk[3]), 'HR@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[1], (hr_list[2]), hr_list[3], hr_list[4]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('NDCG@'+str(topk[1]), 'NDCG@'+str(topk[2]), 'NDCG@'+str(topk[3]), 'NDCG@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(ndcg_list[1], (ndcg_list[2]), ndcg_list[3], ndcg_list[4]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('MRR@'+str(topk[1]), 'MRR@'+str(topk[2]), 'MRR@'+str(topk[3]), 'MRR@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(mrr_list[1], (mrr_list[2]), mrr_list[3], mrr_list[4]))

    return ndcg_list[3]


def evaluate(model, val_loader, device, emb_type="both"):

    total_purchase = 0.0
    hit_purchase=[0,0,0,0,0]
    ndcg_purchase=[0,0,0,0,0]
    mrr_purchase = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in val_loader:
        seq = batch["seq"].to(device)
        len_seq = batch["len_seq"]
        target = batch["next"]

        #prediction = model.predict(seq,len_seq,target, emb_type)
        prediction = model.predict(seq)
        #print(prediction.shape)
        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2=np.flip(topK,axis=1)
        calculate_hit_loader(sorted_list2,topk,target,hit_purchase,ndcg_purchase,mrr_purchase)
        total_purchase+=len(seq)

    hr_list = []
    ndcg_list = []
    mrr_list = []
    for i in range(len(topk)):
        hr_purchase=hit_purchase[i]/total_purchase
        ng_purchase=ndcg_purchase[i]/total_purchase
        mr_purchase=mrr_purchase[i]/total_purchase
        hr_list.append(hr_purchase)
        ndcg_list.append(ng_purchase)
        mrr_list.append(mr_purchase)
    print('{:<10s} {:<10s} {:<10s} '.format("ACC","ACC","ACC"))
    print('{:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0], (ndcg_list[0]), mrr_list[0]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('HR@'+str(topk[1]), 'HR@'+str(topk[2]), 'HR@'+str(topk[3]), 'HR@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[1], (hr_list[2]), hr_list[3], hr_list[4]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('NDCG@'+str(topk[1]), 'NDCG@'+str(topk[2]), 'NDCG@'+str(topk[3]), 'NDCG@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(ndcg_list[1], (ndcg_list[2]), ndcg_list[3], ndcg_list[4]))
    print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('MRR@'+str(topk[1]), 'MRR@'+str(topk[2]), 'MRR@'+str(topk[3]), 'MRR@'+str(topk[4])))
    print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(mrr_list[1], (mrr_list[2]), mrr_list[3], mrr_list[4]))

    return ndcg_list[3]


@torch.no_grad()
def evaluate_probe(model, data_loader, device, which="fused", removal=None, Ks=(10, 20), return_dict=False):
    model.eval()

    
    def _as_1d_target(t):
        if t.dim() == 2 and t.size(1) == 1:
            return t.squeeze(1)
        return t

    def _metrics_from_topk(topk_idx, target, Ks):
        B, maxK = topk_idx.size()
        hits = (topk_idx == target.view(-1, 1))

        out = {}
        for K in Ks:
            hits_k = hits[:, :K]                 
            hit_any = hits_k.any(dim=1).float()  
            hr = hit_any.mean().item()

            pos = hits_k.float().argmax(dim=1)   
            has_hit = hit_any
            dcg = torch.zeros_like(has_hit)
            dcg = torch.where(
                has_hit > 0,
                1.0 / torch.log2(pos.float() + 2.0),
                dcg
            )
            ndcg = dcg.mean().item()

            out[f"HR@{K}"] = hr
            out[f"NDCG@{K}"] = ndcg
        return out

    sum_metrics = {f"HR@{K}": 0.0 for K in Ks}
    sum_metrics.update({f"NDCG@{K}": 0.0 for K in Ks})
    n_batches = 0

    maxK = max(Ks)

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = _as_1d_target(batch["next"].to(device))

        logits, aux = model.forward(seq, removal=removal)

        if which == "fused":
            scores = logits
        elif which == "l_s":
            scores = aux["l_s"]
        elif which == "l_c":
            scores = aux["l_c"]
        elif which == "l_sh":
            scores = aux["l_sh"]
        else:
            raise ValueError(f"Unknown which={which}")

        
        # get topK indices
        topk_idx = torch.topk(scores, k=maxK, dim=1, largest=True, sorted=True).indices  # (B,maxK)

        metrics = _metrics_from_topk(topk_idx, target, Ks)
        for k, v in metrics.items():
            sum_metrics[k] += v
        n_batches += 1

    # average over batches
    avg_metrics = {k: (v / max(n_batches, 1)) for k, v in sum_metrics.items()}

    if return_dict:
        return avg_metrics

    if f"NDCG@20" in avg_metrics:
        return avg_metrics["NDCG@20"]
    return avg_metrics[f"NDCG@{maxK}"]


@torch.no_grad()
def evaluate_probe2(model, data_loader, device, which="fused", removal=None, return_dict=True):
    model.eval()

    total_purchase = 0.0
    hit_purchase  = [0,0,0,0,0]
    ndcg_purchase = [0,0,0,0,0]
    mrr_purchase  = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]  # keep on CPU like your evaluate()

        logits, aux = model.forward(seq, removal=removal)

        if which == "fused":
            prediction = logits
        elif which == "l_s":
            prediction = aux["l_s"]
        elif which == "l_c":
            prediction = aux["l_c"]
        elif which == "l_sh":
            prediction = aux["l_sh"]
        else:
            raise ValueError(f"Unknown which={which}")

        # EXACTLY mimic your evaluate()
        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2 = np.flip(topK, axis=1)

        calculate_hit_loader(sorted_list2, topk, target, hit_purchase, ndcg_purchase, mrr_purchase)
        total_purchase += len(seq)

    # same normalization as evaluate()
    hr_list, ndcg_list, mrr_list = [], [], []
    for i in range(len(topk)):
        hr_list.append(hit_purchase[i] / total_purchase)
        ndcg_list.append(ndcg_purchase[i] / total_purchase)
        mrr_list.append(mrr_purchase[i] / total_purchase)

    out = {
        "ACC": hr_list[0],
        "NDCG@1": ndcg_list[0],
        "MRR@1": mrr_list[0],
        "HR@5": hr_list[1],  "NDCG@5": ndcg_list[1],  "MRR@5": mrr_list[1],
        "HR@10": hr_list[2], "NDCG@10": ndcg_list[2], "MRR@10": mrr_list[2],
        "HR@20": hr_list[3], "NDCG@20": ndcg_list[3], "MRR@20": mrr_list[3],
        "HR@50": hr_list[4], "NDCG@50": ndcg_list[4], "MRR@50": mrr_list[4],
    }
    
    out2 = {
    
        "HR@20": hr_list[3], "NDCG@20": ndcg_list[3], "MRR@20": mrr_list[3],
    }
    return out if return_dict else out2 


@torch.no_grad()
def evaluate_alpha(model, data_loader, device, alpha=1.0):
    model.eval()

    total_purchase = 0.0
    hit_purchase  = [0,0,0,0,0]
    ndcg_purchase = [0,0,0,0,0]
    mrr_purchase  = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]  # keep CPU like your evaluate()

        logits, aux = model.forward(seq, removal=None)

        l_sh = aux["l_sh"]
        l_s  = aux["l_s"]
        l_c  = aux["l_c"]
        g    = aux["g"]          

        w_sh = g[:, 0].view(-1, 1)
        w_s  = g[:, 1].view(-1, 1)
        w_c  = g[:, 2].view(-1, 1)

        denom = w_sh + w_c + alpha * w_s + 1e-12
        w_sh2 = w_sh / denom
        w_s2  = (alpha * w_s) / denom
        w_c2  = w_c / denom

        prediction = w_sh2 * l_sh + w_s2 * l_s + w_c2 * l_c

        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2 = np.flip(topK, axis=1)

        calculate_hit_loader(sorted_list2, topk, target, hit_purchase, ndcg_purchase, mrr_purchase)
        total_purchase += len(seq)

    out = {
        "HR@20":   hit_purchase[3]  / total_purchase,
        "NDCG@20": ndcg_purchase[3] / total_purchase,
        "MRR@20":  mrr_purchase[3]  / total_purchase,
    }
    return out


@torch.no_grad()
def evaluate_beta_ls(model, data_loader, device, beta=1.0):
    model.eval()
    total_purchase = 0.0
    hit_purchase  = [0,0,0,0,0]
    ndcg_purchase = [0,0,0,0,0]
    mrr_purchase  = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]

        logits, aux = model.forward(seq, removal=None)
        l_sh, l_s, l_c = aux["l_sh"], aux["l_s"], aux["l_c"]
        g = aux["g"]  

        w_sh = g[:,0].view(-1,1)
        w_s  = g[:,1].view(-1,1)
        w_c  = g[:,2].view(-1,1)

        prediction = w_sh*l_sh + w_c*l_c + w_s*(beta*l_s)

        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2 = np.flip(topK, axis=1)

        calculate_hit_loader(sorted_list2, topk, target, hit_purchase, ndcg_purchase, mrr_purchase)
        total_purchase += len(seq)

    return {"HR@20": hit_purchase[3]/total_purchase,
            "NDCG@20": ndcg_purchase[3]/total_purchase,
            "MRR@20": mrr_purchase[3]/total_purchase}


@torch.no_grad()
def eval_tail_rank_metrics(model, data_loader, device, mode="alpha", val=1.0):
    model.eval()
    Ks = [20, 100]

    total = 0
    hit = {K: 0.0 for K in Ks}
    ndcg = {K: 0.0 for K in Ks}

    ranks = []

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]
        if isinstance(target, torch.Tensor):
            target_np = target.squeeze(-1).cpu().numpy()
        else:
            target_np = np.array(target)

        logits, aux = model.forward(seq, removal=None)
        l_sh, l_s, l_c = aux["l_sh"], aux["l_s"], aux["l_c"]
        g = aux["g"]  # [sh,s,c]

        w_sh = g[:,0].view(-1,1)
        w_s  = g[:,1].view(-1,1)
        w_c  = g[:,2].view(-1,1)

        if mode == "alpha":
            alpha = float(val)
            denom = w_sh + w_c + alpha*w_s + 1e-12
            w_sh2 = w_sh / denom
            w_s2  = (alpha*w_s) / denom
            w_c2  = w_c / denom
            score = w_sh2*l_sh + w_s2*l_s + w_c2*l_c
        elif mode == "beta":
            beta = float(val)
            score = w_sh*l_sh + w_c*l_c + w_s*(beta*l_s)
        else:
            raise ValueError("mode must be 'alpha' or 'beta'")

       
        top100 = torch.topk(score, k=100, dim=1, largest=True, sorted=True).indices.cpu().numpy()  # (B,100)

        B = top100.shape[0]
        for i in range(B):
            t = target_np[i]
            row = top100[i]

            pos = np.where(row == t)[0]
            if len(pos) == 0:
                r = 101
            else:
                r = int(pos[0]) + 1  
                for K in Ks:
                    if r <= K:
                        hit[K] += 1.0
                        ndcg[K] += 1.0 / np.log2(r + 1)

            ranks.append(r)

        total += B

    ranks = np.array(ranks)
    out = {
        "HR@20": hit[20]/total, "NDCG@20": ndcg[20]/total,
        "HR@100": hit[100]/total, "NDCG@100": ndcg[100]/total,
        "MeanRank@100cap": ranks.mean(),
        "MedianRank@100cap": float(np.median(ranks)),
        "P(rank<=20)": float((ranks<=20).mean()),
        "P(rank<=100)": float((ranks<=100).mean()),
    }
    return out


@torch.no_grad()
def evaluate_gamma_uc(model, data_loader, device, gamma=1.0, removal="sem"):
    model.eval()
    total_purchase = 0.0
    hit_purchase  = [0,0,0,0,0]
    ndcg_purchase = [0,0,0,0,0]
    mrr_purchase  = [0,0,0,0,0]
    topk = [1,5,10,20,50]

    for batch in data_loader:
        seq = batch["seq"].to(device)
        target = batch["next"]

        logits, aux = model.forward(seq, removal=removal)
        l_sh, l_s, l_c = aux["l_sh"], aux["l_s"], aux["l_c"]
        g = aux["g"]  # [sh,s,c]

        w_sh = g[:,0].view(-1,1)
        w_s  = g[:,1].view(-1,1)
        w_c  = g[:,2].view(-1,1)

        # 关键：只放大 UC
        prediction = w_sh*l_sh + w_s*l_s + w_c*(gamma*l_c)

        _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
        topK = topK.cpu().detach().numpy()
        sorted_list2 = np.flip(topK, axis=1)

        calculate_hit_loader(sorted_list2, topk, target,
                             hit_purchase, ndcg_purchase, mrr_purchase)
        total_purchase += len(seq)

    return {
        "HR@20": hit_purchase[3] / total_purchase,
        "NDCG@20": ndcg_purchase[3] / total_purchase,
        "MRR@20": mrr_purchase[3] / total_purchase
    }


@torch.no_grad()
def evaluate_can(model, val_loader, device, emb_type="both"):
    hit_purchase  = [0,0,0,0,0]
    ndcg_purchase = [0,0,0,0,0]
    mrr_purchase  = [0,0,0,0,0]
    topk_full = [1,5,10,20,50]
    total_purchase = 0.0

    used_candidates = False
    last_eff_topk = None
    last_K = None

    for batch in val_loader:
        seq    = batch["seq"].to(device)
        target = batch["next"]

        prediction = model.predict(seq)  

        if "cans" in batch:
            used_candidates = True
            cands = batch["cans"].to(device)      
            K = int(cands.size(1))
            last_K = K

            logits_cands   = prediction.gather(1, cands)                  
            cand_rank_idx  = torch.argsort(logits_cands, dim=1, descending=True)
            ranked_global  = cands.gather(1, cand_rank_idx)               
            sorted_list2   = np.flip(ranked_global.cpu().numpy(), axis=1)

            eff_topk = sorted(set([k for k in topk_full if k <= K] + [K]))
            last_eff_topk = eff_topk

            calculate_hit_loader(sorted_list2, eff_topk, target,
                                 hit_purchase, ndcg_purchase, mrr_purchase)
        else:
            _, topK = prediction.topk(100, dim=1, largest=True, sorted=True)
            topK = topK.cpu().detach().numpy()
            sorted_list2 = np.flip(topK, axis=1)
            calculate_hit_loader(sorted_list2, topk_full, target,
                                 hit_purchase, ndcg_purchase, mrr_purchase)

        total_purchase += len(seq)

    
    def avg_slot(arr, i):
        return (arr[i] / total_purchase) if total_purchase > 0 else 0.0

    if used_candidates:
        ks = last_eff_topk
        m = len(ks)

        hr_vals   = [avg_slot(hit_purchase,  i) for i in range(m)]
        ndcg_vals = [avg_slot(ndcg_purchase, i) for i in range(m)]
        mrr_vals  = [avg_slot(mrr_purchase,  i) for i in range(m)]

        print(' '.join([f'HR@{k:<5d}'   for k in ks]))
        print(' '.join([f'{v:<10.6f}'   for v in hr_vals]))
        print(' '.join([f'NDCG@{k:<5d}' for k in ks]))
        print(' '.join([f'{v:<10.6f}'   for v in ndcg_vals]))
        print(' '.join([f'MRR@{k:<5d}'  for k in ks]))
        print(' '.join([f'{v:<10.6f}'   for v in mrr_vals]))

        k_ret = min(20, last_K)
        ret_idx = ks.index(k_ret)        
        return ndcg_vals[ret_idx]
    
    else:
        hr_list   = [avg_slot(hit_purchase,  i) for i in range(5)]
        ndcg_list = [avg_slot(ndcg_purchase, i) for i in range(5)]
        mrr_list  = [avg_slot(mrr_purchase,  i) for i in range(5)]

        print('{:<10s} {:<10s} {:<10s} '.format("ACC","ACC","ACC"))
        print('{:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0], ndcg_list[0], mrr_list[0]))
        print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('HR@1','HR@5','HR@20','HR@50'))
        print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(hr_list[0], hr_list[1], hr_list[3], hr_list[4]))
        print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('NDCG@1','NDCG@5','NDCG@20','NDCG@50'))
        print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(ndcg_list[0], ndcg_list[1], ndcg_list[3], ndcg_list[4]))
        print('{:<10s} {:<10s} {:<10s} {:<10s}'.format('MRR@1','MRR@5','MRR@20','MRR@50'))
        print('{:<10.6f} {:<10.6f} {:<10.6f} {:<10.6f}'.format(mrr_list[0], mrr_list[1], mrr_list[3], mrr_list[4]))

        return ndcg_list[3]  
