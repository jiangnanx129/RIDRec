import os
import copy
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules import *

class Item_Embedding(nn.Module):
    def __init__(self, emb_pipline, **key_words):
        super(Item_Embedding, self).__init__()
        if key_words["data"] == "beauty":
            self.item_num = 12101
        elif key_words["data"] == "sports":
            self.item_num = 18357
        elif key_words["data"] == "toys":
            self.item_num = 11924
        elif key_words["data"] == "yelp": 
            self.item_num = 20033

        self.state_size = key_words["seq_len"]  

        self.construct_item_embeddings(emb_pipline, **key_words)
    
    def construct_item_embeddings(self, emb_pipline, **key_words):
        if emb_pipline == "ID":
            self.init_ID_embedding(key_words["hidden_dim"], key_words["ID_embs_init_type"])
        elif emb_pipline == "SI": # semantic initialization
            self.init_ID_embedding(key_words["hidden_dim"], "language_embeddings", **key_words)
        elif emb_pipline == "SR": # semantic reconstruction
            self.init_ID_embedding(key_words["hidden_dim"], key_words["ID_embs_init_type"], **key_words)
            language_embs = self.load_language_embeddings(key_words["language_embs_path"], key_words["language_model_type"], key_words["language_embs_scale"])
            #padding_emb = np.random.rand(language_embs.shape[1])  # padding ID embedding
            #language_embs = np.vstack([language_embs, padding_emb])
            self.language_embeddings = nn.Embedding.from_pretrained(
                torch.tensor(language_embs,dtype=torch.float32),
                freeze=True,
                )
        elif emb_pipline == "Dual_view": # Dual view modeling of LLNESR
            self.init_ID_embedding(key_words["hidden_dim"], "language_embeddings", **key_words) 
            language_embs = self.load_language_embeddings(key_words["language_embs_path"], key_words["language_model_type"], key_words["language_embs_scale"])
            padding_emb = np.random.rand(language_embs.shape[1])  # padding ID embedding
            language_embs = np.vstack([language_embs, padding_emb])
            self.language_embeddings = nn.Embedding.from_pretrained(
                torch.tensor(language_embs,dtype=torch.float32),
                freeze=True,
                padding_idx=self.item_num
                )
        elif emb_pipline == "AP": # Adaptive Projection
            language_embs = self.load_language_embeddings(key_words["language_embs_path"], key_words["language_model_type"], key_words["language_embs_scale"])
            padding_emb = np.random.rand(language_embs.shape[1])  # padding ID embedding
            language_embs = np.vstack([language_embs, padding_emb])
            self.language_embeddings = nn.Embedding.from_pretrained(
                torch.tensor(language_embs,dtype=torch.float32),
                freeze=True,
                padding_idx=self.item_num
                )
        elif emb_pipline == "WAP": # Adaptive Projection for whitened language embeddings
            key_words["item_frequency_flag"] = False
            key_words['standardization'] = True
            language_embs = self.semantic_space_decomposion( None, **key_words) 
            padding_emb = np.random.rand(language_embs.shape[1])  # padding ID embedding
            language_embs = np.vstack([language_embs, padding_emb])
            self.language_embeddings = nn.Embedding.from_pretrained(
                torch.tensor(language_embs,dtype=torch.float32),
                freeze=True, 
                padding_idx=self.item_num
                )
        elif emb_pipline == "AF": 
            cliped_language_embs = self.semantic_space_decomposion( key_words["hidden_dim"], **key_words)
            padding_emb = np.random.rand(cliped_language_embs.shape[1])  # padding ID embedding
            cliped_language_embs = np.vstack([cliped_language_embs, padding_emb])
            self.language_embeddings = nn.Embedding.from_pretrained(
                torch.tensor(cliped_language_embs,dtype=torch.float32),
                freeze=True,
                padding_idx=self.item_num
                )
            self.init_ID_embedding(self.nullity, key_words["ID_embs_init_type"])
            

    def load_language_embeddings(self, directory, language_model_type, scale):
        # language_embs = pd.read_pickle(os.path.join(directory, language_model_type + '_emb.pickle'))
        language_embs = pd.read_pickle(os.path.join(directory, 'e5_mistral_7b_emb.pickle')) 
        self.item_num = len(language_embs)
        self.language_dim = len(language_embs[0]) 
        return np.stack(language_embs) * scale 
    
    
    def init_ID_embedding(self, ID_dim, init_type, **key_words):
        if init_type == "language_embeddings":
            language_embs = self.load_language_embeddings(key_words["language_embs_path"], key_words["language_model_type"], key_words["language_embs_scale"])
            if self.language_dim == ID_dim: 
                padding_emb = np.random.rand(language_embs.shape[1])  # padding ID embedding
                language_embs = np.vstack([language_embs, padding_emb]) # get (N+1, d) 
                #language_embs = np.vstack([language_embs, padding_emb])
                self.ID_embeddings = nn.Embedding.from_pretrained(
                    torch.tensor(language_embs, dtype=torch.float32),
                    freeze=False,
                    padding_idx=self.item_num
                    )
            
            else:
                clipped_language_embs = self.semantic_space_decomposion(ID_dim, **key_words)
                padding_emb = np.random.rand(clipped_language_embs.shape[1])  # padding ID embedding
                clipped_language_embs = np.vstack([clipped_language_embs, padding_emb])
                #language_embs = np.vstack([language_embs, padding_emb])
                self.ID_embeddings = nn.Embedding.from_pretrained(
                    torch.tensor(clipped_language_embs, dtype=torch.float32),
                    freeze=False,
                    padding_idx=self.item_num
                    )
        else:
            self.ID_embeddings = nn.Embedding(
                num_embeddings=self.item_num+1,
                embedding_dim=ID_dim,
            )
            if init_type == "uniform": 
                nn.init.uniform_(self.ID_embeddings.weight, a=0.0, b=1.0)
            elif init_type == "normal": 
                nn.init.normal_(self.ID_embeddings.weight, 0, 1)
            elif init_type == "zeros": 
                nn.init.zeros_(self.ID_embeddings.weight)
            elif init_type == "ortho":
                nn.init.orthogonal_(self.ID_embeddings.weight, gain=1.0)
            elif init_type == "xavier":
                nn.init.xavier_uniform_(self.ID_embeddings.weight, gain=1.0)
            elif init_type == "sparse":
                nn.init.sparse_(self.ID_embeddings.weight, 0.01, std=1)
            else:
                raise NotImplementedError("This kind of init for ID embeddings is not implemented yet.")

       
    def semantic_space_decomposion(self, clipped_dim, **key_words):
        language_embs = self.load_language_embeddings(key_words["language_embs_path"], key_words["language_model_type"], key_words["language_embs_scale"])
        if not key_words["item_frequency_flag"]:
            # The default item distribution is a uniform distribution.
            self.language_mean = np.mean(language_embs, axis=0)
            cov = np.cov( language_embs - self.language_mean, rowvar=False)
        else: 
            items_pop = np.load(os.path.join(key_words["language_embs_path"], 'items_pop.npy'))
            items_freq_scale = 1.0 / items_pop.sum()
            items_freq = (items_pop*items_freq_scale).reshape(-1, 1)
            self.language_mean = np.sum(language_embs*items_freq, axis=0)
            cov = np.cov( (language_embs - self.language_mean)*np.sqrt(items_freq), rowvar=False)
            
        
        U, S, _ = np.linalg.svd(cov, full_matrices=False)
        
        
        if key_words["null_thres"] is not None: 
            indices_null = np.where(S <= key_words["null_thres"])[0]
            self.nullity = len(indices_null)
        elif key_words["null_dim"] is not None: 
            self.nullity = key_words["null_dim"] 
        #print("The Nullity is", self.nullity)
        #self.squared_singular_values = S
        #self.language_bases = U

        
        if clipped_dim is None:
            clipped_dim = self.language_dim 
        if key_words["cover"]: 
            clipped_dim = clipped_dim - self.nullity
        Projection_matrix = U[...,:clipped_dim]
        
        
        if key_words['standardization']: 
            Diagnals = np.sqrt(1/S)[:clipped_dim]
            Projection_matrix = Projection_matrix.dot(np.diag(Diagnals)) # V_{\lamda} into V_1

        
        clipped_language_embs = (language_embs-self.language_mean).dot(Projection_matrix)

        return clipped_language_embs

class SASRec_backbone(nn.Module):
    def __init__(self, device, **key_words):
        super(SASRec_backbone, self).__init__()
        

        if key_words["data"] == "beauty":
            self.item_num = 12101
        elif key_words["data"] == "sports":
            self.item_num = 18357
        elif key_words["data"] == "toys":
            self.item_num = 11924
        elif key_words["data"] == "yelp": 
            self.item_num = 20033

        self.seq_len = key_words["seq_len"] 

        
        self.dropout = key_words["dropout_rate"] 
        self.device = device
        self.ce_loss = nn.CrossEntropyLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        
        self.hidden_dim = key_words["hidden_dim"] 

        self.positional_embeddings = nn.Embedding(
            num_embeddings=self.seq_len,  
            embedding_dim=self.hidden_dim
        )
        # emb_dropout is added
        self.emb_dropout = nn.Dropout(self.dropout)
        self.ln_1 = nn.LayerNorm(self.hidden_dim)
        self.ln_2 = nn.LayerNorm(self.hidden_dim)
        self.ln_3 = nn.LayerNorm(self.hidden_dim)
        self.mh_attn = MultiHeadAttention(self.hidden_dim, self.hidden_dim, key_words["num_heads"], self.dropout)
        self.feed_forward = PositionwiseFeedForward(self.hidden_dim, self.hidden_dim, self.dropout)
        
    def embed_ID(self, x):
        #return self.item_embeddings.ID_embeddings(x)
        pass
    
    def return_item_emb(self,):
        #return self.item_embeddings.ID_embeddings.weight 
        pass
    
    def forward(self, sequences):
        
        inputs_emb = self.embed_ID(sequences)
        inputs_emb += self.positional_embeddings(torch.arange(self.seq_len).to(self.device))
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(sequences, self.item_num).float().unsqueeze(-1).to(self.device) 
        seq_normalized = self.ln_1(seq)
        
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        logits = ff_out[:,-1].squeeze() 
        return logits
    
    def predict(self, sequences):
        # inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        state_hidden = self.forward(sequences)
        item_embs = self.return_item_emb() 
        scores = torch.matmul(state_hidden, item_embs[:-1].transpose(0, 1))  # (B,|I|)
        return scores

    # sequences是（b，l）
    def calculate_ce_loss(self, sequences, target):
        seq_output = self.forward(sequences)
        item_embs = self.return_item_emb() # (|I|,d)
        #item_embs = self.item_emb.return_embs()
        logits = torch.matmul(seq_output, item_embs[:-1].transpose(0, 1)) # padding 12102--12101
        loss = self.ce_loss(logits, target)
        return loss
    
    def calculate_bce_loss(self, sequences, target, neg_ratio, emb_type="both"):
        
        batch_size = target.shape[0]
        neg_samples = torch.randint(0, self.item_num, (batch_size, neg_ratio))
        expanded_target = target.view(batch_size, 1).expand(batch_size, neg_ratio).cpu()
        #expanded_sequences = sequences.view(batch_size, -1, 1).expand(batch_size, sequences.shape[1], neg_ratio).cpu()
        #mask_target = neg_samples == expanded_target
        #mask_sequences = (neg_samples.unsqueeze(1).expand(-1, sequences.shape[1], -1) == expanded_sequences).any(dim=1)
        #mask = mask_target | mask_sequences
        mask = neg_samples == expanded_target
        while mask.any():
            new_samples = torch.randint(0, self.item_num, (batch_size, neg_ratio))
            neg_samples = torch.where(mask, new_samples, neg_samples)
            mask = neg_samples == expanded_target
            #mask_target = neg_samples == expanded_target
            #mask_sequences = (neg_samples.unsqueeze(1).expand(-1, sequences.shape[1], -1) == expanded_sequences).any(dim=1)
            #mask = mask_target | mask_sequences
        target_neg = neg_samples.to(target.device)

        #pos_embs = self.item_embeddings(target)
        pos_embs = self.embed_ID(target)
        neg_embs = self.embed_ID(target_neg)
        
        log_feats = self.forward(sequences)

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats.unsqueeze(1) * neg_embs).sum(dim=-1)

        pos_labels, neg_labels = torch.ones(pos_logits.shape, device=self.device), torch.zeros(neg_logits.shape, device=self.device)
        loss = self.bce_loss(pos_logits, pos_labels)
        loss += self.bce_loss(neg_logits, neg_labels)

        return loss
    
    def calculate_infonce_loss(self, sequences, target, neg_ratio, temperature, emb_type="both"):
        
        #sequences_set = set(sequences.view(-1).tolist())
        batch_size = target.shape[0]
        neg_samples = torch.randint(0, self.item_num, (batch_size, neg_ratio))
        expanded_target = target.view(batch_size, 1).expand(batch_size, neg_ratio).cpu()
        expanded_sequences = sequences.view(batch_size, -1, 1).expand(batch_size, sequences.shape[1], neg_ratio).cpu()
        #mask_target = neg_samples == expanded_target
        #mask_sequences = (neg_samples.unsqueeze(1).expand(-1, sequences.shape[1], -1) == expanded_sequences).any(dim=1)
        #mask = mask_target | mask_sequences
        mask = neg_samples == expanded_target
        while mask.any():
            new_samples = torch.randint(0, self.item_num, (batch_size, neg_ratio))
            neg_samples = torch.where(mask, new_samples, neg_samples)
            mask = neg_samples == expanded_target
            #mask_target = neg_samples == expanded_target
            #mask_sequences = (neg_samples.unsqueeze(1).expand(-1, sequences.shape[1], -1) == expanded_sequences).any(dim=1)
            #mask = mask_target | mask_sequences
        target_neg = neg_samples.to(target.device)

        #pos_embs = self.item_embeddings(target)
        pos_embs = self.embed_ID(target)
        neg_embs = self.embed_ID(target_neg)
        log_feats = self.forward(sequences)
        
        log_feats = F.normalize(log_feats, p=2, dim=-1)
        pos_embs = F.normalize(pos_embs, p=2, dim=-1)
        neg_embs = F.normalize(neg_embs, p=2, dim=-1)
        #normed_log_feats = log_feats / torch.sqrt(1e-8 + log_feats.square().sum(-1, keepdim=True))
        #normed_pos_embs = pos_embs / torch.sqrt(1e-8 + pos_embs.square().sum(-1, keepdim=True))
        #normed_neg_embs = neg_embs / torch.sqrt(1e-8 + neg_embs.square().sum(-1, keepdim=True))
        
        pos_logits = (log_feats * pos_embs).sum(dim=-1, keepdim=True)
        neg_logits = torch.bmm(neg_embs, log_feats.unsqueeze(-1)).squeeze(-1)
        
        logits = torch.cat([pos_logits, neg_logits], dim=-1)
        logits /= temperature
        
        labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)  # (batch_size,)
        loss = F.cross_entropy(logits, labels)
        return loss



def _info_nce(z1, z2, temperature: float = 0.2):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = (z1 @ z2.t()) / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, labels)

def _proj_residual(z, h, eps=1e-8):
    denom = (h * h).sum(dim=-1, keepdim=True).clamp_min(eps)
    coef = (z * h).sum(dim=-1, keepdim=True) / denom
    return z - coef * h

def _orth_frobenius(A, B):
    M = (A.t() @ B) / A.size(0)
    return (M * M).sum()

def _mean_pool_tokens(x, pad_mask):
    w = pad_mask.float().unsqueeze(-1)  
    x_sum = (x * w).sum(dim=1)          
    denom = w.sum(dim=1).clamp_min(1.0) 
    return x_sum / denom


def compute_orthogonality_loss(shared_repr, unique_repr):
    
    B, L, C = shared_repr.shape
    
    shared_repr = shared_repr - shared_repr.mean(dim=0, keepdim=True)
    unique_repr = unique_repr - unique_repr.mean(dim=0, keepdim=True)
    covariance_matrices = torch.einsum('blc, bld -> lcd', shared_repr, unique_repr) / B

    loss = torch.sum(covariance_matrices ** 2)

    return loss / L


def compute_orth_loss_with_mask(shared_repr, unique_repr, mask):
    
    M = torch.einsum('blc, bld -> lcd', shared_repr, unique_repr)
    loss_sum = (M * M).sum()
    total_valid_items = mask.sum()
    
    return loss_sum / torch.clamp(total_valid_items, min=1.0)

    
def _sample_batch_items(sequences, target, pad_id, item_num, max_items=2048):
    if target.dim() > 1:
        target = target.view(-1)
    x = torch.cat([sequences.view(-1), target], dim=0)
    x = x[x != pad_id]
    x = torch.unique(x)
    x = x[x < item_num]  
    if x.numel() > max_items:
        perm = torch.randperm(x.numel(), device=x.device)[:max_items]
        x = x[perm]
    return x


class SASRecEncoder(nn.Module):
    def __init__(self, seq_len, hidden_dim, num_heads, dropout, device):
        super().__init__()
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.device = device

        self.positional_embeddings = nn.Embedding(seq_len, hidden_dim)
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_dim)
        self.ln_2 = nn.LayerNorm(hidden_dim)
        self.ln_3 = nn.LayerNorm(hidden_dim)

        self.mh_attn = MultiHeadAttention(hidden_dim, hidden_dim, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_dim, hidden_dim, dropout)

    def forward(self, sequences, token_emb, pad_id):
        
        pos = self.positional_embeddings(torch.arange(self.seq_len, device=self.device))
        x = token_emb + pos
        x = self.emb_dropout(x)

        pad_mask = torch.ne(sequences, pad_id)  
        x = x * pad_mask.float().unsqueeze(-1)

        x_norm = self.ln_1(x)
        mh = self.mh_attn(x_norm, x)
        ff = self.feed_forward(self.ln_2(mh))
        ff = ff * pad_mask.float().unsqueeze(-1)
        ff = self.ln_3(ff)

        return ff[:, -1, :], pad_mask


class RIDRec(SASRec_backbone):

    def __init__(self, device, **key_words):
        super().__init__(device, **key_words)

        self.item_embeddings = Item_Embedding("Dual_view", **key_words)
        self.ds = self.item_embeddings.language_dim  
        self.dc = self.hidden_dim                     

        self.d_sh = key_words.get("shared_dim", self.dc)

        self.f_sh_s   = nn.Sequential(nn.Linear(self.ds, self.d_sh), nn.GELU())
        self.f_proj_s = nn.Sequential(nn.Linear(self.ds, self.d_sh), nn.GELU())
        self.f_sh_c   = nn.Sequential(nn.Linear(self.dc, self.d_sh), nn.GELU())
        self.f_proj_c = nn.Sequential(nn.Linear(self.dc, self.d_sh), nn.GELU())

        self.phi_sh = nn.Sequential(
            nn.Linear(2 * self.d_sh, self.dc),
            nn.GELU(),
            nn.Linear(self.dc, self.dc)
        )
        self.g_s = nn.Sequential(nn.Linear(self.d_sh, self.dc), nn.GELU())
        self.g_c = nn.Sequential(nn.Linear(self.d_sh, self.dc), nn.GELU())

        self.enc_sh = SASRecEncoder(self.seq_len, self.dc, key_words["num_heads"], self.dropout, self.device)
        self.enc_s  = SASRecEncoder(self.seq_len, self.dc, key_words["num_heads"], self.dropout, self.device)
        self.enc_c  = SASRecEncoder(self.seq_len, self.dc, key_words["num_heads"], self.dropout, self.device)

        self.gate = nn.Sequential(
            nn.Linear(3 * self.dc, 128),
            nn.GELU(),
            nn.Linear(128, 3)
        )


        self.normalize_logits = key_words.get("normalize_logits", False)

    def embed_ID(self, x):
        return self.item_embeddings.ID_embeddings(x)

    def return_item_emb(self):
        return self.item_embeddings.ID_embeddings.weight

    def _build_all_item_experts(self):
        
        ids = torch.arange(self.item_num, device=self.device, dtype=torch.long)  # 0..|I|-1

        id_emb  = self.item_embeddings.ID_embeddings(ids)            # (|I|, dc)
        sem_emb = self.item_embeddings.language_embeddings(ids)      # (|I|, ds) frozen

        Hs = self.f_sh_s(sem_emb)                                    # (|I|, d_sh)
        Hc = self.f_sh_c(id_emb)                                     # (|I|, d_sh)

        Zs = self.f_proj_s(sem_emb)                                  # (|I|, d_sh)
        Zc = self.f_proj_c(id_emb)                                   # (|I|, d_sh)

        Rs = _proj_residual(Zs, Hs)                                  # (|I|, d_sh)
        Rc = _proj_residual(Zc, Hc)                                  # (|I|, d_sh)

        Esh_item = self.phi_sh(torch.cat([Hs, Hc], dim=-1))          # (|I|, dc)
        Us_item  = self.g_s(Rs)                                      # (|I|, dc)
        Uc_item  = self.g_c(Rc)                                      # (|I|, dc)

        if self.normalize_logits:
            Esh_item = F.normalize(Esh_item, dim=-1)
            Us_item  = F.normalize(Us_item, dim=-1)
            Uc_item  = F.normalize(Uc_item, dim=-1)

        return Esh_item, Us_item, Uc_item, Hs, Hc

    def _gather_from_items(self, item_mat, sequences):
        pad_id = self.item_num
        seq = sequences.clamp(max=pad_id - 1)   
        tok = item_mat[seq]                     
        mask = (sequences != pad_id).float().unsqueeze(-1)
        return tok * mask, mask


    def forward(self, sequences):
        Esh_item, Us_item, Uc_item, Hs_item, Hc_item = self._build_all_item_experts()

        e_sh_tok, sh_mask = self._gather_from_items(Esh_item, sequences)  # (B,L,dc)
        u_s_tok, _ = self._gather_from_items(Us_item, sequences)   # (B,L,dc)
        u_c_tok, _ = self._gather_from_items(Uc_item, sequences)   # (B,L,dc)

        Hs_tok, _= self._gather_from_items(Hs_item, sequences)     # (B,L,d_sh)
        Hc_tok, _= self._gather_from_items(Hc_item, sequences)     # (B,L,d_sh)

        E_sh_seq, valid_mask = self.enc_sh(sequences, e_sh_tok, self.item_num)  # (B,dc)
        U_s_seq, _ = self.enc_s(sequences, u_s_tok, self.item_num)
        U_c_seq, _ = self.enc_c(sequences, u_c_tok, self.item_num)

        q_sh, q_s, q_c = E_sh_seq, U_s_seq, U_c_seq

        l_sh = q_sh @ Esh_item.t()  # (B,|I|)
        l_s  = q_s  @ Us_item.t()
        l_c  = q_c  @ Uc_item.t()

        g = F.softmax(self.gate(torch.cat([E_sh_seq, U_s_seq, U_c_seq], dim=-1)), dim=-1)  
        
        # mask_counts = sh_mask.sum(dim=1) 
        # e_sh_tok1 = (e_sh_tok).sum(dim=1) / mask_counts
        # u_s_tok1 = (u_s_tok).sum(dim=1) / mask_counts
        # u_c_tok1 = (u_c_tok).sum(dim=1) / mask_counts
        # g = F.softmax(self.gate(torch.cat([e_sh_tok1, u_s_tok1, u_c_tok1], dim=-1)), dim=-1)
        
        logits = g[:, 0:1] * l_sh + g[:, 1:2] * l_s + g[:, 2:3] * l_c

        hs_pool = _mean_pool_tokens(Hs_tok, valid_mask)  
        hc_pool = _mean_pool_tokens(Hc_tok, valid_mask)  

        aux = dict(
            E_sh_seq=E_sh_seq, U_s_seq=U_s_seq, U_c_seq=U_c_seq,
            l_sh=l_sh, l_s=l_s, l_c=l_c, g=g,
            hs_pool=hs_pool, hc_pool=hc_pool, 
            Hs_item=Hs_item,  
            Hc_item=Hc_item,
            Esh_item=Esh_item, Us_item=Us_item, Uc_item=Uc_item,
            e_sh_tok=e_sh_tok, u_s_tok=u_s_tok, u_c_tok=u_c_tok, sh_mask = sh_mask
        )
        return logits, aux

    def predict(self, sequences):
        logits, _ = self.forward(sequences)
        return logits

    def calculate_total_loss(self, sequences, target):
        self._step += 1
        do_log = (self._step % self.log_interval == 0)

        logits, aux = self.forward(sequences)

        L_main = self.ce_loss(logits, target)

        L_sh = self.ce_loss(aux["l_sh"], target)
        L_s  = self.ce_loss(aux["l_s"], target)
        L_c  = self.ce_loss(aux["l_c"], target)

        
        L_align_seq = _info_nce(aux["hs_pool"], aux["hc_pool"], temperature=self.nce_temp)

        ids = _sample_batch_items(sequences, target, self.item_num, self.item_num, max_items=self.max_align_items)
        Hs_b = aux["Hs_item"][ids]   
        Hc_b = aux["Hc_item"][ids]   
        L_align_item = _info_nce(Hs_b, Hc_b, temperature=self.nce_temp)

        tok_mask = (sequences != self.item_num).float()  
        L_IB = (aux["e_sh_tok"].pow(2).mean(dim=-1) * tok_mask).sum() / (tok_mask.sum() + 1e-8)

 
        L_orth = (
            compute_orth_loss_with_mask(aux["u_s_tok"], aux["e_sh_tok"], aux["sh_mask"]) +
            compute_orth_loss_with_mask(aux["u_c_tok"], aux["e_sh_tok"], aux["sh_mask"]) +
            compute_orth_loss_with_mask(aux["u_s_tok"], aux["u_c_tok"], aux["sh_mask"])
        )

        loss = (
            L_main
            + self.alpha_sh * L_sh + self.alpha_s * L_s + self.alpha_c * L_c
            + self.lambda_align_seq * L_align_seq + self.lambda_align_item * L_align_item
            + self.lambda_IB * L_IB
            + self.lambda_orth * L_orth
        )

        log_dict = None
        do_log = 1
        if do_log:
            with torch.no_grad():
                g = aux["g"]  

                g_mean = g.mean(dim=0)          
                g_std  = g.std(dim=0)           
                g_argmax = g.argmax(dim=-1)     

                g_max0 = (g_argmax == 0).float().mean()
                g_max1 = (g_argmax == 1).float().mean()
                g_max2 = (g_argmax == 2).float().mean()

                
                l_sh = aux["l_sh"]; l_s = aux["l_s"]; l_c = aux["l_c"]
                
                lsh_norm = l_sh.norm(dim=-1).mean().item()
                ls_norm  = l_s .norm(dim=-1).mean().item()
                lc_norm  = l_c .norm(dim=-1).mean().item()

                lsh_std = l_sh.std(dim=-1).mean().item()
                ls_std  = l_s .std(dim=-1).mean().item()
                lc_std  = l_c .std(dim=-1).mean().item()
                
                log_dict = {
                    "L_main": float(L_main.item()),
                    "L_sh": float(L_sh.item()),
                    "L_s": float(L_s.item()),
                    "L_c": float(L_c.item()),
                    "L_align_seq": float(L_align_seq.item()),
                    "L_align_item": float(L_align_item.item()),
                    "L_IB": float(L_IB.item()),
                    "L_orth": float(L_orth.item()),

                    # ---- gate stats ----
                    "g_mean0": float(g_mean[0].item()),
                    "g_mean1": float(g_mean[1].item()),
                    "g_mean2": float(g_mean[2].item()),
                    "g_std0": float(g_std[0].item()),
                    "g_std1": float(g_std[1].item()),
                    "g_std2": float(g_std[2].item()),
                    "g_max0": float(g_max0.item()),
                    "g_max1": float(g_max1.item()),
                    "g_max2": float(g_max2.item()),

                    "lsh_norm": float(lsh_norm),
                    "ls_norm":  float(ls_norm),
                    "lc_norm":  float(lc_norm),
                    "lsh_std":  float(lsh_std),
                    "ls_std":   float(ls_std),
                    "lc_std":   float(lc_std),
                }
        
        return loss, log_dict

        

    def calculate_ce_loss(self, sequences, target):
        return self.calculate_total_loss(sequences, target)

    def calculate_infonce_loss(self, sequences, target, neg_ratio, temperature, emb_type="both"):
        return self.calculate_total_loss(sequences, target)

    def calculate_bce_loss(self, sequences, target, neg_ratio, emb_type="both"):
        return self.calculate_total_loss(sequences, target)

