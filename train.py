from html import parser
import os
import time
import torch
import random
import numpy as np
import pandas as pd
import argparse
import logging
import pickle
from torch import nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from model import *
from utils import *

def build_optimizer(model, args):
    decay_id, decay_other, no_decay = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in n or "ln_" in n or "LayerNorm" in n:
            no_decay.append(p)
        elif "ID_embeddings" in n:
            decay_id.append(p)        
        else:
            decay_other.append(p)

    return torch.optim.Adam([
        {"params": decay_id, "weight_decay": args.l2_decay * 10.0},  
        {"params": decay_other, "weight_decay": args.l2_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, eps=1e-8)




class SeqDataset(Dataset):
    def __init__(self, data):
        self.seq_data = [torch.tensor(seq, dtype=torch.long) for seq in data['seq']]
        self.len_seq_data = [torch.tensor(len_seq, dtype=torch.long) for len_seq in data['len_seq']]
        self.next_data = [torch.tensor(next_val, dtype=torch.long) for next_val in data['next']]

    def __len__(self):
        return len(self.seq_data)

    def __getitem__(self, idx):
        return {'seq': self.seq_data[idx], 'len_seq': self.len_seq_data[idx], 'next': self.next_data[idx]}

def str2bool(s):
    if s not in {'False', 'True'}:
        raise ValueError('Not a valid boolean string')
    return s == 'True'

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

logging.getLogger().setLevel(logging.INFO)

def setup_seed(seed): 
     torch.manual_seed(seed)
     torch.cuda.manual_seed_all(seed)
     np.random.seed(seed)
     random.seed(seed)
     torch.backends.cudnn.deterministic = True

def parse_args():
    parser = argparse.ArgumentParser(description="Run supervised GRU.")
    parser.add_argument('--random_seed', type=int, default=22)
    
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate.')
    parser.add_argument('--lr_delay_rate', type=float, default=0.99)
    parser.add_argument('--lr_delay_epoch', type=int, default=100)
    parser.add_argument('--epoch', type=int, default=300,
                        help='Number of max epochs.')
    parser.add_argument('--data', nargs='?', default='ATV',
                        help='yc, ks, zhihu')
    parser.add_argument('--cuda', type=int, default=1,
                        help='cuda device.')
    parser.add_argument('--l2_decay', type=float, default=1e-6,
                        help='l2 loss reg coef.')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size.')
    parser.add_argument('--seq_len', type=int, default=50)
    parser.add_argument('--shared_dim', type=int, default=128)
    parser.add_argument('--alpha_sh', type=float, default=0.5)
    parser.add_argument('--alpha_s', type=float, default=0.5)
    parser.add_argument('--alpha_c', type=float, default=0.5)
    parser.add_argument('--lambda_align', type=float, default=0.04) 
    parser.add_argument('--lambda_align_seq', type=float, default=0.04)
    parser.add_argument('--lambda_align_item', type=float, default=0.04)
    parser.add_argument('--lambda_IB', type=float, default=0.03)
    parser.add_argument('--lambda_orth', type=float, default=0.003)
    parser.add_argument('--nce_temp', type=float, default=0.2) 
    parser.add_argument('--warmup_steps', type=int, default=2000)
    parser.add_argument('--log_interval', type=int, default=200)
    
    parser.add_argument('--num_blocks', default=2, type=int)
    parser.add_argument('--num_heads', default=1, type=int)
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                        help='dropout ')
    
    parser.add_argument('--loss_type', type=str, default="infoNCE")
    parser.add_argument('--neg_ratio', type=int, default=1,
                        help='#Negative:#Positive = neg_ratio.')
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='tao.')
    parser.add_argument('--beta', type=float, default=0.1,
                        help='scale of additional loss of RLMRec and LLMESR')
    
    parser.add_argument('--language_model_type', default="3small", type=str)
    parser.add_argument('--language_embs_scale', default=40, type=int)

   
    parser.add_argument('--hidden_dim', type=int, default=128,
                        help='Number of hidden factors, i.e., ID embedding size.')
    parser.add_argument('--ID_embs_init_type', type=str, default="normal")
    
    parser.add_argument('--model_type', type=str, default="UniSRec")
    parser.add_argument('--SR_aligement_type', type=str, default="con")

    

    return parser.parse_args()


if __name__ == '__main__':

    args = parse_args()
    setup_seed(args.random_seed)
    
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    key_words = vars(args)
    data_directory = './data/' + args.data 
    model_directory = './saved/' + args.data 
    
    key_words["language_embs_path"] = data_directory # 数据路径


    if args.model_type == "RIDRec":
        model = RIDRec(device, **key_words).to(device)
    

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-8, weight_decay=args.l2_decay)
    #scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=args.lr_delay_rate)
    
    total_params, trainable_params = count_parameters(model)

    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")

    print(key_words)

    train_data = pd.read_pickle(os.path.join(data_directory, 'train_data.df'))
    train_data.reset_index(inplace=True,drop=True)
    train_dataset = SeqDataset(train_data)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)

    val_data = pd.read_pickle(os.path.join(data_directory, 'val_data.df'))
    val_data.reset_index(inplace=True,drop=True)
    val_dataset = SeqDataset(val_data)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    test_data = pd.read_pickle(os.path.join(data_directory, 'test_data.df'))
    test_data.reset_index(inplace=True,drop=True)
    test_dataset = SeqDataset(test_data)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    best_ndcg20 = 0  
    patience = 50  
    counter = 0  

    step = 0
    T = 0.0
    t0 = time.time()
    val_ndcg20 = evaluate(model, val_loader, device)
    t1 = time.time() - t0
    print("\n using ",t1, "s ", "Eval Time Cost",T,"s.")
  
    for epoch in range(args.epoch):
        model.train()
        for batch in train_loader:
            
            batch_size = len(batch['seq'])
            seq = batch['seq'].to(device) 
            target = batch['next'].to(device) 
            
            optimizer.zero_grad()
            
            if args.loss_type == "CE":
                loss,loss_dict = model.calculate_ce_loss(seq, target)

            elif args.loss_type == "BCE":
                loss = model.calculate_bce_loss(seq, target, args.neg_ratio)
            elif args.loss_type == "infoNCE":
                loss = model.calculate_infonce_loss(seq,  target, args.neg_ratio, args.temperature)
                
            if args.model_type == "RLMRec":
                if args.SR_aligement_type == 'con':
                    recon_loss = model.reconstruct_con_loss()
                elif args.SR_aligement_type == 'gen':
                    recon_loss = model.reconstruct_gen_loss()
                loss = loss + args.beta * recon_loss
            
            if args.model_type == "LLMESR":
                recon_loss = model.reg_loss(seq)
                loss = loss + args.beta * recon_loss


            if loss_dict is not None and (step % args.log_interval == 0):
                print(
                    f"[step {step}] "
                    f"L_main={loss_dict['L_main']:.4f} "
                    f"L_sh={loss_dict['L_sh']:.4f} "
                    f"L_s={loss_dict['L_s']:.4f} "
                    f"L_c={loss_dict['L_c']:.4f} "
                    f"L_align_seq={loss_dict['L_align_seq']:.4f} "
                    f"L_align_item={loss_dict['L_align_item']:.4f} "
                    f"L_IB={loss_dict['L_IB']:.4f} "
                    f"L_orth={loss_dict['L_orth']:.4f}"
                )
                print(
                    f"          "
                    f"gate_mean=[{loss_dict['g_mean0']:.3f},{loss_dict['g_mean1']:.3f},{loss_dict['g_mean2']:.3f}] "
                    f"gate_std=[{loss_dict['g_std0']:.3f},{loss_dict['g_std1']:.3f},{loss_dict['g_std2']:.3f}] "
                    f"argmax_ratio=[{loss_dict['g_max0']:.2f},{loss_dict['g_max1']:.2f},{loss_dict['g_max2']:.2f}]"
                )
                print(
                    f"          "
                    f"logit_norm=[{loss_dict['lsh_norm']:.1f},{loss_dict['ls_norm']:.1f},{loss_dict['lc_norm']:.1f}] "
                    f"logit_std=[{loss_dict['lsh_std']:.3f},{loss_dict['ls_std']:.3f},{loss_dict['lc_std']:.3f}]"
                )


            loss.backward()
            optimizer.step()
            step+=1
            
        print("loss in epoch {} iteration {}: {}".format(epoch, step, loss.item())) 
        
        if (epoch+1) % 50 == 0:
            _ = evaluate(model, train_loader, device)
        if (epoch+1) % 1 == 0:
            model.eval()
            print('-------------------------- EVALUATE PHRASE --------------------------')
            t0 = time.time()
            val_ndcg20 = evaluate(model, val_loader, device)
            t1 = time.time() - t0
            print("\n using ",t1, "s ", "Eval Time Cost",T,"s.")

            model.train()
            tv_ndcg20 = val_ndcg20 
            if tv_ndcg20 > best_ndcg20:
                best_ndcg20 = tv_ndcg20
                counter = 0  
                print("\n best NDCG@20 is updated to ",best_ndcg20,"at epoch",epoch)
                if args.model_type == "RLMRec":
                    if args.SR_aligement_type == 'con':
                        epoch_str = f"{args.data}_{args.model_type}-con_rs{args.random_seed}_IDdim{args.hidden_dim}_Textdim{args.null_dim}_{args.lr}_{args.loss_type}_scale{args.language_embs_scale}_init{args.ID_embs_init_type}_beta{args.beta}.pth"
                    elif args.SR_aligement_type == 'gen':
                        epoch_str = f"{args.data}_{args.model_type}-gen_rs{args.random_seed}_IDdim{args.hidden_dim}_Textdim{args.null_dim}_{args.lr}_{args.loss_type}_scale{args.language_embs_scale}_init{args.ID_embs_init_type}_beta{args.beta}.pth"
                elif args.model_type == "LLMESR":
                    epoch_str = f"{args.data}_{args.model_type}_rs{args.random_seed}_IDdim{args.hidden_dim}_Textdim{args.null_dim}_{args.lr}_{args.loss_type}_scale{args.language_embs_scale}_init{args.ID_embs_init_type}_beta{args.beta}.pth"
                else:
                    epoch_str = f"{args.data}_{args.model_type}_rs{args.random_seed}_IDdim{args.hidden_dim}_Textdim{args.null_dim}_{args.lr}_{args.loss_type}_scale{args.language_embs_scale}_init{args.ID_embs_init_type}_new1lo_new1gate5_2_base.pth"
                    
                torch.save(model.state_dict(), model_directory + epoch_str)
            else:
                counter += 1
                if counter >= patience:
                    break   
            print('----------------------------------------------------------------')
            
    model.load_state_dict(torch.load(model_directory + epoch_str))
    items_emb =model.return_item_emb()
    model.eval()
    print('-------------------------- TEST RESULTS --------------------------')
    _ = evaluate(model, test_loader, device)
    print("Done.") 