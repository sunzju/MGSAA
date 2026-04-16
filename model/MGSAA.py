import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoConfig, AutoModel, AutoTokenizer
from layers.StandardNorm import Normalize
from math import sqrt

class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  
        x = self.flatten(x)  
        x = self.linear(x)   
        x = self.dropout(x)
        return x             

class ReplicationPad1d(nn.Module):
    def __init__(self, padding) -> None:
        super(ReplicationPad1d, self).__init__()
        self.padding = padding

    def forward(self, input: Tensor) -> Tensor:
        replicate_padding = input[:, :, -1].unsqueeze(-1).repeat(1, 1, self.padding[-1])
        output = torch.cat([input, replicate_padding], dim=-1)
        return output

class Patching(nn.Module):
    def __init__(self, patch_len, stride):
        super(Patching, self).__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = ReplicationPad1d((0, stride))      

    def forward(self, x):
        n_vars = x.shape[1] 
        x = self.padding_patch_layer(x)   
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3])) 
        return x, n_vars

class ClusterCenters(nn.Module):
    def __init__(self, embedding_dim, cluster_num, temperature=10):
        super(ClusterCenters, self).__init__()
        self.embedding_dim = embedding_dim
        self.cluster_num = cluster_num
        self.temperature = temperature
        self.norm = nn.LayerNorm(embedding_dim)
        self.mus = nn.Parameter(torch.randn(cluster_num, embedding_dim))  
        
    def forward(self, x):  
        x = self.norm(x)   # [B, patch_num, d_model]
        x_expanded = x.unsqueeze(2)   # [B, patch_num, 1, d_model]
        mus_expanded = self.mus.unsqueeze(0).unsqueeze(0)  # [1, 1, cluster_num, d_model]
        dist = torch.norm(x_expanded - mus_expanded, dim=-1)   
        logits = - (dist ** 2) / self.temperature  # [B, patch_num, cluster_num]
        z_p = F.softmax(logits, dim=-1)
        return z_p   

class TSCluster(nn.Module):
    def __init__(self, bkb_cls, bkb_kargs, hidden_dim, cluster_num, patch_num, text_init_logits, text_transition_logits):
        super(TSCluster, self).__init__()
        self.cluster_num = cluster_num
        self.patch_num = patch_num
        self.bkb = bkb_cls(**bkb_kargs)
        self.cluster_centers = ClusterCenters(hidden_dim, cluster_num)

        self.ts_init_logits = nn.Parameter(text_init_logits)
        self.ts_transition_logits = nn.Parameter(text_transition_logits)

    def forward(self, input_series):   
        emb_all = self.bkb(input_series)   # [B, patch_num, d_model]
        probs_obs = self.cluster_centers(emb_all)   # [B, patch_num, cluster_num]
        
        ts_pi = torch.softmax(self.ts_init_logits, dim=0)  # [cl]
        ts_A = torch.softmax(self.ts_transition_logits, dim=1)  # [cl,cl]

        alpha = ts_pi.unsqueeze(0).unsqueeze(0) * probs_obs[:, 0:1, :]  # [1,1,cl] * [B,1,cl]
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True) + 1e-9)
        all_alphas = [alpha] 
          
        for t in range(1, self.patch_num):
            prior = torch.matmul(all_alphas[-1], ts_A)  # [B,1,cl]*[cl,cl]=[B,cl,cl]
            likelihood = probs_obs[:, t:t+1, :] # [B,1,cl]
            posterior = prior * likelihood   # [B,cl,cl]
            posterior = posterior / (posterior.sum(dim=-1, keepdim=True) + 1e-9)
            all_alphas.append(posterior)

        cluster_probs = torch.cat(all_alphas, dim=1)
        return cluster_probs, emb_all

class TSAligner(nn.Module):
    def __init__(self, topk_token_embeddings, cluster_num, d_model, n_heads, d_llm, attention_dropout=0.1):
        super(TSAligner, self).__init__()
        self.topk_token_embeddings = nn.Parameter(topk_token_embeddings, requires_grad=False)
        self.cross_attn = CrossAttentionLayer(d_model, n_heads, d_llm, attention_dropout=attention_dropout)

    def forward(self, ts_emb, cluster_probs):   
        aligned_centers = self.cross_attn(ts_emb, self.topk_token_embeddings)
        final_semantic = torch.sum(cluster_probs.unsqueeze(-1) * aligned_centers, dim=2)
        return final_semantic

class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_llm=None, attention_dropout=0.1):
        super(CrossAttentionLayer, self).__init__()
        self.d_llm = d_llm
        self.n_heads = n_heads

        self.query_proj = nn.Linear(d_model, d_llm) 
        self.key_proj = nn.Linear(d_llm, d_llm)
        self.value_proj = nn.Linear(d_llm, d_llm)
        self.out_proj = nn.Linear(d_llm, d_llm)
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_emb, source_emb):
        """
        target_emb: (BS, L, d_model)
        source_emb: (K, Topk, d_llm)
        """
        B, L, _ = target_emb.shape
        K, Topk, _ = source_emb.shape
        
        # 1. Projections
        Q = self.query_proj(target_emb) # (BS, L, D)
        K_mem = self.key_proj(source_emb) # (K, Topk, D)
        V_mem = self.value_proj(source_emb) # (K, Topk, D)
        
        # 2. Attention Score
        scores = torch.einsum('bld, ktd -> blkt', Q, K_mem) 
        scores = scores / sqrt(self.d_llm)
        
        attn_weights = F.softmax(scores, dim=-1) # (BS, L, K, Topk)
        attn_weights = self.dropout(attn_weights)
        
        # 3. Weighted Values
        weighted_values = torch.einsum('blkt, ktd -> blkd', attn_weights, V_mem)
        
        return self.out_proj(weighted_values)
    

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff  
        self.d_llm = configs.llm_dim
        self.d_model = configs.d_model
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.cluster_num = configs.cluster_num
        self.topk = configs.topk
        self.n_heads = configs.n_heads

        self.device = torch.device('cuda' if torch.cuda.is_available() else "cpu")

        self.llm_path = configs.llm_path
        
        self.llm_config = AutoConfig.from_pretrained(self.llm_path)
        self.llm_config.num_hidden_layers = configs.llm_layers
        self.llm_config.output_attentions = False
        self.llm_config.output_hidden_states = True
            
        torch_dtype = torch.float32
        if 'llama' in self.llm_path.lower():
            torch_dtype = torch.bfloat16
            
        self.llm_model = AutoModel.from_pretrained(
            self.llm_path,
            trust_remote_code=True,
            local_files_only=True,
            config=self.llm_config,
            torch_dtype=torch_dtype 
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.llm_path,
            local_files_only=True,
            trust_remote_code=True
        )
            
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                pad_token = '[PAD]'
                self.tokenizer.add_special_tokens({'pad_token': pad_token})
                self.tokenizer.pad_token = pad_token
        
        
        self.llm_model = self.llm_model.to(self.device)

        for param in self.llm_model.parameters():
            param.requires_grad = False

        self.patch_num = (self.seq_len + self.stride - self.patch_len) // self.stride + 1
        if self.patch_num <= 0:
            raise ValueError(f"Invalid patch configuration: seq_len={self.seq_len}, patch_len={self.patch_len}, stride={self.stride}")

        self.word_embeddings = self.llm_model.get_input_embeddings().weight

        text_init_logits = torch.load(f"/hmm_results/initial_logits_32.pt", map_location='cpu').detach().to(self.device)
        text_transition_logits = torch.load(f"/hmm_results/transition_logits_32.pt", map_location='cpu').detach().to(self.device)
        text_emission_logits = torch.load(f"/hmm_results/emission_logits_32.pt", map_location='cpu').detach().to(self.device)
        text_B = torch.softmax(text_emission_logits, dim=1).to(self.device) 

        _, topk_indices = torch.topk(text_B, k=self.topk, dim=1)  

        self.topk_token_embeddings = self.word_embeddings[topk_indices]

        self.normalize_layers = Normalize(configs.enc_in, affine=False)

        self.patching = Patching(self.patch_len, self.stride)

        self.patch_projection = nn.Linear(self.patch_len, self.d_model)
        
        bkb_cls = nn.TransformerEncoder

        bkb_kargs = {
            'encoder_layer': nn.TransformerEncoderLayer(d_model=configs.d_model, nhead=configs.n_heads, batch_first=True),
            'num_layers': configs.e_layers
        }
        
        self.ts_cluster = TSCluster(bkb_cls, bkb_kargs, configs.d_model, self.cluster_num, self.patch_num, text_init_logits, text_transition_logits)

        self.ts_aligner = TSAligner(self.topk_token_embeddings, self.cluster_num, configs.d_model, self.n_heads, self.d_llm, attention_dropout=0.1)

        self.enc_to_llm_proj = nn.Linear(configs.d_model, self.d_llm)
        self.position_embedding = nn.Parameter(torch.randn(1, self.patch_num, self.d_llm))

        self.head_nf = self.d_llm * self.patch_num
        self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len, head_dropout=configs.dropout)
        
        
    def forward(self, x_enc):   
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out[:, -self.pred_len:, :] 
        return None
        
    def forecast(self, x_enc):
        x_enc = self.normalize_layers(x_enc, 'norm')  
        B, T, N = x_enc.size()
        x_enc = x_enc.permute(0, 2, 1).contiguous()  

        x_patched, n_vars = self.patching(x_enc)   # (B*N, patch_num, patch_len)
        enc_out = self.patch_projection(x_patched)  # (B*N, patch_num, d_model)
        
        cluster_probs, ts_embedding = self.ts_cluster(enc_out)  # (B*N, patch_num, d_model)
        
        semantic_feat = self.ts_aligner(ts_embedding, cluster_probs)
        residual_feat = self.enc_to_llm_proj(ts_embedding)
        llm_input = semantic_feat + residual_feat
        llm_input = llm_input + self.position_embedding

        dec_out = self.llm_model(inputs_embeds=llm_input).last_hidden_state  

        dec_out = torch.reshape(dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        dec_out = self.output_projection(dec_out)
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        
        dec_out = self.normalize_layers(dec_out, 'denorm')
        return dec_out