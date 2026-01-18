# -*- coding: utf-8 -*-

"""
TTARArec (Test-Time Adaptive Retrieval Augmented Recommender)
"""

import torch
import heapq
import scipy
import faiss
import random
import math
from faiss import normalize_L2
from torch import nn
import numpy as np
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import activation_layer, FeedForward
from recbole.model.sequential_recommender.pretrained_model_loader import PretrainedModelLoader
from recbole.utils.ttararec_utils import (
    compute_entropy, compute_kl_loss,
    build_faiss_index, build_collaborative_knowledge, build_collaborative_knowledge_val
)
import torch.nn.functional as F


class TTARArec(SequentialRecommender):
    def __init__(self, config, dataset):
        super(TTARArec, self).__init__(config, dataset)

        user_specified_loss_type = config['loss_type'] if 'loss_type' in config else 'CE'
        self.loss_type = user_specified_loss_type
        self.loss_fct = nn.CrossEntropyLoss()
        
        # Load pretrained model and freeze parameters
        self.pretrained_model = PretrainedModelLoader.load_model(config, dataset)
        self.pretrained_model.requires_grad_(False)
        
        self.hidden_size = self.pretrained_model.hidden_size
        self.hidden_act = getattr(self.pretrained_model, 'hidden_act', config['hidden_act'] if 'hidden_act' in config else 'gelu')
        self.initializer_range = config['initializer_range']
        self.training_neg_sample_num = config['training_neg_sample_num'] if 'training_neg_sample_num' in config else self.bpr_num_negatives
        
        # Retrieval parameters
        self.topk = config['top_k'] if 'top_k' in config else 10
        self.nprobe = config['nprobe'] if 'nprobe' in config else 1
        self.len_lower_bound = config["len_lower_bound"] if "len_lower_bound" in config else -1
        self.len_upper_bound = config["len_upper_bound"] if "len_upper_bound" in config else -1
        self.len_bound_reverse = config["len_bound_reverse"] if "len_bound_reverse" in config else True
        self.low_popular = config['low_popular'] if 'low_popular' in config else 100
       
        self.kl_loss_weight = config['kl_loss_weight'] if 'kl_loss_weight' in config else 1
        self.fusion_weight = None

        # Entropy computation: -1 means compute over all items
        entropy_topn_ratio = config['entropy_topn'] if 'entropy_topn' in config else -1
        if entropy_topn_ratio == -1:
            self.entropy_topn = -1
        else:
            self.entropy_topn = max(1, int(self.n_items * entropy_topn_ratio))

        self._build_retrieval_components(config)

        # Initialize knowledge base variables
        self.dataset = dataset
        self.user_id_list = None
        self.item_seq_len_all = None
        self.seq_emb_knowledge = None
        self.item_seq_knowledge = None
        self.tar_emb_knowledge = None
        self.tar_item_knowledge = None
        self.seq_emb_index = None
        self.tar_emb_index = None
        self.use_retrieval = False

    def _build_retrieval_components(self, config):
        self.fusion_n_heads = config['fusion_n_heads'] if 'fusion_n_heads' in config else 1
        self.fusion_inner_size = config['fusion_inner_size'] if 'fusion_inner_size' in config else 256
        self.fusion_dropout_prob = config['fusion_dropout_prob'] if 'fusion_dropout_prob' in config else 0
        self.fusion_layer_norm_eps = config['fusion_layer_norm_eps'] if 'fusion_layer_norm_eps' in config else 1e-12
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=self.fusion_n_heads,
            dropout=self.fusion_dropout_prob,
            batch_first=True,
            kdim=self.hidden_size,
            vdim=self.hidden_size
        )
        self.fusion_ffn = FeedForward(self.hidden_size, self.fusion_inner_size, self.fusion_dropout_prob, self.hidden_act, self.fusion_layer_norm_eps)
        self.fusion_position_embedding = nn.Embedding(self.topk, self.hidden_size)
        self._init_component_weights()

    def _init_component_weights(self):
        self.fusion_ffn.apply(self._init_weights)
        self.fusion_position_embedding.apply(self._init_weights)

    def _init_weights(self, module):
        """Weight initialization callback"""
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
            
    def get_item_embedding(self, item_ids):
        with torch.no_grad():
            return self.pretrained_model.item_embedding(item_ids)

    def forward(self, item_seq, item_seq_len):
        with torch.no_grad():
            return self.pretrained_model.forward(item_seq, item_seq_len)
    
    def fusion_forward(self, seq_output, key_sequences, value_sequences=None):
        """Cross-attention fusion mechanism"""
        if value_sequences is None:
            value_sequences = key_sequences
        query = seq_output.unsqueeze(1)
        key = key_sequences
        value = value_sequences
        fused_output, attn_weights = self.cross_attn(query, key, value, need_weights=True)
        fused_output = fused_output.squeeze(1)
        fused_output = self.fusion_ffn(fused_output)
        return fused_output

    def retrieve_seq_tar(self, queries, batch_user_id, batch_seq_len, topk=5, mode="train"):
        queries_cpu = queries.detach().cpu().numpy()
        normalize_L2(queries_cpu)
        _, I1 = self.seq_emb_index.search(queries_cpu, 8 * topk)
        # Filter out same-user sequences 
        I1_filtered = []
        for i, I_entry in enumerate(I1):
            current_user = batch_user_id[i]
            current_length = batch_seq_len[i]
            filtered_indices = [
                idx for idx in I_entry 
                if self.user_id_list[idx] != current_user or 
                (self.user_id_list[idx] == current_user and self.item_seq_len_all[idx] < current_length)
            ]
            I1_filtered.append(filtered_indices[:topk])
        I1_filtered = np.array(I1_filtered)
        
        retrieval_seqs = self.seq_emb_knowledge[I1_filtered]
        retrieval_item_seqs = self.item_seq_knowledge[I1_filtered]
        retrieval_tar_items = self.tar_item_knowledge[I1_filtered]
        return (
            torch.tensor(retrieval_seqs).to("cuda"), 
            torch.tensor(retrieval_item_seqs).to("cuda"),
            torch.tensor(retrieval_tar_items).to("cuda"),
        )

    def compute_retrieval_scores(self, retrieved_item_seqs, retrieved_tar_items, pos_items, item_seq, item_seq_len, batch_seq_len, enhanced_sequences=None):
        batch_size = pos_items.size(0)
        n_retrieved = enhanced_sequences.size(1) 
        pos_items_emb = self.get_item_embedding(pos_items)
        all_items_emb = self.pretrained_model.item_embedding.weight

        if enhanced_sequences is not None:
            if self.loss_type == 'CE':
                logits_k = torch.matmul(enhanced_sequences, all_items_emb.transpose(0, 1))
                ce_losses_k = F.cross_entropy(
                    logits_k.reshape(-1, logits_k.size(-1)),
                    pos_items.unsqueeze(1).expand(-1, n_retrieved).reshape(-1),
                    reduction='none'
                ).reshape(batch_size, n_retrieved)
                logits = -ce_losses_k  
        return torch.softmax(logits / 0.01, dim=1).detach()

    def compute_attention_scores(self, seq_output, key_sequences, value_sequences=None, enhanced_sequences=None):
        if enhanced_sequences is not None:
            key_sequences = enhanced_sequences
            value_sequences = enhanced_sequences
        query = seq_output.unsqueeze(1)
        _, attn_weights = self.cross_attn(query, key_sequences, value_sequences, need_weights=True, average_attn_weights=False)
        attn_weights = attn_weights.squeeze(2).mean(dim=1)
        return attn_weights

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        batch_user_id = interaction[self.USER_ID].detach().cpu().numpy()
        batch_seq_len = item_seq_len.detach().cpu().numpy()        

        retrieved_seqs, retrieved_item_seqs, retrieved_tar_items = self.retrieve_seq_tar(
            seq_output,
            batch_user_id, 
            batch_seq_len,
            topk=self.topk
        )

        target_embs = self.get_item_embedding(retrieved_tar_items)
        enhanced_sequences=target_embs
        
        fused_logits = self.prediction_fusion(
            seq_output, batch_user_id, batch_seq_len, 
            enhanced_sequences=enhanced_sequences
        )
            
        if self.loss_type == 'CE':
            rec_loss = self.loss_fct(fused_logits, pos_items)  

        retrieval_probs = self.compute_retrieval_scores(
            retrieved_item_seqs, retrieved_tar_items, pos_items, item_seq, item_seq_len, batch_seq_len,
            enhanced_sequences=enhanced_sequences
        )
        
        attention_probs = self.compute_attention_scores(
            seq_output, None, None, enhanced_sequences=enhanced_sequences
        ) 
        
        kl_loss = compute_kl_loss(attention_probs, retrieval_probs)

        total_loss = kl_loss * self.kl_loss_weight + rec_loss 
        return total_loss
    
    def build_collaborative_knowledge(self):
        results = build_collaborative_knowledge(self, self.dataset, device="cuda")
        self.seq_emb_knowledge, self.item_seq_knowledge, self.tar_emb_knowledge, \
        self.tar_item_knowledge, self.user_id_list, self.item_seq_len_all = results
        
        self._build_faiss_index()
        self.knowledge_built = True

    def build_collaborative_knowledge_val(self, val_dataset):
        results = build_collaborative_knowledge_val(self, val_dataset, device="cuda")
        self.seq_emb_knowledge, self.item_seq_knowledge, self.tar_emb_knowledge, \
        self.tar_item_knowledge, self.user_id_list, self.item_seq_len_all = results
        
        self._build_faiss_index()
        self.knowledge_built = True

    def _build_faiss_index(self):
        self.seq_emb_index = build_faiss_index(self.seq_emb_knowledge, self.hidden_size, self.nprobe)
        self.tar_emb_index = build_faiss_index(self.tar_emb_knowledge, self.hidden_size, self.nprobe)

    def enable_retrieval(self):
        self.use_retrieval = True

    def prediction_fusion(self, seq_output, batch_user_id, batch_seq_len, mode="train", enhanced_sequences=None):
        if enhanced_sequences is not None:
            retrieval_enhanced_output = self.fusion_forward(seq_output, enhanced_sequences)
        else:
            retrieved_seqs, retrieved_item_seqs, retrieved_tar_items = self.retrieve_seq_tar(
                seq_output, batch_user_id, batch_seq_len, topk=self.topk, mode=mode
            )
            target_embs = self.get_item_embedding(retrieved_tar_items)
            retrieval_enhanced_output = self.fusion_forward(seq_output, target_embs)
        
        all_items_emb = self.pretrained_model.item_embedding.weight
        logits1 = torch.matmul(seq_output, all_items_emb.transpose(0, 1))
        logits2 = torch.matmul(retrieval_enhanced_output, all_items_emb.transpose(0, 1))
        # Use fusion weight if set, otherwise use dynamic alpha
        if self.fusion_weight is not None:
            alpha = self.fusion_weight
            alpha_expanded = torch.tensor(alpha).to(logits1.device)
        else:
            alpha = compute_alpha_weights(logits1, logits2, self.entropy_topn, self.n_items)
            alpha_expanded = alpha.unsqueeze(-1)
        
        fused_logits = logits1 * alpha_expanded + logits2 * (1 - alpha_expanded)
        
        return fused_logits

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.get_item_embedding(test_item)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)

        if self.use_retrieval:
            batch_user_id = interaction[self.USER_ID].detach().cpu().numpy()
            batch_seq_len = item_seq_len.detach().cpu().numpy()
            scores = self.prediction_fusion(
                seq_output, batch_user_id, batch_seq_len, mode="test"
            )
        else:
            test_items_emb = self.pretrained_model.item_embedding.weight
            scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))
        
        return scores