# -*- coding: utf-8 -*-


"""
TTARArec utility functions for evaluation and inference
"""

import torch
import numpy as np
import faiss
from faiss import normalize_L2
import torch.nn.functional as F
from logging import getLogger


def compute_entropy(logits, entropy_topn=-1, n_items=None):
    """
    计算预测分布的熵
    
    Args:
        logits: 模型输出的logits, shape: (batch_size, n_items)
        entropy_topn: 计算熵时使用的top-n项目数，-1表示使用所有项目
        n_items: 总项目数，用于计算entropy_topn
    
    Returns:
        entropy: 熵值, shape: (batch_size,)
    """
    if entropy_topn == -1:
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    else:
        topn_logits, _ = torch.topk(logits, k=min(entropy_topn, logits.size(-1)), dim=-1)
        probs = F.softmax(topn_logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
    return entropy


def compute_alpha_weights(logits1, logits2, entropy_topn=-1, n_items=None):
    """
    基于熵计算融合权重alpha
    
    Args:
        logits1: 第一个模型的logits
        logits2: 第二个模型的logits
        entropy_topn: 计算熵时使用的top-n项目数
        n_items: 总项目数
    
    Returns:
        alpha: 融合权重, shape: (batch_size,)
    """
    h1 = compute_entropy(logits1, entropy_topn, n_items)
    h2 = compute_entropy(logits2, entropy_topn, n_items)
    exp_h1 = torch.exp(1.0 / (1.0 + h1))
    exp_h2 = torch.exp(1.0 / (1.0 + h2))
    alpha = exp_h1 / (exp_h1 + exp_h2)
    return alpha


def compute_kl_loss(attention_probs, retrieval_probs):
    """
    计算注意力分布和检索分布之间的KL散度损失
    
    Args:
        attention_probs: 注意力权重分布
        retrieval_probs: 检索评分分布
    
    Returns:
        kl_div: KL散度损失
    """
    kl_div = F.kl_div(torch.log(attention_probs + 1e-8), retrieval_probs, reduction='batchmean')
    return kl_div


def build_faiss_index(embeddings, hidden_size, nprobe=1):
    """
    构建FAISS索引用于快速检索
    
    Args:
        embeddings: 嵌入向量, shape: (n_samples, hidden_size)
        hidden_size: 嵌入维度
        nprobe: FAISS搜索时的探测数量
    
    Returns:
        index: 构建好的FAISS索引
    """
    d = hidden_size
    nlist = 128
    
    embeddings_copy = np.array(embeddings, copy=True)
    normalize_L2(embeddings_copy)
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings_copy)
    index.add(embeddings_copy)
    index.nprobe = nprobe
    
    return index


def build_collaborative_knowledge(model, dataset, device="cuda"):
    """
    构建协同知识库
    
    Args:
        model: TTARArec模型实例
        dataset: 训练数据集
        device: 计算设备
    
    Returns:
        tuple: (seq_emb_knowledge, item_seq_knowledge, tar_emb_knowledge, 
                tar_item_knowledge, user_id_list, item_seq_len_all)
    """
    print("Building collaborative knowledge base...")
    seq_emb_knowledge, item_seq_knowledge = None, None
    tar_emb_knowledge, tar_item_knowledge = None, None
    user_id_list = None
    item_seq_len_all = None
    
    for batch_idx, interaction in enumerate(dataset):
        interaction = interaction.to(device)
        
        # 应用序列长度过滤
        if model.len_lower_bound != -1 or model.len_upper_bound != -1:
            if model.len_lower_bound != -1 and model.len_upper_bound != -1:
                look_up_indices = (interaction[model.ITEM_SEQ_LEN] >= model.len_lower_bound) * \
                                (interaction[model.ITEM_SEQ_LEN] <= model.len_upper_bound)
            elif model.len_upper_bound != -1:
                look_up_indices = interaction[model.ITEM_SEQ_LEN] < model.len_upper_bound
            else:
                look_up_indices = interaction[model.ITEM_SEQ_LEN] > model.len_lower_bound
                
            if model.len_bound_reverse:
                look_up_indices = ~look_up_indices
        else:
            look_up_indices = interaction[model.ITEM_SEQ_LEN] > -1
        
        item_seq = interaction[model.ITEM_SEQ][look_up_indices]
        item_seq_len = interaction[model.ITEM_SEQ_LEN][look_up_indices]
        item_seq_len_list = list(item_seq_len.detach().cpu().numpy())
        
        if isinstance(item_seq_len_all, list):
            item_seq_len_all.extend(item_seq_len_list)
        else:
            item_seq_len_all = item_seq_len_list
            
        seq_output = model.forward(item_seq, item_seq_len)
        tar_items = interaction[model.POS_ITEM_ID][look_up_indices]
        tar_items_emb = model.get_item_embedding(tar_items)
        user_id_cans = list(interaction[model.USER_ID][look_up_indices].detach().cpu().numpy())
        
        if isinstance(seq_emb_knowledge, np.ndarray):
            seq_emb_knowledge = np.concatenate((seq_emb_knowledge, seq_output.detach().cpu().numpy()), 0)
        else:
            seq_emb_knowledge = seq_output.detach().cpu().numpy()
            
        if isinstance(item_seq_knowledge, np.ndarray):
            item_seq_knowledge = np.concatenate((item_seq_knowledge, item_seq.detach().cpu().numpy()), 0)
        else:
            item_seq_knowledge = item_seq.detach().cpu().numpy()
            
        if isinstance(tar_emb_knowledge, np.ndarray):
            tar_emb_knowledge = np.concatenate((tar_emb_knowledge, tar_items_emb.detach().cpu().numpy()), 0)
        else:
            tar_emb_knowledge = tar_items_emb.detach().cpu().numpy()
            
        if isinstance(tar_item_knowledge, np.ndarray):
            tar_item_knowledge = np.concatenate((tar_item_knowledge, tar_items.detach().cpu().numpy()), 0)
        else:
            tar_item_knowledge = tar_items.detach().cpu().numpy()
            
        if isinstance(user_id_list, list):
            user_id_list.extend(user_id_cans)
        else:
            user_id_list = user_id_cans
    
    print(f"Collaborative knowledge base built: {len(user_id_list)} samples")
    return seq_emb_knowledge, item_seq_knowledge, tar_emb_knowledge, tar_item_knowledge, user_id_list, item_seq_len_all


def build_collaborative_knowledge_val(model, val_dataset, device="cuda"):
    """
    构建验证集的协同知识库（在训练知识库基础上扩展）
    
    Args:
        model: TTARArec模型实例
        val_dataset: 验证数据集
        device: 计算设备
    
    Returns:
        tuple: (seq_emb_knowledge, item_seq_knowledge, tar_emb_knowledge, 
                tar_item_knowledge, user_id_list, item_seq_len_all)
    """
    print("Building validation collaborative knowledge base...")
    
    if not hasattr(model, 'seq_emb_knowledge') or model.seq_emb_knowledge is None:
        raise ValueError("Training knowledge base not built, please call build_collaborative_knowledge() first")
    
    print("Reusing training knowledge base...")
    seq_emb_knowledge = model.seq_emb_knowledge.copy()
    item_seq_knowledge = model.item_seq_knowledge.copy()
    tar_emb_knowledge = model.tar_emb_knowledge.copy()
    tar_item_knowledge = model.tar_item_knowledge.copy()
    user_id_list = model.user_id_list.copy()
    item_seq_len_all = model.item_seq_len_all.copy()
    
    for batch_idx, batched_data in enumerate(val_dataset):
        interaction, history_index, swap_row, swap_col_after, swap_col_before = batched_data
        interaction = interaction.to(device)
        item_seq = interaction[model.ITEM_SEQ]
        item_seq_len = interaction[model.ITEM_SEQ_LEN]
        item_seq_len_list = list(item_seq_len.detach().cpu().numpy())
        item_seq_len_all.extend(item_seq_len_list)

        seq_output = model.forward(item_seq, item_seq_len)
        tar_items = interaction[model.POS_ITEM_ID]
        tar_items_emb = model.get_item_embedding(tar_items)
        user_id_cans = list(interaction[model.USER_ID].detach().cpu().numpy())
        
        seq_emb_knowledge = np.concatenate((seq_emb_knowledge, seq_output.detach().cpu().numpy()), 0)
        item_seq_knowledge = np.concatenate((item_seq_knowledge, item_seq.detach().cpu().numpy()), 0)
        tar_emb_knowledge = np.concatenate((tar_emb_knowledge, tar_items_emb.detach().cpu().numpy()), 0)
        tar_item_knowledge = np.concatenate((tar_item_knowledge, tar_items.detach().cpu().numpy()), 0)
        user_id_list.extend(user_id_cans)
    
    print(f"Validation knowledge base built: {len(user_id_list)} samples")
    return seq_emb_knowledge, item_seq_knowledge, tar_emb_knowledge, tar_item_knowledge, user_id_list, item_seq_len_all


def eval_ttararec(model_name='TTARArec', dataset=None, config_file_list=None, 
                  config_dict=None, model_path=None):
    """
    Evaluate a trained TTARArec model
    
    Args:
        model_name (str): Model name, default 'TTARArec'
        dataset (str): Dataset name (optional, can be loaded from checkpoint)
        config_file_list (list): Configuration file list (optional)
        config_dict (dict): Configuration dictionary (optional, will override checkpoint config)
        model_path (str): Path to the trained model checkpoint
    
    Returns:
        dict: Evaluation results including validation and test metrics
    
    Note:
        If dataset/config are not provided, they will be loaded from the checkpoint.
        The checkpoint contains the complete config used during training.
    """
    # Import here to avoid circular import
    from recbole.config import Config
    from recbole.data import create_dataset, data_preparation
    from recbole.utils.logger import init_logger
    from recbole.utils.utils import get_model, get_trainer, set_color, init_seed
    
    # Load checkpoint to get saved config
    logger_temp = getLogger()
    logger_temp.info(f"Loading checkpoint from: {model_path}")
    checkpoint = torch.load(model_path)
    saved_config = checkpoint['config']
    
    # Use saved config as base, override with provided config_dict if any
    if config_dict is None:
        config_dict = {}
    
    # Merge: saved config as base, user provided config_dict overrides it
    final_config_dict = dict(saved_config.final_config_dict)
    
    # Remove dataset_path from saved config to avoid path conflicts
    # Let Config regenerate the correct path based on dataset name
    if 'data_path' in final_config_dict:
        del final_config_dict['data_path']
    if 'dataset_path' in final_config_dict:
        del final_config_dict['dataset_path']
    
    final_config_dict.update(config_dict)
    
    # Use dataset from checkpoint if not provided
    if dataset is None:
        dataset = saved_config['dataset']
    
    # Create config
    config = Config(model=model_name, dataset=dataset, 
                   config_file_list=config_file_list, config_dict=final_config_dict)
    init_logger(config)
    logger = getLogger()
    
    # Initialize random seed for reproducibility
    init_seed(config['seed'], config['reproducibility'])
    logger.info(f"Random seed set to {config['seed']} with reproducibility={config['reproducibility']}")
    
    logger.info("="*50)
    logger.info("TTARArec Model Evaluation Mode")
    logger.info("="*50)
    logger.info(f"Loaded config from checkpoint: {model_path}")
    logger.info(f"Pretrained model type: {config['pretrained_model_type']}")
    logger.info(f"Pretrained model path: {config['pretrained_model_path']}")
    logger.info(config)
    
    # Load dataset
    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # Initialize model
    logger.info("Initializing TTARArec model...")
    model = get_model(config['model'])(config, train_data).to(config['device'])
    
    # Load trained model checkpoint
    logger.info("Loading model state dict from checkpoint...")
    model.load_state_dict(checkpoint['state_dict'])
    logger.info("Model loaded successfully!")
    
    # Build collaborative knowledge base
    logger.info("Building collaborative knowledge base...")
    model.build_collaborative_knowledge()
    logger.info("Collaborative knowledge base built successfully!")
    
    # Initialize trainer
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    
    # Evaluate original model (without retrieval augmentation)
    logger.info("="*50)
    logger.info("Original Model Evaluation (without retrieval)")
    logger.info("="*50)
    original_test_result = trainer.evaluate(test_data, load_best_model=False, show_progress=config['show_progress'])
    logger.info(set_color('Original model test result', 'yellow') + f': {original_test_result}')
    
    # Enable retrieval augmentation
    logger.info("="*50)
    logger.info("Enabling retrieval augmentation...")
    logger.info("="*50)
    model.enable_retrieval()
    
    # Build knowledge base with validation data
    logger.info("Building knowledge base with validation data...")
    model.build_collaborative_knowledge_val(valid_data)
    
    # Evaluate with retrieval augmentation
    logger.info("="*50)
    logger.info("Retrieval-Augmented Model Evaluation")
    logger.info("="*50)
    augmented_test_result = trainer.evaluate(test_data, load_best_model=False, show_progress=config['show_progress'])
    logger.info(set_color('Retrieval-augmented test result', 'green') + f': {augmented_test_result}')
    
    return {
        'original_test_result': original_test_result,
        'augmented_test_result': augmented_test_result
    }

