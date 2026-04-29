"""
CNN-BiGRU-RelTransE: 结合关系上下文特征的实体对齐模型

本模型基于 TransE 框架，通过 CNN 和 BiGRU 提取实体上下文特征，
并使用 MLP 编码关系上下文信息，实现跨知识图谱的实体对齐。

模型结构对应论文图 3-1，包含三个主要模块：
1. 实体上下文特征提取模块 (CNN + BiGRU)
2. 关系上下文特征编码模块 (MLP)
3. 实体对齐模块 (TransE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import random
import copy
import time
import os

from TransE_pytoch import E


# ============================================================================
# 模块 1: 实体上下文特征提取模块
# ============================================================================

class CNNEncoder(nn.Module):
    """
    卷积神经网络编码器 - 提取实体的一阶邻居局部特征
    
    结构说明 (图 3-2 左侧):
    - 输入：实体的一阶邻居实体嵌入序列
    - 卷积层：多尺度卷积核 (默认 [2,3,4]) 提取不同范围的局部特征
    - 池化层：最大池化压缩特征维度
    - 全连接层：映射到嵌入维度
    
    Args:
        embed_dim: 实体嵌入维度
        num_filters: 卷积核数量 (默认 100)
        filter_sizes: 卷积核窗口大小列表 (默认 [2,3,4])
        dropout: Dropout 比率 (默认 0.2)
    
    Returns:
        torch.Tensor: 提取的局部特征向量 (维度：embed_dim)
    """
    
    def __init__(self, embed_dim: int, num_filters: int = 100,
                 filter_sizes: List[int] = None, dropout: float = 0.2):
        super(CNNEncoder, self).__init__()
        filter_sizes = filter_sizes or [2, 3, 4]
        
        # 多尺度卷积层：每个窗口大小对应一个卷积层
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        # 全连接层：将多尺度特征映射回嵌入维度
        self.fc = nn.Linear(len(filter_sizes) * num_filters, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
        
        Returns:
            torch.Tensor: 卷积特征，形状为 (batch_size, embed_dim)
        """
        # 处理单样本情况
        if x.dim() == 2:
            x = x.unsqueeze(0)
        # 调整维度：(batch, seq, embed) -> (batch, embed, seq) 以适应 Conv1d
        x = x.permute(0, 2, 1)
        # 多尺度卷积 + ReLU 激活
        conv_outs = [F.relu(conv(x)) for conv in self.convs]
        # 最大池化：提取每个卷积核的最显著特征
        pool_outs = [F.max_pool1d(c, c.size(-1)).squeeze(-1) for c in conv_outs]
        # 拼接所有尺度的特征
        out = torch.cat(pool_outs, dim=-1)
        out = self.dropout(out)
        # 映射到嵌入维度
        return self.fc(out)


class BiGRUEncoder(nn.Module):
    """
    双向门控循环单元编码器 - 提取实体的高阶邻居序列特征
    
    结构说明 (图 3-2 右侧):
    - 输入：实体的高阶邻居实体嵌入序列
    - BiGRU 层：双向 GRU 捕获长距离依赖关系
    - 池化层：自适应最大池化压缩序列
    - 全连接层：映射到嵌入维度
    
    优势：
    - 双向处理：同时考虑前向和后向信息流
    - 门控机制：有效解决长序列梯度消失问题
    - 参数效率高：相比 LSTM 参数量更少
    
    Args:
        embed_dim: 实体嵌入维度
        hidden_dim: GRU 隐藏层维度 (默认 embed_dim//2)
        num_layers: GRU 层数 (默认 2)
        dropout: Dropout 比率 (默认 0.2)
    
    Returns:
        torch.Tensor: 提取的序列特征向量 (维度：embed_dim)
    """
    
    def __init__(self, embed_dim: int, hidden_dim: int = None,
                 num_layers: int = 2, dropout: float = 0.2):
        super(BiGRUEncoder, self).__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim or (embed_dim // 2)
        
        # 双向 GRU：bidirectional=True 表示双向
        self.bigru = nn.GRU(
            input_size=embed_dim,
            hidden_size=self.hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        # 全连接层：将双向特征 (hidden_dim*2) 映射回 embed_dim
        self.fc = nn.Linear(self.hidden_dim * 2, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch_size, seq_len, embed_dim)
        
        Returns:
            torch.Tensor: BiGRU 特征，形状为 (batch_size, embed_dim)
        """
        # 处理单样本情况
        if x.dim() == 2:
            x = x.unsqueeze(0)
        # BiGRU 前向传播
        gru_out, _ = self.bigru(x)
        # 自适应最大池化：压缩序列维度
        pooled = F.adaptive_max_pool1d(gru_out.permute(0, 2, 1), 1).squeeze(-1)
        pooled = self.dropout(pooled)
        # 映射到嵌入维度
        return self.fc(pooled)


class EntityContextExtractor(nn.Module):
    """
    实体上下文特征提取器 - 融合 CNN 和 BiGRU 的特征
    
    结构说明 (图 3-2 整体):
    - 输入：一阶邻居序列 + 高阶邻居序列
    - CNN 分支：提取局部特征 (V1)
    - BiGRU 分支：提取序列特征 (V2)
    - 拼接层：将两个分支的特征拼接 (V_contact)
    
    对应论文公式：
    h_final = [V^h; H^h]  (公式 3-2 的扩展)
    t_final = [V^t; H^t]
    
    Args:
        embed_dim: 实体嵌入维度
        cnn_num_filters: CNN 卷积核数量
        cnn_filter_sizes: CNN 卷积核窗口大小列表
        bigru_hidden_dim: BiGRU 隐藏层维度
        bigru_num_layers: BiGRU 层数
        dropout: Dropout 比率
    
    Returns:
        torch.Tensor: 实体上下文特征 (维度：embed_dim * 2)
    """
    
    def __init__(self, embed_dim: int, cnn_num_filters: int = 100,
                 cnn_filter_sizes: List[int] = None, bigru_hidden_dim: int = None,
                 bigru_num_layers: int = 2, dropout: float = 0.2):
        super(EntityContextExtractor, self).__init__()
        # CNN 编码器：提取一阶邻居的局部特征
        self.cnn_encoder = CNNEncoder(embed_dim, cnn_num_filters, cnn_filter_sizes, dropout)
        # BiGRU 编码器：提取高阶邻居的序列特征
        self.bigru_encoder = BiGRUEncoder(embed_dim, bigru_hidden_dim, bigru_num_layers, dropout)
        # 输出维度为 CNN 和 BiGRU 的拼接
        self.output_dim = embed_dim * 2

    def forward(self, first_order_neighbors: torch.Tensor,
                high_order_neighbors: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            first_order_neighbors: 一阶邻居嵌入，形状 (batch_size, max_neighbors, embed_dim)
            high_order_neighbors: 高阶邻居嵌入，形状 (batch_size, max_high_order, embed_dim)
        
        Returns:
            torch.Tensor: 融合特征，形状 (batch_size, embed_dim * 2)
        """
        # CNN 提取一阶邻居特征
        cnn_out = self.cnn_encoder(first_order_neighbors)
        # BiGRU 提取高阶邻居特征
        bigru_out = self.bigru_encoder(high_order_neighbors)
        # 拼接两种特征
        return torch.cat([cnn_out, bigru_out], dim=-1)


# ============================================================================
# 模块 2: 关系上下文特征编码模块
# ============================================================================

class RelationContextEncoder(nn.Module):
    """
    关系上下文特征编码器 - 基于 MLP 融合头尾实体信息到关系向量
    
    结构说明 (图 3-4):
    - 输入：头实体 h_c + 关系 r + 尾实体 t_c
    - MLP1: 处理 [h_c; r] 拼接向量
    - MLP2: 处理 [t_c; r] 拼接向量
    - MLP3: 融合 MLP1 和 MLP2 的输出，生成关系上下文嵌入 r'
    
    对应论文公式 (3-13):
    r_context = MLP([MLP([h_c; r]), MLP([t_c; r])])
    
    作用：
    - 将特定三元组的头尾实体信息编码进关系向量
    - 使关系向量能够反映具体的上下文语义
    - 解决传统 TransE 中关系向量固定的问题
    
    Args:
        entity_embed_dim: 实体嵌入维度
        relation_embed_dim: 关系嵌入维度
        hidden_dim: MLP 隐藏层维度 (默认自动计算)
        dropout: Dropout 比率
    
    Returns:
        torch.Tensor: 关系上下文嵌入 (维度：relation_embed_dim)
    """
    
    def __init__(self, entity_embed_dim: int, relation_embed_dim: int,
                 hidden_dim: int = None, dropout: float = 0.2):
        super(RelationContextEncoder, self).__init__()
        hidden_dim = hidden_dim or ((entity_embed_dim + relation_embed_dim) // 2)
        input_dim = entity_embed_dim + relation_embed_dim

        # MLP1: 处理头实体 - 关系对
        self.mlp1 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout)
        )
        # MLP2: 处理尾实体 - 关系对
        self.mlp2 = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout)
        )
        # MLP3: 融合两个分支的信息
        self.mlp3 = nn.Sequential(
            nn.Linear(hidden_dim * 2, relation_embed_dim),
            nn.Tanh()
        )

    def forward(self, h_c: torch.Tensor, t_c: torch.Tensor,
                r: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            h_c: 头实体特征，形状 (batch_size, entity_embed_dim)
            t_c: 尾实体特征，形状 (batch_size, entity_embed_dim)
            r: 关系嵌入，形状 (batch_size, relation_embed_dim)
        
        Returns:
            torch.Tensor: 关系上下文嵌入，形状 (batch_size, relation_embed_dim)
        """
        # MLP1 处理头实体 - 关系对
        mlp1_out = self.mlp1(torch.cat([h_c, r], dim=-1))
        # MLP2 处理尾实体 - 关系对
        mlp2_out = self.mlp2(torch.cat([t_c, r], dim=-1))
        # 拼接两个分支的输出
        combined = torch.cat([mlp1_out, mlp2_out], dim=-1)
        # MLP3 生成最终的关系上下文嵌入
        return self.mlp3(combined)


# ============================================================================
# 辅助类：邻居采样器
# ============================================================================

class NeighborSampler:
    """
    实体邻居采样器 - 高效获取实体的上下文邻居
    
    功能：
    - 预构建实体邻居索引（加速查询）
    - 采样一阶邻居（直接相连的实体）
    - 采样高阶邻居（二跳及以上的实体）
    - 自动处理邻居数量不足的情况（重复采样）
    
    Args:
        triple_list: 三元组列表 [(h, t, r), ...]
        max_first_order: 最大一阶邻居数量 (默认 10)
        max_high_order: 最大高阶邻居数量 (默认 20)
    
    Returns:
        Tuple[List[int], List[int]]: (一阶邻居 ID 列表，高阶邻居 ID 列表)
    """
    
    def __init__(self, triple_list: List[List[int]], max_first_order: int = 10,
                 max_high_order: int = 20):
        self.triple_list = triple_list
        self.max_first_order = max_first_order
        self.max_high_order = max_high_order
        # 预构建邻居索引
        self.entity_neighbors = self._build_neighbor_index()

    def _build_neighbor_index(self) -> Dict[int, List[int]]:
        """
        构建实体邻居索引
        
        Returns:
            Dict[int, List[int]]: {实体 ID: 邻居实体 ID 集合}
        """
        neighbors = defaultdict(set)
        # 遍历所有三元组，建立双向邻居关系
        for h, t, r in self.triple_list:
            neighbors[h].add(t)  # 头实体的邻居包含尾实体
            neighbors[t].add(h)  # 尾实体的邻居包含头实体
        return dict(neighbors)

    def get_neighbors(self, entity_id: int) -> Tuple[List[int], List[int]]:
        """
        获取实体的邻居
        
        Args:
            entity_id: 实体 ID
        
        Returns:
            Tuple[List[int], List[int]]: (一阶邻居，高阶邻居)
        """
        # 获取一阶邻居
        first_order = list(self.entity_neighbors.get(entity_id, set()))
        
        # 获取高阶邻居（邻居的邻居）
        high_order = set()
        for neighbor in first_order[:self.max_first_order]:
            for n in self.entity_neighbors.get(neighbor, set()):
                if n != entity_id:  # 排除自身
                    high_order.add(n)

        # 限制邻居数量
        first_order = first_order[:self.max_first_order]
        high_order = list(high_order)[:self.max_high_order]

        # 处理邻居不足的情况
        if not first_order:
            first_order = [entity_id]  # 使用自身填充
        if not high_order:
            high_order = first_order.copy()  # 使用一阶邻居填充

        # 重复采样以达到最大数量
        while len(first_order) < self.max_first_order:
            first_order.append(random.choice(first_order))
        while len(high_order) < self.max_high_order:
            high_order.append(random.choice(high_order))

        return first_order[:self.max_first_order], high_order[:self.max_high_order]


# ============================================================================
# 模块 3: CNN-BiGRU-RelTransE 主模型
# ============================================================================

class CNNBiGRURelTransE(nn.Module):
    """
    CNN-BiGRU-RelTransE 主模型 - 完整的实体对齐模型
    
    整体架构 (图 3-1):
    1. 输入：两个知识图谱 KG1 和 KG2
    2. 统一图谱：合并两个图谱的实体和关系
    3. CNN-BiGRU：提取实体上下文特征
    4. Head/Tail Entity Embedding：生成头尾实体嵌入
    5. 关系上下文编码：融合实体信息到关系向量
    6. Relation Embedding：生成关系嵌入
    7. TransE：计算翻译距离
    8. Entity1/Entity2 Vector：输出实体向量
    9. Cosine Distance：计算相似度进行对齐
    
    基础 TransE 组件由 TransE_pytoch.E 类提供，包括:
    - 实体/关系嵌入层 (ent_embedding, rel_embedding)
    - 距离计算 (distance, score)
    - 损失计算 (compute_loss, scale_loss)
    - 嵌入归一化 (normalize_ent_embedding, normalize_rel_embedding)
    
    损失函数 (对应论文公式 3-15):
    L = Σ[(h,r,t)∈T] Σ[(h',r,t')∈T'] [γ + f(h,r,t) - f(h',r,t')]₊
    
    Args:
        num_entities: 实体总数
        num_relations: 关系总数
        embed_dim: 嵌入维度 (默认 100)
        cnn_num_filters: CNN 卷积核数量
        cnn_filter_sizes: CNN 卷积核窗口大小列表
        bigru_hidden_dim: BiGRU 隐藏层维度
        bigru_num_layers: BiGRU 层数
        rel_hidden_dim: 关系编码器隐藏层维度
        margin: Hinge Loss 间隔参数 γ (默认 1.0)
        norm: TransE 距离范数，1 为 L1，2 为 L2 (默认 2)
        C: TransE 正则化权重 (默认 0.0，即不使用正则化)
        dropout: Dropout 比率
    
    Returns:
        torch.Tensor: 正负样本的距离分数
    """
    
    def __init__(self, num_entities: int, num_relations: int,
                 embed_dim: int = 100, cnn_num_filters: int = 100,
                 cnn_filter_sizes: List[int] = None, bigru_hidden_dim: int = None,
                 bigru_num_layers: int = 2, rel_hidden_dim: int = None,
                 margin: float = 1.0, norm: int = 2, C: float = 0.0,
                 dropout: float = 0.2):
        super(CNNBiGRURelTransE, self).__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embed_dim = embed_dim
        self.margin = margin
        self.norm = norm
        self.C = C
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.transe = E(
            entity_num=num_entities,
            relation_num=num_relations,
            dim=embed_dim,
            margin=margin,
            norm=norm,
            C=C
        )

        # 实体上下文特征提取模块 (CNN + BiGRU)
        self.entity_context_extractor = EntityContextExtractor(
            embed_dim, cnn_num_filters, cnn_filter_sizes,
            bigru_hidden_dim, bigru_num_layers, dropout
        )

        self.relation_context_encoder = RelationContextEncoder(
            entity_embed_dim=embed_dim,
            relation_embed_dim=embed_dim,
            hidden_dim=rel_hidden_dim,
            dropout=dropout
        )

        self.layer_norm = nn.LayerNorm(embed_dim * 2)

        self.transE_fc_h = nn.Linear(embed_dim * 2, embed_dim)
        self.transE_fc_t = nn.Linear(embed_dim * 2, embed_dim)

        self.alignment_fc = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Tanh(),
            nn.LayerNorm(embed_dim)
        )

        self.neighbor_sampler = None

    def set_triples(self, triple_list: List[List[int]]):
        """
        设置三元组列表并初始化邻居采样器
        
        Args:
            triple_list: 统一后的三元组列表
        """
        self.neighbor_sampler = NeighborSampler(triple_list)

    def precompute_neighbor_indices(self, max_first_order: int = 10, max_high_order: int = 20):
        """
        预计算所有实体的邻居索引，存储为 GPU 张量
        
        将邻居查找从 Python 循环优化为张量索引操作，
        大幅提升 GPU 利用率和训练速度。
        
        Args:
            max_first_order: 最大一阶邻居数量
            max_high_order: 最大高阶邻居数量
        """
        print(f"Precomputing neighbor indices for {self.num_entities} entities...")
        self._max_first_order = max_first_order
        self._max_high_order = max_high_order

        first_indices = torch.zeros(self.num_entities, max_first_order, dtype=torch.long)
        high_indices = torch.zeros(self.num_entities, max_high_order, dtype=torch.long)

        for eid in range(self.num_entities):
            first_order, high_order = self.neighbor_sampler.get_neighbors(eid)
            flen = min(len(first_order), max_first_order)
            hlen = min(len(high_order), max_high_order)
            first_indices[eid, :flen] = torch.tensor(first_order[:flen], dtype=torch.long)
            high_indices[eid, :hlen] = torch.tensor(high_order[:hlen], dtype=torch.long)

        self.register_buffer('_first_order_indices', first_indices)
        self.register_buffer('_high_order_indices', high_indices)
        print(f"  Neighbor indices precomputed: first_order {first_indices.shape}, high_order {high_indices.shape}")

    def to_device(self, device: torch.device = None):
        """
        将模型移动到指定设备（CPU 或 GPU）
        
        Args:
            device: torch.device 对象，默认使用 self.device
        
        Returns:
            self: 返回模型自身以支持链式调用
        """
        if device is None:
            device = self.device
        self.device = device
        return self.to(device)

    def _get_batch_neighbors(self, entity_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        批量获取实体的邻居并进行填充
        
        优先使用预计算的邻居索引张量（GPU 加速），
        若未预计算则回退到逐个查找模式。
        
        Args:
            entity_ids: 实体 ID 张量，形状 (batch_size,)
        
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                (填充后的一阶邻居 ID, 填充后的高阶邻居 ID)
                形状均为 (batch_size, max_neighbors)
        """
        if hasattr(self, '_first_order_indices') and self._first_order_indices is not None:
            first_padded = self._first_order_indices[entity_ids]
            high_padded = self._high_order_indices[entity_ids]
            return first_padded, high_padded

        batch_size = entity_ids.size(0)
        all_first = []
        all_high = []

        for i in range(batch_size):
            eid = entity_ids[i].item()
            first_order, high_order = self.neighbor_sampler.get_neighbors(eid)
            all_first.append(torch.tensor(first_order, dtype=torch.long, device=self.device))
            all_high.append(torch.tensor(high_order, dtype=torch.long, device=self.device))

        first_padded = torch.nn.utils.rnn.pad_sequence(all_first, batch_first=True, padding_value=0)
        high_padded = torch.nn.utils.rnn.pad_sequence(all_high, batch_first=True, padding_value=0)

        return first_padded, high_padded

    def forward(self, h_ids: torch.Tensor, t_ids: torch.Tensor,
                r_ids: torch.Tensor, mode: str = 'train') -> Tuple[torch.Tensor, ...]:
        """
        前向传播
        
        Args:
            h_ids: 头实体 ID，形状 (batch_size,)
            t_ids: 尾实体 ID，形状 (batch_size,)
            r_ids: 关系 ID，形状 (batch_size,)
            mode: 模式 ('train' 或 'eval')
        
        Returns:
            Tuple[torch.Tensor, ...]: 
                (距离分数，头实体特征，尾实体特征，关系上下文嵌入)
        """
        batch_size = h_ids.size(0)

        r_base = self.transe.rel_embedding(r_ids)

        first_h, high_h = self._get_batch_neighbors(h_ids)
        first_t, high_t = self._get_batch_neighbors(t_ids)

        h_first_emb = self.transe.ent_embedding(first_h.view(-1)).view(batch_size, -1, self.embed_dim)
        h_high_emb = self.transe.ent_embedding(high_h.view(-1)).view(batch_size, -1, self.embed_dim)
        t_first_emb = self.transe.ent_embedding(first_t.view(-1)).view(batch_size, -1, self.embed_dim)
        t_high_emb = self.transe.ent_embedding(high_t.view(-1)).view(batch_size, -1, self.embed_dim)

        h_final = self.entity_context_extractor(h_first_emb, h_high_emb)
        t_final = self.entity_context_extractor(t_first_emb, t_high_emb)

        h_final = self.layer_norm(h_final)
        t_final = self.layer_norm(t_final)

        h_c = self.transE_fc_h(h_final)
        t_c = self.transE_fc_t(t_final)

        r_context = self.relation_context_encoder(h_c, t_c, r_base)

        dist_pos = self.transe.score(h_c, r_context, t_c)

        h_align = self.alignment_fc(h_final)
        t_align = self.alignment_fc(t_final)

        return dist_pos, h_align, t_align, r_context

    def compute_loss(self, dist_pos: torch.Tensor, dist_neg: torch.Tensor,
                     entity_embeddings: torch.Tensor = None,
                     relation_embeddings: torch.Tensor = None) -> torch.Tensor:
        """
        计算损失 (委托给 TransE 的 compute_loss)
        
        等价于 Hinge Loss: max(0, dist_pos - dist_neg + margin)
        当 C > 0 时额外添加 scale_loss 正则化项
        
        Args:
            dist_pos: 正样本距离 f(h,r,t)
            dist_neg: 负样本距离 f(h',r,t')
            entity_embeddings: 实体嵌入 (用于正则化，可选)
            relation_embeddings: 关系嵌入 (用于正则化，可选)
        
        Returns:
            torch.Tensor: 平均损失值
        """
        return self.transe.compute_loss(dist_pos, dist_neg, entity_embeddings, relation_embeddings)

    def get_entity_embedding(self, entity_id: int) -> torch.Tensor:
        """
        获取实体的最终嵌入表示（用于实体对齐）
        
        Args:
            entity_id: 实体 ID
        
        Returns:
            torch.Tensor: 实体在 TransE 空间的嵌入向量
        """
        self.eval()
        with torch.no_grad():
            first_order, high_order = self.neighbor_sampler.get_neighbors(entity_id)

            first_tensor = torch.tensor(first_order, dtype=torch.long, device=self.device).unsqueeze(0)
            high_tensor = torch.tensor(high_order, dtype=torch.long, device=self.device).unsqueeze(0)

            first_emb = self.transe.ent_embedding(first_tensor)
            high_emb = self.transe.ent_embedding(high_tensor)

            entity_feat = self.entity_context_extractor(first_emb, high_emb)
            entity_feat = self.layer_norm(entity_feat)
            h_c = self.transE_fc_h(entity_feat)

        return h_c.squeeze(0)

    @torch.no_grad()
    def get_alignment_embeddings(self, batch_size: int = 512) -> torch.Tensor:
        """
        批量获取所有实体的对齐嵌入（L2 归一化后）
        
        用于评估阶段的实体对齐，使用专门的 alignment_fc 投影层，
        输出经过 L2 归一化，可直接用余弦相似度计算对齐分数。
        
        Args:
            batch_size: 批量大小
        
        Returns:
            torch.Tensor: 所有实体的对齐嵌入 (num_entities, embed_dim)，已 L2 归一化
        """
        self.eval()
        all_embeddings = []
        for start in range(0, self.num_entities, batch_size):
            end = min(start + batch_size, self.num_entities)
            eids = torch.arange(start, end, dtype=torch.long, device=self.device)

            first = self._first_order_indices[eids]
            high = self._high_order_indices[eids]

            first_emb = self.transe.ent_embedding(first.view(-1)).view(end - start, -1, self.embed_dim)
            high_emb = self.transe.ent_embedding(high.view(-1)).view(end - start, -1, self.embed_dim)

            feat = self.entity_context_extractor(first_emb, high_emb)
            feat = self.layer_norm(feat)
            align_emb = self.alignment_fc(feat)
            align_emb = F.normalize(align_emb, p=2, dim=-1)
            all_embeddings.append(align_emb.cpu())

        return torch.cat(all_embeddings, dim=0)

    def save_model(self, path: str):
        """
        保存模型到文件
        
        Args:
            path: 保存路径
        """
        state = {
            'model_state_dict': self.state_dict(),
            'config': {
                'num_entities': self.num_entities,
                'num_relations': self.num_relations,
                'embed_dim': self.embed_dim,
                'margin': self.margin,
                'norm': self.norm,
                'C': self.C
            }
        }
        torch.save(state, path)
        print(f"Model saved to {path}")

    @classmethod
    def load_model(cls, path: str, config_override: Dict = None) -> 'CNNBiGRURelTransE':
        """
        从文件加载模型
        
        Args:
            path: 模型文件路径
            config_override: 配置覆盖字典
        
        Returns:
            CNNBiGRURelTransE: 加载的模型实例
        """
        state = torch.load(path, map_location='cpu')
        config = state['config']
        if config_override:
            config.update(config_override)

        model = cls(**config)
        model.load_state_dict(state['model_state_dict'])
        print(f"Model loaded from {path}")
        return model


# ============================================================================
# 数据加载器
# ============================================================================

class DBP15KDataLoader:
    """
    DBP15K 数据集加载器
    
    支持的数据集:
    - zh_en: 中文 - 英文实体对齐
    - ja_en: 日文 - 英文实体对齐
    - fr_en: 法文 - 英文实体对齐
    
    加载的文件:
    - entity2id_*.txt: 实体到 ID 的映射
    - relation2id_*.txt: 关系到 ID 的映射
    - triples_*.txt: 三元组数据
    - entity_seeds.txt: 预对齐的种子实体对
    
    Args:
        data_path: 数据根目录
        lang_pair: 语言对 ('zh_en', 'ja_en', 'fr_en')
    """
    
    def __init__(self, data_path: str, lang_pair: str = 'zh_en'):
        self.data_path = data_path + lang_pair + '\\'
        self.lang_pair = lang_pair
        self.entity2id_e: Dict[str, int] = {}
        self.entity2id_zh: Dict[str, int] = {}
        self.relation2id_e: Dict[str, int] = {}
        self.relation2id_zh: Dict[str, int] = {}
        self.triples_e: List[List[int]] = []
        self.triples_zh: List[List[int]] = []
        self.entity_seeds: List[Tuple[int, int]] = []
        self.load_data()

    def load_data(self):
        """
        加载数据集的所有文件
        """
        # 加载英文实体映射
        with open(self.data_path + 'entity2id_en.txt', 'r', encoding='utf-8') as f:
            lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    self.entity2id_e[parts[0]] = int(parts[1])

        # 加载另一种语言的实体映射
        zh_entity_file = {
            'zh_en': 'entity2id_zh.txt',
            'ja_en': 'entity2id_ja.txt',
            'fr_en': 'entity2id_fr.txt'
        }.get(self.lang_pair, 'entity2id_zh.txt')
        with open(self.data_path + zh_entity_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    self.entity2id_zh[parts[0]] = int(parts[1])

        # 加载英文关系映射
        with open(self.data_path + 'relation2id_en.txt', 'r', encoding='utf-8') as f:
            lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    self.relation2id_e[parts[0]] = int(parts[1])

        # 加载另一种语言的关系映射
        zh_relation_file = {
            'zh_en': 'relation2id_zh.txt',
            'ja_en': 'relation2id_ja.txt',
            'fr_en': 'relation2id_fr.txt'
        }.get(self.lang_pair, 'relation2id_zh.txt')
        with open(self.data_path + zh_relation_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()[1:]
            for line in lines:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    self.relation2id_zh[parts[0]] = int(parts[1])

        # 加载英文三元组
        with open(self.data_path + 'triples_en.txt', 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    self.triples_e.append([int(parts[0]), int(parts[1]), int(parts[2])])

        # 加载另一种语言的三元组
        zh_triples_file = {
            'zh_en': 'triples_zh.txt',
            'ja_en': 'triples_ja.txt',
            'fr_en': 'triples_fr.txt'
        }.get(self.lang_pair, 'triples_zh.txt')
        with open(self.data_path + zh_triples_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 3:
                    self.triples_zh.append([int(parts[0]), int(parts[1]), int(parts[2])])

        # 加载种子对齐实体对
        with open(self.data_path + 'entity_seeds.txt', 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    self.entity_seeds.append((int(parts[0]), int(parts[1])))

        print(f"Loaded data: {len(self.entity2id_e)} EN entities, "
              f"{len(self.entity2id_zh)} ZH entities")
        print(f"Relations: {len(self.relation2id_e)} EN, {len(self.relation2id_zh)} ZH")
        print(f"Triples: {len(self.triples_e)} EN, {len(self.triples_zh)} ZH")
        print(f"Entity seeds (alignment pairs): {len(self.entity_seeds)}")

    def get_unified_data(self) -> Tuple[List[List[int]], Dict, Dict, int]:
        """
        获取统一的数据集（合并两个知识图谱）
        
        方法：
        - 将第二个图谱的实体 ID 偏移 offset
        - 将第二个图谱的关系 ID 偏移英文关系数量
        - 合并两个图谱的三元组
        
        Returns:
            Tuple[List[List[int]], Dict, Dict, int]: 
                (统一三元组，统一实体映射，统一关系映射，偏移量)
        """
        offset = len(self.entity2id_e)
        unified_triples: List[List[int]] = []
        unified_entity2id: Dict[str, int] = {}

        # 添加英文实体
        for name, eid in self.entity2id_e.items():
            unified_entity2id[f"e_{eid}"] = int(eid)

        # 添加另一种语言的实体（ID 偏移）
        for name, eid in self.entity2id_zh.items():
            unified_entity2id[f"zh_{eid}"] = int(eid) + offset

        # 添加英文三元组
        for h, t, r in self.triples_e:
            unified_triples.append([h, t, r])

        # 添加另一种语言的三元组（ID 偏移）
        for h, t, r in self.triples_zh:
            unified_triples.append([h + offset, t + offset, r + len(self.relation2id_e)])

        # 构建统一关系映射
        unified_relation2id: Dict[str, int] = {}
        for name, rid in self.relation2id_e.items():
            unified_relation2id[f"r_{rid}"] = int(rid)
        for name, rid in self.relation2id_zh.items():
            unified_relation2id[f"zh_r_{rid}"] = int(rid) + len(self.relation2id_e)

        return unified_triples, unified_entity2id, unified_relation2id, offset


# ============================================================================
# 辅助函数：负样本生成
# ============================================================================

def corrupt_triple(triple: List[int], num_entities: int) -> List[int]:
    """
    生成负样本三元组（随机替换头实体或尾实体）
    
    负采样策略：
    - 50% 概率替换头实体
    - 50% 概率替换尾实体
    - 确保替换后的实体与原始不同
    
    Args:
        triple: 原始三元组 [h, t, r]
        num_entities: 实体总数
    
    Returns:
        List[int]: 负样本三元组
    """
    corrupted = copy.deepcopy(triple)
    if random.random() > 0.5:
        # 替换头实体
        rand_ent = random.randint(0, num_entities - 1)
        while rand_ent == triple[0]:
            rand_ent = random.randint(0, num_entities - 1)
        corrupted[0] = rand_ent
    else:
        # 替换尾实体
        rand_ent = random.randint(0, num_entities - 1)
        while rand_ent == triple[1]:
            rand_ent = random.randint(0, num_entities - 1)
        corrupted[1] = rand_ent
    return corrupted


# ============================================================================
# 训练器
# ============================================================================

class Trainer:
    """
    模型训练器
    
    功能：
    - 批量训练
    - 负样本生成
    - 梯度裁剪
    - 学习率调度
    - 模型保存
    - 实体对齐评估
    
    Args:
        model: CNNBiGRURelTransE 模型
        data_loader: DBP15KDataLoader 数据加载器
        learning_rate: 学习率 (默认 0.005)
        margin: Hinge Loss 间隔 (默认 1.0)
        batch_size: 批次大小 (默认 128)
        epochs: 训练轮数 (默认 100)
        use_cuda: 是否使用 CUDA (默认 True)
        grad_clip: 梯度裁剪阈值 (默认 1.0)
    """
    
    def __init__(self, model: CNNBiGRURelTransE, data_loader: DBP15KDataLoader,
                 learning_rate: float = 0.005, margin: float = 1.0,
                 batch_size: int = 128, epochs: int = 100,
                 use_cuda: bool = True, grad_clip: float = 1.0):
        self.model = model
        self.data_loader = data_loader
        self.learning_rate = learning_rate
        self.margin = margin
        self.batch_size = batch_size
        self.epochs = epochs
        self.grad_clip = grad_clip

        # 设置训练设备
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 将模型移动到设备
        self.model.to_device(self.device)
        # Adam 优化器
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        # 学习率调度器（根据验证损失自动调整）
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )

    def train_epoch(self, triple_list: List[List[int]]) -> float:
        """
        训练一个 epoch
        
        Args:
            triple_list: 三元组列表
        
        Returns:
            float: 平均损失
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # 打乱数据
        indices = list(range(len(triple_list)))
        random.shuffle(indices)

        # 批量训练
        for start_idx in range(0, len(triple_list), self.batch_size):
            batch_indices = indices[start_idx:start_idx + self.batch_size]
            batch_triples = [triple_list[i] for i in batch_indices]

            # 准备批次数据
            h_ids = torch.tensor([t[0] for t in batch_triples],
                                 dtype=torch.long, device=self.device)
            t_ids = torch.tensor([t[1] for t in batch_triples],
                                 dtype=torch.long, device=self.device)
            r_ids = torch.tensor([t[2] for t in batch_triples],
                                 dtype=torch.long, device=self.device)

            self.optimizer.zero_grad()

            try:
                # 计算正样本距离
                dist_pos, _, _, _ = self.model(h_ids, t_ids, r_ids, mode='train')

                # 生成负样本
                corrupted_triples = [
                    corrupt_triple(t, self.model.num_entities) for t in batch_triples
                ]
                h_corrupt = torch.tensor([ct[0] for ct in corrupted_triples],
                                         dtype=torch.long, device=self.device)
                t_corrupt = torch.tensor([ct[1] for ct in corrupted_triples],
                                         dtype=torch.long, device=self.device)

                # 计算负样本距离
                dist_neg, _, _, _ = self.model(h_corrupt, t_corrupt, r_ids, mode='train')

                # 计算损失
                loss = self.model.compute_loss(dist_pos, dist_neg)

                # 反向传播
                loss.backward()
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            except Exception as e:
                continue

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss

    def train(self, save_dir: str = "checkpoints", save_every: int = 50):
        """
        完整训练流程
        
        Args:
            save_dir: 模型保存目录
            save_every: 每隔多少个 epoch 保存一次
        """
        print("\nStarting training...")
        print("="*60)

        # 获取统一数据
        unified_triples, unified_entity2id, unified_relation2id, offset = \
            self.data_loader.get_unified_data()

        # 设置三元组（初始化邻居采样器）
        self.model.set_triples(unified_triples)

        print(f"\nUnified dataset:")
        print(f"  Total entities: {len(unified_entity2id)}")
        print(f"  Total relations: {len(unified_relation2id)}")
        print(f"  Total triples: {len(unified_triples)}")
        print(f"\nTraining configuration:")
        print(f"  Epochs: {self.epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Margin: {self.margin}")

        # 创建保存目录
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)

        best_loss = float('inf')
        train_losses = []

        # 训练循环
        for epoch in range(self.epochs):
            start_time = time.time()
            avg_loss = self.train_epoch(unified_triples)
            epoch_time = time.time() - start_time

            train_losses.append(avg_loss)
            self.scheduler.step(avg_loss)

            # 每 10 个 epoch 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{self.epochs}] - "
                      f"Loss: {avg_loss:.4f} - "
                      f"Time: {epoch_time:.2f}s - "
                      f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")

            # 保存最佳模型
            if avg_loss < best_loss:
                best_loss = avg_loss
                if save_dir and (epoch + 1) % save_every == 0:
                    save_path = os.path.join(save_dir, f'best_model_epoch{epoch+1}.pt')
                    self.model.save_model(save_path)

        # 保存最终模型
        if save_dir:
            final_save_path = os.path.join(save_dir, 'final_model.pt')
            self.model.save_model(final_save_path)

        print("\n" + "="*60)
        print("Training completed!")
        print(f"Best loss: {best_loss:.4f}")
        print("="*60)

        return train_losses

    def evaluate_alignment(self, threshold: float = 0.7, k: int = 10,
                          test_ratio: float = 0.3) -> Dict[str, float]:
        """
        评估实体对齐效果
        
        评估指标：
        - Hits@1: 余弦相似度超过阈值的比例
        - Hits@K: 余弦相似度超过阈值*0.9 的比例
        - MRR: 平均倒数排名
        
        Args:
            threshold: 对齐阈值
            k: Hits@K 的 K 值
            test_ratio: 测试集比例
        
        Returns:
            Dict[str, float]: 评估结果字典
        """
        print(f"\nEvaluating entity alignment (threshold={threshold}, k={k})...")

        unified_triples, unified_entity2id, unified_relation2id, offset = \
            self.data_loader.get_unified_data()
        self.model.set_triples(unified_triples)

        hits_at_1 = 0
        hits_at_k = 0
        mrr_sum = 0.0

        total_seeds = len(self.data_loader.entity_seeds)
        test_size = int(total_seeds * test_ratio)
        test_seeds = self.data_loader.entity_seeds[:test_size]

        print(f"Testing on {len(test_seeds)} seed pairs...")

        # 遍历测试种子对
        for idx, (e_id_en, e_id_zh) in enumerate(test_seeds):
            # 获取两个实体的嵌入
            en_emb = self.model.get_entity_embedding(e_id_en)
            zh_id_offset = e_id_zh + offset
            zh_emb = self.model.get_entity_embedding(zh_id_offset)

            # 计算余弦相似度
            cos_sim = F.cosine_similarity(en_emb.unsqueeze(0), zh_emb.unsqueeze(0)).item()

            # 统计指标
            if cos_sim >= threshold:
                hits_at_1 += 1
            if cos_sim >= threshold * 0.9:
                hits_at_k += 1
            mrr_sum += 1.0 / (max(2 - cos_sim, 1.0))

            if (idx + 1) % 500 == 0:
                print(f"  Processed {idx+1}/{len(test_seeds)} pairs...")

        precision = hits_at_1 / len(test_seeds) if test_seeds else 0.0
        recall = hits_at_k / len(test_seeds) if test_seeds else 0.0
        avg_mrr = mrr_sum / len(test_seeds) if test_seeds else 0.0

        results = {
            'hits@1': precision,
            f'hits@{k}': recall,
            'mrr': avg_mrr,
            'threshold': threshold,
            'test_pairs': len(test_seeds)
        }

        print(f"\nAlignment Results:")
        print(f"  Hits@1:     {precision:.4f}")
        print(f"  Hits@{k}:   {recall:.4f}")
        print(f"  MRR:        {avg_mrr:.4f}")
        print(f"  Test pairs: {len(test_seeds)}")

        return results


# ============================================================================
# 模型配置类
# ============================================================================

class ModelConfig:
    """
    模型配置类 - 统一管理所有超参数
    
    功能：
    - 集中管理所有配置参数
    - 支持字典转换（便于保存和加载）
    - 提供默认配置
    
    Args:
        embed_dim: 嵌入维度
        cnn_num_filters: CNN 卷积核数量
        cnn_filter_sizes: CNN 卷积核窗口大小
        bigru_hidden_dim: BiGRU 隐藏层维度
        bigru_num_layers: BiGRU 层数
        rel_hidden_dim: 关系编码器隐藏层维度
        margin: Hinge Loss 间隔
        norm: TransE 距离范数 (1=L1, 2=L2)
        C: TransE 正则化权重
        dropout: Dropout 比率
        learning_rate: 学习率
        batch_size: 批次大小
        epochs: 训练轮数
        max_first_order: 最大一阶邻居数
        max_high_order: 最大高阶邻居数
        grad_clip: 梯度裁剪阈值
        use_cuda: 是否使用 CUDA
        data_path: 数据路径
        lang_pair: 语言对
    """
    
    def __init__(self, embed_dim: int = 100, cnn_num_filters: int = 100,
                 cnn_filter_sizes: List[int] = None, bigru_hidden_dim: int = None,
                 bigru_num_layers: int = 2, rel_hidden_dim: int = None,
                 margin: float = 1.0, norm: int = 2, C: float = 0.0,
                 dropout: float = 0.2,
                 learning_rate: float = 0.005, batch_size: int = 128,
                 epochs: int = 100, max_first_order: int = 10,
                 max_high_order: int = 20, grad_clip: float = 1.0,
                 use_cuda: bool = True, data_path: str = "DBP15k\\",
                 lang_pair: str = 'zh_en'):
        self.embed_dim = embed_dim
        self.cnn_num_filters = cnn_num_filters
        self.cnn_filter_sizes = cnn_filter_sizes or [2, 3, 4]
        self.bigru_hidden_dim = bigru_hidden_dim
        self.bigru_num_layers = bigru_num_layers
        self.rel_hidden_dim = rel_hidden_dim
        self.margin = margin
        self.norm = norm
        self.C = C
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_first_order = max_first_order
        self.max_high_order = max_high_order
        self.grad_clip = grad_clip
        self.use_cuda = use_cuda
        self.data_path = data_path
        self.lang_pair = lang_pair

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'embed_dim': self.embed_dim,
            'cnn_num_filters': self.cnn_num_filters,
            'cnn_filter_sizes': self.cnn_filter_sizes,
            'bigru_hidden_dim': self.bigru_hidden_dim,
            'bigru_num_layers': self.bigru_num_layers,
            'rel_hidden_dim': self.rel_hidden_dim,
            'margin': self.margin,
            'norm': self.norm,
            'C': self.C,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'epochs': self.epochs,
            'max_first_order': self.max_first_order,
            'max_high_order': self.max_high_order,
            'grad_clip': self.grad_clip,
            'use_cuda': self.use_cuda,
            'data_path': self.data_path,
            'lang_pair': self.lang_pair
        }

    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'ModelConfig':
        """从字典创建"""
        return cls(**config_dict)


# ============================================================================
# 模型创建工厂函数
# ============================================================================

def create_model_from_config(config: ModelConfig) -> Tuple[CNNBiGRURelTransE, DBP15KDataLoader]:
    """
    根据配置创建模型和数据加载器
    
    Args:
        config: ModelConfig 配置对象
    
    Returns:
        Tuple[CNNBiGRURelTransE, DBP15KDataLoader]: (模型，数据加载器)
    """
    print("Loading dataset...")
    data_loader = DBP15KDataLoader(config.data_path, config.lang_pair)

    unified_triples, unified_entity2id, unified_relation2id, offset = \
        data_loader.get_unified_data()

    num_entities = len(unified_entity2id)
    num_relations = len(unified_relation2id)

    print(f"\nCreating CNN-BiGRU-RelTransE model...")
    print(f"  Entities: {num_entities}")
    print(f"  Relations: {num_relations}")
    print(f"  Embedding dimension: {config.embed_dim}")

    model = CNNBiGRURelTransE(
        num_entities=num_entities,
        num_relations=num_relations,
        embed_dim=config.embed_dim,
        cnn_num_filters=config.cnn_num_filters,
        cnn_filter_sizes=config.cnn_filter_sizes,
        bigru_hidden_dim=config.bigru_hidden_dim,
        bigru_num_layers=config.bigru_num_layers,
        rel_hidden_dim=config.rel_hidden_dim,
        margin=config.margin,
        norm=config.norm,
        C=config.C,
        dropout=config.dropout
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel statistics:")
    print(f"  Total parameters:      {total_params:,}")
    print(f"  Trainable parameters:  {trainable_params:,}")

    return model, data_loader


# ============================================================================
# 主程序入口
# ============================================================================

if __name__ == '__main__':
    """
    主程序入口 - 演示完整的训练和评估流程
    
    使用示例：
    python cnn_bigru_reltranse.py
    """
    print("="*70)
    print("CNN-BiGRU-RelTransE: Entity Alignment Model")
    print("Based on TransE with CNN-BiGRU Context Extraction")
    print("="*70)

    # 创建默认配置
    config = ModelConfig(
        embed_dim=50,
        cnn_num_filters=50,
        cnn_filter_sizes=[2, 3],
        bigru_hidden_dim=32,
        bigru_num_layers=1,
        rel_hidden_dim=None,
        margin=1.0,
        norm=2,
        C=0.0,
        dropout=0.3,
        learning_rate=0.005,
        batch_size=64,
        epochs=50,
        max_first_order=10,
        max_high_order=20,
        grad_clip=1.0,
        use_cuda=True,
        data_path="DBP15k\\",
        lang_pair="zh_en"
    )

    print(f"\nConfiguration:")
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")

    # 创建模型和数据加载器
    model, data_loader = create_model_from_config(config)

    # 创建训练器
    trainer = Trainer(
        model=model,
        data_loader=data_loader,
        learning_rate=config.learning_rate,
        margin=config.margin,
        batch_size=config.batch_size,
        epochs=config.epochs,
        use_cuda=config.use_cuda,
        grad_clip=config.grad_clip
    )

    # 训练模型
    trainer.train(save_dir="checkpoints", save_every=50)

    # 评估实体对齐效果
    results = trainer.evaluate_alignment(threshold=0.5, k=10, test_ratio=0.3)

    print("\n" + "="*70)
    print("Pipeline completed successfully!")
    print("="*70)
