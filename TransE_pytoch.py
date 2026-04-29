"""
TransE 模型核心组件

实现 TransE 的嵌入表示、距离计算和损失函数。
参考论文: 《Translating Embeddings for Modeling Multi-relational Data》

TransE 核心思想: h + r ≈ t
距离函数: f(h, r, t) = ||h + r - t||_L

本模块仅保留 TransE 的核心模型组件 (E 类)，
数据加载、训练流程等功能由外部模块负责。
"""

import torch
import torch.nn as nn
import numpy as np


class E(nn.Module):
    """
    TransE 模型核心组件

    实现知识图谱嵌入的 TransE 模型，将实体和关系映射到低维向量空间，
    满足 h + r ≈ t 的平移约束。

    主要功能:
    - 实体/关系嵌入表示
    - TransE 距离计算 (支持通过 ID 查找或直接传入嵌入向量)
    - MarginRankingLoss 损失计算 (等价于 Hinge Loss)
    - 嵌入正则化 (scale_loss)

    Args:
        entity_num: 实体数量
        relation_num: 关系数量
        dim: 嵌入维度
        margin: MarginRankingLoss 的间隔参数 (默认 1.0)
        norm: 距离范数，1 为 L1 范数，2 为 L2 范数 (默认 1)
        C: 正则化权重，控制 scale_loss 的强度 (默认 0.0，即不使用正则化)
    """

    def __init__(self, entity_num, relation_num, dim, margin=1.0, norm=1, C=0.0):
        super(E, self).__init__()
        self.entity_num = entity_num
        self.relation_num = relation_num
        self.dim = dim
        self.margin = margin
        self.norm = norm
        self.C = C

        self.ent_embedding = nn.Embedding(num_embeddings=entity_num, embedding_dim=dim)
        self.rel_embedding = nn.Embedding(num_embeddings=relation_num, embedding_dim=dim)

        self.loss_F = nn.MarginRankingLoss(margin, reduction="mean")

        self._data_init()

    def _data_init(self):
        """Xavier 初始化 + L2 归一化"""
        nn.init.xavier_uniform_(self.ent_embedding.weight.data)
        nn.init.xavier_uniform_(self.rel_embedding.weight.data)
        self.normalize_rel_embedding()
        self.normalize_ent_embedding()

    def normalize_ent_embedding(self):
        """将实体嵌入归一化为单位向量"""
        with torch.no_grad():
            norm = self.ent_embedding.weight.detach().cpu().numpy()
            norm = norm / np.sqrt(np.sum(np.square(norm), axis=1, keepdims=True))
            self.ent_embedding.weight.data.copy_(torch.from_numpy(norm))

    def normalize_rel_embedding(self):
        """将关系嵌入归一化为单位向量"""
        with torch.no_grad():
            norm = self.rel_embedding.weight.detach().cpu().numpy()
            norm = norm / np.sqrt(np.sum(np.square(norm), axis=1, keepdims=True))
            self.rel_embedding.weight.data.copy_(torch.from_numpy(norm))

    def distance(self, h, r, t):
        """
        计算 TransE 距离 (通过实体/关系 ID 查找嵌入)

        f(h, r, t) = ||h + r - t||_L

        Args:
            h: 头实体 ID 张量，形状 (batch_size,)
            r: 关系 ID 张量，形状 (batch_size,)
            t: 尾实体 ID 张量，形状 (batch_size,)

        Returns:
            torch.Tensor: 距离分数，形状 (batch_size,)
        """
        head = self.ent_embedding(h)
        rel = self.rel_embedding(r)
        tail = self.ent_embedding(t)
        return torch.norm(head + rel - tail, p=self.norm, dim=-1)

    def score(self, h_emb, r_emb, t_emb):
        """
        计算 TransE 距离 (直接使用嵌入向量)

        用于外部模块传入已计算的嵌入向量（如上下文增强后的嵌入），
        不再通过 ID 查找嵌入，而是直接对给定的嵌入向量计算距离。

        f(h, r, t) = ||h_emb + r_emb - t_emb||_L

        Args:
            h_emb: 头实体嵌入向量，形状 (batch_size, dim)
            r_emb: 关系嵌入向量，形状 (batch_size, dim)
            t_emb: 尾实体嵌入向量，形状 (batch_size, dim)

        Returns:
            torch.Tensor: 距离分数，形状 (batch_size,)
        """
        return torch.norm(h_emb + r_emb - t_emb, p=self.norm, dim=-1)

    def scale_loss(self, embedding):
        """
        正则化损失: 惩罚范数超过 1 的嵌入

        scale_loss = Σ max(||e||² - 1, 0)

        作用: 约束嵌入向量的范数，防止嵌入值过大导致训练不稳定

        Args:
            embedding: 嵌入矩阵，形状 (num_embeddings, dim)

        Returns:
            torch.Tensor: 正则化损失值 (标量)
        """
        device = embedding.device
        return torch.sum(
            torch.max(
                torch.sum(embedding ** 2, dim=1, keepdim=True)
                - torch.tensor([1.0], device=device),
                torch.tensor([0.0], device=device)
            ))

    def compute_loss(self, pos_score, neg_score, entity_embeddings=None, relation_embeddings=None):
        """
        计算 TransE 损失 (MarginRankingLoss + 可选正则化)

        等价于 Hinge Loss:
        L = max(0, pos_score - neg_score + margin)

        当 C > 0 且提供了嵌入矩阵时，额外添加 scale_loss 正则化项:
        L_total = L_hinge + C * (scale_loss(ent) / |ent| + scale_loss(rel) / |rel|)

        Args:
            pos_score: 正样本距离分数，形状 (batch_size,)
            neg_score: 负样本距离分数，形状 (batch_size,)
            entity_embeddings: 实体嵌入矩阵 (用于正则化，可选)
            relation_embeddings: 关系嵌入矩阵 (用于正则化，可选)

        Returns:
            torch.Tensor: 损失值 (标量)
        """
        y = torch.tensor([-1.0], device=pos_score.device)
        loss = self.loss_F(pos_score, neg_score, y)

        if self.C > 0 and entity_embeddings is not None and relation_embeddings is not None:
            ent_scale_loss = self.scale_loss(entity_embeddings)
            rel_scale_loss = self.scale_loss(relation_embeddings)
            loss = loss + self.C * (ent_scale_loss / len(entity_embeddings) + rel_scale_loss / len(relation_embeddings))

        return loss

    def forward(self, current_triples, corrupted_triples):
        """
        标准 TransE 前向传播 (通过三元组 ID 计算损失)

        输入正样本三元组和负样本三元组，计算 MarginRankingLoss + 正则化损失

        Args:
            current_triples: 正样本三元组，形状 (batch_size, 3)，每行为 [h_id, r_id, t_id]
            corrupted_triples: 负样本三元组，形状 (batch_size, 3)，每行为 [h'_id, r_id, t'_id]

        Returns:
            torch.Tensor: 损失值 (标量)
        """
        h, r, t = torch.chunk(current_triples, 3, dim=1)
        h_c, r_c, t_c = torch.chunk(corrupted_triples, 3, dim=1)

        h = torch.squeeze(h, dim=1)
        r = torch.squeeze(r, dim=1)
        t = torch.squeeze(t, dim=1)
        h_c = torch.squeeze(h_c, dim=1)
        r_c = torch.squeeze(r_c, dim=1)
        t_c = torch.squeeze(t_c, dim=1)

        pos = self.distance(h, r, t)
        neg = self.distance(h_c, r_c, t_c)

        entity_embedding = self.ent_embedding(torch.cat([h, t, h_c, t_c]))
        relation_embedding = self.rel_embedding(torch.cat([r, r_c]))

        return self.compute_loss(pos, neg, entity_embedding, relation_embedding)
