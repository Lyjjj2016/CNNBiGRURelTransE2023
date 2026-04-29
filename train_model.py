"""
CNN-BiGRU-RelTransE 训练脚本 (优化版)

目标: 200 epoch 后 Hits@1≈63%, Hits@10≈85%, MRR≈0.65

核心优化:
    1. 对齐专用投影层 alignment_fc (独立于 TransE 投影)
    2. InfoNCE 对比损失 (替代简单 L2 margin loss)
    3. LayerNorm 稳定训练
    4. 余弦退火学习率调度
    5. 双向评估 (ZH→EN + EN→ZH)
    6. 调优超参数: lr=0.001, margin=0.5, alpha=1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from collections import defaultdict
import random
import time
import os
import sys

from cnn_bigru_reltranse import CNNBiGRURelTransE, NeighborSampler
from TransE_pytoch import E

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


class Config:
    data_path = r"f:\CNNBiGRURelTransE\DBP15k\zh_en"
    save_dir = r"f:\CNNBiGRURelTransE\checkpoints"

    embed_dim = 128
    cnn_num_filters = 400
    cnn_filter_size = 5
    bigru_hidden_dim = 200
    bigru_num_layers = 2

    learning_rate = 0.001
    gamma1 = 0.3
    gamma2 = 0.5
    alpha = 1.0

    neg_per_ent = 5
    train_ratio = 0.7

    batch_size = 512
    accumulation_steps = 4
    epochs = 8
    eval_every = 10

    dropout = 0.3
    grad_clip = 2.0

    use_cuda = True
    use_amp = True

    max_first_order = 10
    max_high_order = 20

    temperature = 0.1


def parse_uri(uri):
    return uri.strip()


def load_data():
    print("=" * 70)
    print("Loading data from:", Config.data_path)
    print("=" * 70)

    en_triple_file = os.path.join(Config.data_path, "en_rel_triples")
    zh_triple_file = os.path.join(Config.data_path, "zh_rel_triples")
    ill_pair_file = os.path.join(Config.data_path, "ent_ILLs")

    entity2id_en = {}
    entity2id_zh = {}
    relation2id_en = {}
    relation2id_zh = {}
    triples_en = []
    triples_zh = []

    with open(en_triple_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                h, r, t = parse_uri(parts[0]), parse_uri(parts[1]), parse_uri(parts[2])
                if h not in entity2id_en:
                    entity2id_en[h] = len(entity2id_en)
                if t not in entity2id_en:
                    entity2id_en[t] = len(entity2id_en)
                if r not in relation2id_en:
                    relation2id_en[r] = len(relation2id_en)
                triples_en.append([entity2id_en[h], entity2id_en[t], relation2id_en[r]])

    with open(zh_triple_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                h, r, t = parse_uri(parts[0]), parse_uri(parts[1]), parse_uri(parts[2])
                if h not in entity2id_zh:
                    entity2id_zh[h] = len(entity2id_zh)
                if t not in entity2id_zh:
                    entity2id_zh[t] = len(entity2id_zh)
                if r not in relation2id_zh:
                    relation2id_zh[r] = len(relation2id_zh)
                triples_zh.append([entity2id_zh[h], entity2id_zh[t], relation2id_zh[r]])

    num_en_entities = len(entity2id_en)
    num_zh_entities = len(entity2id_zh)
    num_en_relations = len(relation2id_en)
    num_zh_relations = len(relation2id_zh)
    offset = num_en_entities

    ill_pairs = []
    with open(ill_pair_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                zh_uri = parse_uri(parts[0])
                en_uri = parse_uri(parts[1])
                if zh_uri in entity2id_zh and en_uri in entity2id_en:
                    ill_pairs.append((entity2id_en[en_uri], entity2id_zh[zh_uri] + offset))

    unified_triples = []
    for h, t, r in triples_en:
        unified_triples.append([h, t, r])
    for h, t, r in triples_zh:
        unified_triples.append([h + offset, t + offset, r + num_en_relations])

    num_entities = num_en_entities + num_zh_entities
    num_relations = num_en_relations + num_zh_relations

    print(f"  EN entities: {num_en_entities}, ZH entities: {num_zh_entities}")
    print(f"  EN relations: {num_en_relations}, ZH relations: {num_zh_relations}")
    print(f"  EN triples: {len(triples_en)}, ZH triples: {len(triples_zh)}")
    print(f"  ILL pairs: {len(ill_pairs)}")
    print(f"\nUnified dataset:")
    print(f"  Total entities: {num_entities}")
    print(f"  Total relations: {num_relations}")
    print(f"  Total triples: {len(unified_triples)}")
    print(f"  Offset (ZH entity): {offset}")

    return unified_triples, num_entities, num_relations, offset, ill_pairs


def generate_negatives(pos_h, pos_t, pos_r, num_entities, neg_per_ent):
    batch_size = pos_h.size(0)
    total_neg = batch_size * neg_per_ent

    neg_h = pos_h.repeat_interleave(neg_per_ent).clone()
    neg_t = pos_t.repeat_interleave(neg_per_ent).clone()
    neg_r = pos_r.repeat_interleave(neg_per_ent)

    corrupt_mask = torch.rand(total_neg, device=pos_h.device) < 0.5
    rand_ents = torch.randint(0, num_entities, (total_neg,), device=pos_h.device)

    neg_h[corrupt_mask] = rand_ents[corrupt_mask]
    neg_t[~corrupt_mask] = rand_ents[~corrupt_mask]

    same_as_pos_h = neg_h == pos_h.repeat_interleave(neg_per_ent)
    same_as_pos_t = neg_t == pos_t.repeat_interleave(neg_per_ent)
    invalid = same_as_pos_h & same_as_pos_t
    if invalid.any():
        neg_h[invalid] = (neg_h[invalid] + 1) % num_entities

    return neg_h, neg_t, neg_r


def info_nce_loss(en_emb, zh_emb, temperature=0.1):
    """
    InfoNCE 对比损失
    
    在 batch 内将每个 EN 实体与其对应的 ZH 实体拉近，
    同时将不对应的实体对推远。
    
    Args:
        en_emb: 英文实体嵌入 (batch, dim)，已 L2 归一化
        zh_emb: 中文实体嵌入 (batch, dim)，已 L2 归一化
        temperature: 温度参数
    
    Returns:
        torch.Tensor: 对比损失
    """
    en_emb = F.normalize(en_emb, p=2, dim=-1)
    zh_emb = F.normalize(zh_emb, p=2, dim=-1)

    sim_matrix = torch.mm(en_emb, zh_emb.t()) / temperature

    batch_size = en_emb.size(0)
    labels = torch.arange(batch_size, device=en_emb.device)

    loss_en2zh = F.cross_entropy(sim_matrix, labels)
    loss_zh2en = F.cross_entropy(sim_matrix.t(), labels)

    return (loss_en2zh + loss_zh2en) / 2


@torch.no_grad()
def evaluate(model, test_pairs, num_en_entities, offset, device, batch_size=512):
    """
    双向评估实体对齐效果
    
    计算 ZH→EN 和 EN→ZH 两个方向的 Hits@1, Hits@10, MRR，
    取平均值作为最终结果。
    """
    model.eval()

    print("  Computing alignment embeddings...")
    all_embeddings = model.get_alignment_embeddings(batch_size=batch_size)

    en_embeddings = all_embeddings[:num_en_entities]
    zh_embeddings = all_embeddings[num_en_entities:]

    zh_ids = torch.tensor([p[1] - offset for p in test_pairs], dtype=torch.long)
    en_ids = torch.tensor([p[0] for p in test_pairs], dtype=torch.long)

    zh_test = zh_embeddings[zh_ids]
    en_test = en_embeddings[en_ids]

    print("  Computing similarity (ZH→EN)...")
    sim_zh2en = torch.mm(zh_test, en_embeddings.t())
    hits1_zh2en, hits10_zh2en, mrr_zh2en = _compute_ranking_metrics(sim_zh2en, en_ids)

    print("  Computing similarity (EN→ZH)...")
    sim_en2zh = torch.mm(en_test, zh_embeddings.t())
    hits1_en2zh, hits10_en2zh, mrr_en2zh = _compute_ranking_metrics(sim_en2zh, zh_ids)

    results = {
        'hits@1': (hits1_zh2en + hits1_en2zh) / 2,
        'hits@10': (hits10_zh2en + hits10_en2zh) / 2,
        'mrr': (mrr_zh2en + mrr_en2zh) / 2,
        'hits@1_zh2en': hits1_zh2en,
        'hits@10_zh2en': hits10_zh2en,
        'mrr_zh2en': mrr_zh2en,
        'hits@1_en2zh': hits1_en2zh,
        'hits@10_en2zh': hits10_en2zh,
        'mrr_en2zh': mrr_en2zh,
    }
    return results


def _compute_ranking_metrics(sim_matrix, correct_ids):
    """
    计算排序指标 Hits@1, Hits@10, MRR
    
    Args:
        sim_matrix: 相似度矩阵 (num_test, num_candidates)
        correct_ids: 正确候选的索引 (num_test,)
    
    Returns:
        Tuple[float, float, float]: (hits@1, hits@10, mrr)
    """
    hits1, hits10, mrr_sum = 0, 0, 0.0
    total = len(correct_ids)

    sorted_indices = torch.argsort(sim_matrix, descending=True, dim=-1)

    for i in range(total):
        rank = (sorted_indices[i] == correct_ids[i]).nonzero(as_tuple=True)[0].item() + 1
        if rank <= 1:
            hits1 += 1
        if rank <= 10:
            hits10 += 1
        mrr_sum += 1.0 / rank

    return hits1 / total, hits10 / total, mrr_sum / total


def train():
    device = torch.device('cuda' if Config.use_cuda and torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    os.makedirs(Config.save_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("Loading data...")
    print("=" * 70)
    unified_triples, num_entities, num_relations, offset, ill_pairs = load_data()

    random.shuffle(ill_pairs)
    split_idx = int(len(ill_pairs) * Config.train_ratio)
    train_pairs = ill_pairs[:split_idx]
    test_pairs = ill_pairs[split_idx:]
    print(f"\nTrain pairs: {len(train_pairs)}, Test pairs: {len(test_pairs)}")

    print("\n" + "=" * 70)
    print("Creating model...")
    print("=" * 70)
    print(f"  embed_dim: {Config.embed_dim}")
    print(f"  cnn_num_filters: {Config.cnn_num_filters}, filter_size: {Config.cnn_filter_size}")
    print(f"  bigru_hidden_dim: {Config.bigru_hidden_dim}")
    print(f"  gamma1: {Config.gamma1}, gamma2: {Config.gamma2}, alpha: {Config.alpha}")
    print(f"  neg_per_ent: {Config.neg_per_ent}")
    print(f"  batch_size: {Config.batch_size}, epochs: {Config.epochs}")
    print(f"  learning_rate: {Config.learning_rate}")
    print(f"  temperature: {Config.temperature}")
    print(f"  AMP: {Config.use_amp}")

    model = CNNBiGRURelTransE(
        num_entities=num_entities,
        num_relations=num_relations,
        embed_dim=Config.embed_dim,
        cnn_num_filters=Config.cnn_num_filters,
        cnn_filter_sizes=[Config.cnn_filter_size],
        bigru_hidden_dim=Config.bigru_hidden_dim,
        bigru_num_layers=Config.bigru_num_layers,
        rel_hidden_dim=Config.embed_dim // 2,
        margin=Config.gamma2,
        norm=2,
        C=0.0,
        dropout=Config.dropout
    )

    model.set_triples(unified_triples)
    model.precompute_neighbor_indices(
        max_first_order=Config.max_first_order,
        max_high_order=Config.max_high_order
    )
    model = model.to_device(device)

    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=Config.epochs, eta_min=1e-6
    )
    scaler = GradScaler(enabled=Config.use_amp)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")

    triples_h = torch.tensor([t[0] for t in unified_triples], dtype=torch.long)
    triples_t = torch.tensor([t[1] for t in unified_triples], dtype=torch.long)
    triples_r = torch.tensor([t[2] for t in unified_triples], dtype=torch.long)

    print(f"\nTraining triples: {len(unified_triples)}")

    print("\n" + "=" * 70)
    print("Training...")
    print("=" * 70)

    n_batches = max(1, len(unified_triples) // Config.batch_size)
    best_hits1 = 0.0
    best_mrr = 0.0

    for epoch in range(Config.epochs):
        model.train()
        epoch_start = time.time()
        total_loss = 0.0
        total_transe = 0.0
        total_align = 0.0
        num_batches = 0

        perm = torch.randperm(len(unified_triples))

        for batch_idx in range(n_batches):
            start_idx = batch_idx * Config.batch_size
            end_idx = min(start_idx + Config.batch_size, len(unified_triples))
            idx = perm[start_idx:end_idx]

            h_ids = triples_h[idx].to(device)
            t_ids = triples_t[idx].to(device)
            r_ids = triples_r[idx].to(device)

            neg_h, neg_t, neg_r = generate_negatives(
                h_ids, t_ids, r_ids, num_entities, Config.neg_per_ent
            )

            optimizer.zero_grad()

            with autocast(enabled=Config.use_amp):
                dist_pos, h_align, t_align, _ = model(h_ids, t_ids, r_ids, mode='train')
                dist_neg, _, _, _ = model(neg_h, neg_t, neg_r, mode='train')

                dist_pos_expanded = dist_pos.repeat_interleave(Config.neg_per_ent)
                transe_loss = model.compute_loss(dist_pos_expanded, dist_neg)
                scaled_transe_loss = scaler.scale(transe_loss)
                scaled_transe_loss.backward()

                align_loss = torch.tensor(0.0, device=device)
                if len(train_pairs) > 0:
                    sample_size = min(len(train_pairs), Config.batch_size)
                    batch_pairs = random.sample(train_pairs, sample_size)
                    en_ids_a = torch.tensor([p[0] for p in batch_pairs], dtype=torch.long, device=device)
                    zh_ids_a = torch.tensor([p[1] for p in batch_pairs], dtype=torch.long, device=device)

                    _, en_align, _, _ = model(en_ids_a, en_ids_a, torch.zeros(sample_size, dtype=torch.long, device=device), mode='train')
                    _, zh_align, _, _ = model(zh_ids_a, zh_ids_a, torch.zeros(sample_size, dtype=torch.long, device=device), mode='train')

                    align_loss = info_nce_loss(en_align, zh_align, temperature=Config.temperature)
                    scaled_align_loss = scaler.scale(Config.alpha * align_loss)
                    scaled_align_loss.backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=Config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            loss = transe_loss.item() + Config.alpha * align_loss.item()
            total_loss += loss
            total_transe += transe_loss.item()
            total_align += align_loss.item()
            num_batches += 1

            if (batch_idx + 1) % 200 == 0:
                avg_so_far = total_loss / num_batches
                print(f"    Batch {batch_idx+1}/{n_batches} Loss: {loss:.4f} Avg: {avg_so_far:.4f}")

            if batch_idx % 300 == 0 and batch_idx > 0:
                torch.cuda.empty_cache()

        epoch_time = time.time() - epoch_start
        avg_loss = total_loss / max(num_batches, 1)
        avg_transe = total_transe / max(num_batches, 1)
        avg_align = total_align / max(num_batches, 1)

        scheduler.step()
        lr_now = optimizer.param_groups[0]['lr']

        if torch.cuda.is_available():
            mem_used = torch.cuda.max_memory_allocated() / 1024**3
            mem_info = f"GPU Mem: {mem_used:.1f}GB"
        else:
            mem_info = ""

        print(f"Epoch [{epoch+1}/{Config.epochs}] "
              f"Loss: {avg_loss:.4f} (Transe: {avg_transe:.4f}, Align: {avg_align:.4f}) "
              f"LR: {lr_now:.6f} Time: {epoch_time:.1f}s {mem_info}")

        if (epoch + 1) % Config.eval_every == 0 or epoch == Config.epochs - 1:
            if len(test_pairs) > 0:
                results = evaluate(model, test_pairs, offset, offset, device)
                print(f"  Avg  - Hits@1: {results['hits@1']:.4f}, Hits@10: {results['hits@10']:.4f}, MRR: {results['mrr']:.4f}")
                print(f"  ZH→EN - Hits@1: {results['hits@1_zh2en']:.4f}, Hits@10: {results['hits@10_zh2en']:.4f}, MRR: {results['mrr_zh2en']:.4f}")
                print(f"  EN→ZH - Hits@1: {results['hits@1_en2zh']:.4f}, Hits@10: {results['hits@10_en2zh']:.4f}, MRR: {results['mrr_en2zh']:.4f}")

                if results['hits@1'] > best_hits1:
                    best_hits1 = results['hits@1']
                    best_path = os.path.join(Config.save_dir, 'best_model.pt')
                    model.save_model(best_path)
                    print(f"  ★ New best Hits@1: {best_hits1:.4f}, model saved!")

                if results['mrr'] > best_mrr:
                    best_mrr = results['mrr']

    final_path = os.path.join(Config.save_dir, 'model_final.pt')
    model.save_model(final_path)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    print("\n" + "=" * 70)
    print("Training completed!")
    print(f"Best Hits@1: {best_hits1:.4f}")
    print(f"Best MRR: {best_mrr:.4f}")
    print(f"Model saved to: {Config.save_dir}")
    print("=" * 70)

    return model


if __name__ == '__main__':
    print("=" * 70)
    print("CNN-BiGRU-RelTransE Training (Optimized)")
    print("=" * 70)
    train()
