# models/model_safha_v2.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import os
class GlobalContextTransformer(nn.Module):
    def __init__(self, feature_dim: int, nhead: int, num_layers: int):
        super().__init__()
        self.feature_dim = feature_dim

        # 可学习的 [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim))
        
        # Transformer 编码器层
        # 使用 batch_first=True 是现代PyTorch的最佳实践
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim, 
            nhead=nhead, 
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )

        # 最终的投影层是可选的，但通常是个好习惯
        self.cls_projection = nn.Linear(feature_dim, feature_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """
        Args:
            x (Tensor): 填充后的图块特征, shape (B, N_max, D_vis)
            lengths (Tensor): 每张WSI的真实图块数量, shape (B,)
        Returns:
            global_context (Tensor): 提取出的全局上下文特征, shape (B, D_vis)
        """
        B, N_max, D_vis = x.shape
        
        # 1. 准备 Transformer 输入序列
        # 将 [CLS] token 扩展到批次维度，并确保它和 x 在同一个设备上
        cls_tokens = self.cls_token.expand(B, -1, -1)
        
        # 拼接 [CLS] token 和图块特征
        input_sequence = torch.cat([cls_tokens, x], dim=1) # shape: (B, 1 + N_max, D_vis)

        # 2. 创建注意力掩码 (src_key_padding_mask)
        # 这是非常关键且容易出错的一步
        # TransformerEncoderLayer期望的掩码中，True代表“这个位置是padding，请忽略”
        # 序列的总长度现在是 N_max + 1
        total_len = N_max + 1
        
        # 我们需要一个 (B, total_len) 的布尔张量
        # 首先创建一个范围张量 [0, 1, 2, ..., N_max]
        range_tensor = torch.arange(total_len, device=x.device)
        
        # lengths + 1 是每个样本的真实序列长度 (加上了CLS token)
        # 我们用unsqueeze(1)把它变成 (B, 1) 以便广播
        sequence_lengths_with_cls = lengths.unsqueeze(1) + 1
        
        # 当范围张量的索引 >= 真实长度时，该位置就是padding
        mask = range_tensor >= sequence_lengths_with_cls
        
        # 3. 送入 Transformer 编码器
        output_sequence = self.transformer_encoder(
            src=input_sequence, 
            src_key_padding_mask=mask
        )

        # 4. 提取 [CLS] token 的输出作为全局上下文
        # 它的位置永远是第一个 (索引0)
        global_context = output_sequence[:, 0, :]
        
        # 5. 通过最后的投影层
        global_context = self.cls_projection(global_context)

        return global_context

class LanguageGuidedGatedAttention(nn.Module):
    """
    一个通用的门控注意力模块，用于计算视觉特征和文本特征之间的相似度分数。
    """
    def __init__(self, input_dim: int, hidden_dim: int, text_feature_dim: int, dropout: float = 0.25):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh())
        self.attention_b = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Sigmoid())
        if dropout > 0:
            self.attention_a.append(nn.Dropout(dropout))
            self.attention_b.append(nn.Dropout(dropout))
        self.visual_projection = nn.Linear(hidden_dim, text_feature_dim)

    def forward(self, x: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        # x shape: (B, N, D_vis)
        # text_features shape: (n_classes, D_text)
        x_flat = x.view(-1, x.shape[-1])
        gated_x_flat = self.attention_a(x_flat).mul(self.attention_b(x_flat))
        projected_x_flat = self.visual_projection(gated_x_flat)
        projected_x = projected_x_flat.view(x.shape[0], x.shape[1], -1)
        
        projected_x_norm = F.normalize(projected_x, p=2, dim=-1)
        text_features_norm = F.normalize(text_features, p=2, dim=-1)
        
        # (B, N, D_text) @ (D_text, n_classes) -> (B, N, n_classes)
        attention_scores = torch.matmul(projected_x_norm, text_features_norm.t())
        return attention_scores

class SaF_HA(nn.Module):
    def __init__(self,
                 n_classes_coarse: int,
                 n_classes_fine: int,
                 coarse_to_fine_mapping: dict,
                 visual_feature_dim: int = 1536,
                 text_feature_dim: int = 512, # 假设文本特征维度
                 dropout: float = 0.25):
        super().__init__()
        print("--- Initializing SaF_HA_v3 (Hierarchical Rebuild) ---")
        
        self.num_classes_coarse = n_classes_coarse
        self.num_classes_fine = n_classes_fine
        self.coarse_to_fine_mapping = coarse_to_fine_mapping
        
        # --- 1. 视觉特征处理层 ---
        self.feature_extractor = nn.Sequential(
            nn.Linear(visual_feature_dim, 512), nn.ReLU(), nn.Dropout(dropout)
        )
        self.feature_reducer = nn.Sequential(nn.Linear(512, 256), nn.ReLU())

        # --- 2. 文本引导的注意力网络 ---
        self.coarse_attention = LanguageGuidedGatedAttention(
            input_dim=512, hidden_dim=128, text_feature_dim=text_feature_dim, dropout=dropout
        )
        self.fine_attention = LanguageGuidedGatedAttention(
            input_dim=256, hidden_dim=64, text_feature_dim=text_feature_dim, dropout=dropout
        )
        
        # --- 3. 文本特征聚合模块 ---
        self.text_aggregator = nn.MultiheadAttention(
            embed_dim=text_feature_dim, num_heads=8, batch_first=True
        )

        # --- 4. 全局上下文模块 ---
        self.global_context_transformer = GlobalContextTransformer(
            feature_dim=visual_feature_dim, nhead=8, num_layers=2
        )

        # --- 5. 下游分类器 ---
        self.coarse_classifier = nn.Linear(512, self.num_classes_coarse)
        self.fine_classifier = nn.Sequential(
            nn.Linear(256 + visual_feature_dim, 256),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, self.num_classes_fine)
        )
        self.loss_ce = nn.CrossEntropyLoss()

        print("--- SaF_HA_v3 Initialized Successfully ---")

    def _create_coarse_label(self, label_fine: torch.Tensor, device: torch.device) -> torch.Tensor:
        label_coarse = torch.zeros_like(label_fine)
        for coarse_idx, fine_indices in self.coarse_to_fine_mapping.items():
            mask = torch.isin(label_fine.cpu(), torch.tensor(fine_indices))
            label_coarse[mask] = coarse_idx
        return label_coarse.to(device)

    def forward(self, x: torch.Tensor, text_features_fine: torch.Tensor, 
                label: torch.Tensor = None, lengths: torch.Tensor = None) -> Tuple:
        
        B, N_max, D_vis = x.shape
        device = x.device
        
        if lengths is None:
            lengths = torch.tensor([N_max] * B, device=device)

        # --- 准备：全局上下文, 粗粒度标签 ---
        global_context = self.global_context_transformer(x, lengths)
        if label is not None:
            label_coarse = self._create_coarse_label(label, device)

        # --- 阶段一: Coarse Scan (粗略侦察) ---
        h1 = self.feature_extractor(x.view(-1, D_vis)).view(B, N_max, -1)
        
        # 1. 准备层次化的语言引导 (动态生成)
        aggregated_text_features_coarse = []
        for coarse_idx in range(self.num_classes_coarse):
            fine_indices = self.coarse_to_fine_mapping[coarse_idx]
            subclass_texts = text_features_fine[fine_indices]
            agg_text, _ = self.text_aggregator(subclass_texts.unsqueeze(0), subclass_texts.unsqueeze(0), subclass_texts.unsqueeze(0))
            aggregated_text_features_coarse.append(agg_text.mean(dim=1))
        text_features_coarse = torch.cat(aggregated_text_features_coarse, dim=0)

        # 2. 计算粗粒度的“嫌疑分数”
        coarse_scores = self.coarse_attention(h1, text_features_coarse) # shape: (B, N, n_classes_coarse)
        
        # 3. 计算粗粒度辅助损失
        coarse_attention_weights = F.softmax(coarse_scores.sum(dim=2), dim=1) # (B, N)
        coarse_bag_feature = torch.einsum('bn,bnd->bd', coarse_attention_weights, h1) # (B, 512)
        logits_coarse = self.coarse_classifier(coarse_bag_feature)
        loss_coarse_aux = self.loss_ce(logits_coarse, label_coarse) if label is not None else torch.tensor(0.0, device=device)
        
        # --- 阶段二: Fine Focus (可导的软聚焦) ---
        # 4. 使用阳性类别(假设索引为1)的粗粒度分数，作为聚焦的依据
        suspicion_scores = coarse_scores[:, :, 1] # (B, N)
        valid_mask = torch.arange(N_max, device=device).expand(B, -1) < lengths.unsqueeze(1)
        suspicion_scores = suspicion_scores.masked_fill(~valid_mask, -float('inf'))
        focus_attention_weights = F.softmax(suspicion_scores, dim=1) # (B, N)

        # 5. 使用聚焦权重，对降维后的特征进行加权，得到候选包
        h2 = self.feature_reducer(h1.view(-1, 512)).view(B, N_max, -1) # (B, N, 256)
        focused_bag_feature = torch.einsum('bn,bnd->bd', focus_attention_weights, h2) # (B, 256)

        # --- 阶段三: 最终分类 ---
        final_combined_feature = torch.cat([focused_bag_feature, global_context], dim=1)
        logits_fine = self.fine_classifier(final_combined_feature)
        
        # --- 阶段四: 准备返回值 ---
        class_loss_fine = self.loss_ce(logits_fine, label) if label is not None else torch.tensor(0.0, device=device)
        
        # 组合总的分类损失 (您可以调整 0.4 这个权重)
        total_class_loss = class_loss_fine + 0.4 * loss_coarse_aux
        
        Y_prob = F.softmax(logits_fine, dim=1)
        Y_hat = torch.argmax(Y_prob, dim=1)
        
        return Y_prob, Y_hat, total_class_loss, torch.tensor(0.0, device=device)