import torch
from torch import nn
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import PatchEmbedding

class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        # 将最后两个维度 [d_model, patch_num] 展平为一个长向量 nf。
        self.flatten = nn.Flatten(start_dim=-2)
        # 把每个变量对应的 patch 表征映射到目标时间长度 target_window。
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [bs x nvars x d_model x patch_num]
        # [B, n_vars, d_model, patch_num] -> [B, n_vars, d_model * patch_num]
        x = self.flatten(x)
        # [B, n_vars, d_model * patch_num] -> [B, n_vars, target_window]
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):
    """
    PatchTST 主体结构。

    核心思想：
    1. 把每个变量的一维时间序列切成若干 patch；
    2. 对 patch 做 embedding；
    3. 用 Transformer Encoder 在 patch 维度上建模；
    4. 用任务相关的 head 输出预测/补全/检测/分类结果。

    输入默认形状：
    x_enc: [B, seq_len, enc_in]
        B: batch size
        seq_len: 输入时间长度
        enc_in: 变量数 / 通道数

    Paper link: https://arxiv.org/pdf/2211.14730.pdf
    """

    def __init__(self, configs, patch_len=16, stride=8):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride

        # PatchEmbedding 会在时间维上切片：
        # [B, n_vars, seq_len] -> [B * n_vars, patch_num, d_model]
        self.patch_embedding = PatchEmbedding(
            configs.d_model, patch_len, stride, padding, configs.dropout)

        # Transformer Encoder 在 patch 序列维度上建模，输入输出形状保持：
        # [B * n_vars, patch_num, d_model] -> [B * n_vars, patch_num, d_model]
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=False), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1,2), nn.BatchNorm1d(configs.d_model), Transpose(1,2))
        )

        # patch_num = int((seq_len - patch_len) / stride + 2)
        # 因此 head_nf = d_model * patch_num，对应每个变量展平后的特征长度。
        self.head_nf = configs.d_model * \
                       int((configs.seq_len - patch_len) / stride + 2)
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            # 预测任务：输出未来 pred_len 个时间步。
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.pred_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            # 补全/异常检测：恢复整段 seq_len 长度。
            self.head = FlattenHead(configs.enc_in, self.head_nf, configs.seq_len,
                                    head_dropout=configs.dropout)
        elif self.task_name == 'classification':
            # 分类任务：把所有变量的 patch 表征展平后映射到类别空间。
            self.flatten = nn.Flatten(start_dim=-2)
            self.dropout = nn.Dropout(configs.dropout)
            self.projection = nn.Linear(
                self.head_nf * configs.enc_in, configs.num_class)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # x_enc: [B, seq_len, n_vars]
        # 这里先对每个样本、每个变量沿时间维做标准化，减小分布漂移影响。
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # PatchEmbedding 期望输入形状为 [B, n_vars, seq_len]。
        # [B, seq_len, n_vars] -> [B, n_vars, seq_len]
        x_enc = x_enc.permute(0, 2, 1)
        # enc_out: [B * n_vars, patch_num, d_model]
        # n_vars: 变量个数，后面 reshape 时会用到
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Encoder 输入输出形状一致：
        # [B * n_vars, patch_num, d_model] -> [B * n_vars, patch_num, d_model]
        enc_out, attns = self.encoder(enc_out)
        # 恢复 batch 维：
        # [B * n_vars, patch_num, d_model] -> [B, n_vars, patch_num, d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # 交换最后两个维度，便于 FlattenHead 在 [d_model, patch_num] 上展平：
        # [B, n_vars, patch_num, d_model] -> [B, n_vars, d_model, patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # Head 输出未来窗口：
        # [B, n_vars, d_model, patch_num] -> [B, n_vars, pred_len]
        dec_out = self.head(enc_out)
        # 调整回时间在中间的常见布局：
        # [B, n_vars, pred_len] -> [B, pred_len, n_vars]
        dec_out = dec_out.permute(0, 2, 1)

        # 把预测结果还原回原始数值尺度。
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        return dec_out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        # x_enc: [B, seq_len, n_vars]
        # mask:  [B, seq_len, n_vars]，1 表示可见，0 表示缺失
        # 只基于可见位置计算均值和方差，避免缺失值污染统计量。
        means = torch.sum(x_enc, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        x_enc = x_enc - means
        x_enc = x_enc.masked_fill(mask == 0, 0)
        stdev = torch.sqrt(torch.sum(x_enc * x_enc, dim=1) /
                           torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        x_enc /= stdev

        # [B, seq_len, n_vars] -> [B, n_vars, seq_len]
        x_enc = x_enc.permute(0, 2, 1)
        # [B, n_vars, seq_len] -> [B * n_vars, patch_num, d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # [B * n_vars, patch_num, d_model] -> [B * n_vars, patch_num, d_model]
        enc_out, attns = self.encoder(enc_out)
        # [B * n_vars, patch_num, d_model] -> [B, n_vars, patch_num, d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # [B, n_vars, patch_num, d_model] -> [B, n_vars, d_model, patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # [B, n_vars, d_model, patch_num] -> [B, n_vars, seq_len]
        dec_out = self.head(enc_out)
        # [B, n_vars, seq_len] -> [B, seq_len, n_vars]
        dec_out = dec_out.permute(0, 2, 1)

        # 恢复原始尺度，输出与输入等长。
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def anomaly_detection(self, x_enc):
        # 异常检测与重建式补全流程很像，区别主要在训练目标。
        # x_enc: [B, seq_len, n_vars]
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # [B, seq_len, n_vars] -> [B, n_vars, seq_len]
        x_enc = x_enc.permute(0, 2, 1)
        # [B, n_vars, seq_len] -> [B * n_vars, patch_num, d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # [B * n_vars, patch_num, d_model] -> [B * n_vars, patch_num, d_model]
        enc_out, attns = self.encoder(enc_out)
        # [B * n_vars, patch_num, d_model] -> [B, n_vars, patch_num, d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # [B, n_vars, patch_num, d_model] -> [B, n_vars, d_model, patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # [B, n_vars, d_model, patch_num] -> [B, n_vars, seq_len]
        dec_out = self.head(enc_out)
        # [B, n_vars, seq_len] -> [B, seq_len, n_vars]
        dec_out = dec_out.permute(0, 2, 1)

        # 输出是重建后的序列，后续通常与原序列比较得到异常分数。
        dec_out = dec_out * \
                  (stdev[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        dec_out = dec_out + \
                  (means[:, 0, :].unsqueeze(1).repeat(1, self.seq_len, 1))
        return dec_out

    def classification(self, x_enc, x_mark_enc):
        # 分类任务仍然先做逐变量标准化。
        # x_enc: [B, seq_len, n_vars]
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        # [B, seq_len, n_vars] -> [B, n_vars, seq_len]
        x_enc = x_enc.permute(0, 2, 1)
        # [B, n_vars, seq_len] -> [B * n_vars, patch_num, d_model]
        enc_out, n_vars = self.patch_embedding(x_enc)

        # [B * n_vars, patch_num, d_model] -> [B * n_vars, patch_num, d_model]
        enc_out, attns = self.encoder(enc_out)
        # [B * n_vars, patch_num, d_model] -> [B, n_vars, patch_num, d_model]
        enc_out = torch.reshape(
            enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
        # [B, n_vars, patch_num, d_model] -> [B, n_vars, d_model, patch_num]
        enc_out = enc_out.permute(0, 1, 3, 2)

        # 先把每个变量的 patch 表征展平：
        # [B, n_vars, d_model, patch_num] -> [B, n_vars, d_model * patch_num]
        output = self.flatten(enc_out)
        output = self.dropout(output)
        # 再把所有变量拼到一起：
        # [B, n_vars, d_model * patch_num] -> [B, n_vars * d_model * patch_num]
        output = output.reshape(output.shape[0], -1)
        # [B, n_vars * d_model * patch_num] -> [B, num_class]
        output = self.projection(output)
        return output

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 统一调度不同任务分支。
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]  # [B, L, D]
        if self.task_name == 'imputation':
            dec_out = self.imputation(
                x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out  # [B, L, D]
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out  # [B, L, D]
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out  # [B, N]
        return None
