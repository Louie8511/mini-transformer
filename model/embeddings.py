import torch
import torch.nn as nn


class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, block_size: int):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: 整数 token ID，形状 (B, T)
        返回: 词嵌入与位置嵌入之和，形状 (B, T, C)，其中 C = d_model
        """
        B, T = idx.shape

        # 1. 查词嵌入表: (B, T) -> (B, T, C)
        tok = self.token_emb(idx)

        # 2. 生成位置索引 [0, 1, ..., T-1]，并放到和 idx 相同的设备 (mps/cuda/cpu) 上
        pos_idx = torch.arange(T, device=idx.device)  # (T,)
        pos = self.pos_emb(pos_idx)  # (T, C)

        # 3. PyTorch 自动广播相加: (B, T, C) + (T, C) -> (B, T, C)
        return tok + pos


if __name__ == "__main__":
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    vocab_size, d_model, block_size = 65, 128, 8
    B, T = 4, 8

    emb = TokenAndPositionEmbedding(vocab_size, d_model, block_size).to(device)
    dummy_idx = torch.randint(0, vocab_size, (B, T), device=device)  # (4, 8)

    out = emb(dummy_idx)
    print(f"计算设备: {out.device}")
    print(f"输入形状 (B, T):    {dummy_idx.shape}")
    print(f"输出形状 (B, T, C): {out.shape}")
    assert out.shape == (B, T, d_model), "输出维度不匹配！"
    print("✅ Embedding 层在 M5 上自测通过")