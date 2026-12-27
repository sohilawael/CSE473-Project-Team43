"""Small vision transformer for 64x64 images, trained from scratch (Milestone 2, classifier 3).

Layout follows the slides: image -> 8x8 patches -> one token per patch (linear layer) + class token
+ position -> 6 x [LN, self-attention, skip | LN, MLP, skip] -> LN + linear on the class token only.
Self-attention is written out by hand (q, k, v, softmax(q.k/sqrt(d)), weighted sum) so every line
can be explained in the oral.
"""
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, attn_drop=0.0):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by the number of heads"
        self.heads, self.dk = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)      # the three learned layers W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(dim, dim)         # mixes the heads back together
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x, return_weights=False):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        w = (q @ k.transpose(-2, -1)) / self.dk ** 0.5      # score of every token with every token
        w = w.softmax(dim=-1)                               # each row adds up to 1
        out = self.attn_drop(w) @ v                         # new token = weighted sum of the values
        out = self.proj(out.transpose(1, 2).reshape(B, N, D))
        return (out, w) if return_weights else out


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(dim), SelfAttention(dim, heads, drop)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x, return_weights=False):
        if return_weights:
            a, w = self.attn(self.ln1(x), True)
        else:
            a, w = self.attn(self.ln1(x)), None
        x = x + a                                   # skip connection around attention
        x = x + self.mlp(self.ln2(x))               # skip connection around the MLP
        return (x, w) if return_weights else x


class SmallViT(nn.Module):
    def __init__(self, img=64, patch=8, dim=192, depth=6, heads=3, mlp_ratio=2.0,
                 drop=0.1, num_classes=10):
        super().__init__()
        assert img % patch == 0
        self.n_patches = (img // patch) ** 2                       # 64 patches of 8x8 pixels
        # a conv with kernel = stride = patch is exactly "flatten each patch, then one linear layer"
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, dim))
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x, return_attention=False):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)         # (B, 64, dim): one token per patch
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1) + self.pos_embed
        x = self.drop(x)
        maps = []
        for blk in self.blocks:
            if return_attention:
                x, w = blk(x, True); maps.append(w)
            else:
                x = blk(x)
        logits = self.head(self.norm(x)[:, 0])                     # class token only
        return (logits, maps) if return_attention else logits
