import torch, torch.nn.functional as F, time
from vit import SmallViT, SelfAttention
torch.manual_seed(0)
m = SmallViT()
x = torch.rand(8, 3, 64, 64)
print("logits", m(x).shape, "params", sum(p.numel() for p in m.parameters()))
lg, maps = m(x, return_attention=True)
print("attention maps", len(maps), maps[0].shape, "rows sum to 1:", torch.allclose(maps[0].sum(-1), torch.ones(8, 3, 65), atol=1e-5))

# 1. hand-written attention == PyTorch's reference implementation
a = SelfAttention(192, 3).eval()
t = torch.randn(4, 65, 192)
B, N, D = t.shape
q, k, v = a.qkv(t).view(B, N, 3, 3, 64).permute(2, 0, 3, 1, 4)
ref = a.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
print("matches F.scaled_dot_product_attention:", torch.allclose(a(t), ref, atol=1e-5))

# 2. patch embedding == flatten patches + linear layer
pe = m.patch_embed
p = x[:1].unfold(2, 8, 8).unfold(3, 8, 8)                          # 1,3,8,8,8,8
p = p.permute(0, 2, 3, 1, 4, 5).reshape(1, 64, 3 * 8 * 8)
lin = p @ pe.weight.reshape(192, -1).T + pe.bias
print("patch conv == linear on flattened patches:", torch.allclose(pe(x[:1]).flatten(2).transpose(1, 2), lin, atol=1e-5))

# 3. can it learn? overfit 64 random images with random labels
m.train(); xs, ys = torch.rand(64, 3, 64, 64), torch.randint(0, 10, (64,))
opt = torch.optim.Adam(m.parameters(), lr=1e-3); t0 = time.time()
for s in range(120):
    loss = F.cross_entropy(m(xs), ys); opt.zero_grad(); loss.backward(); opt.step()
    if s % 40 == 0: print("step", s, "loss", round(loss.item(), 3))
m.eval(); print("final train acc", (m(xs).argmax(1) == ys).float().mean().item(), "| s/step (cpu, bs64):", round((time.time()-t0)/120, 3))
