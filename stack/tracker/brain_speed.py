"""How many sequence entries per second can a causal transformer of a given size process on this GPU?
Answers "how big can the fight brain be": a fight costs 2 fighters x 50 ticks x 3 entries = 300 entries per second.

  python tools/brain_speed.py
"""
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.n2(x))


T = 300                                        # 2 s of memory at 3 entries per tick
for name, L, d, h in (("11M", 6, 384, 6), ("25M", 8, 512, 8), ("85M", 12, 768, 12), ("0.4B (small LLM size)", 24, 896, 14), ("1.3B (LLM size)", 28, 1536, 12)):
    net = nn.Sequential(nn.Linear(64, d), *[Block(d, h) for _ in range(L)], nn.Linear(d, 32)).cuda()
    opt = torch.optim.AdamW(net.parameters(), 1e-4)
    row = {"model": name, "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 1)}
    for mode in ("act", "learn"):
        B = 256
        while B >= 1:
            try:
                x = torch.randn(B, T, 64, device="cuda")
                n, t0 = 0, None
                for i in range(6):
                    if i == 1:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.float16):
                        if mode == "act":
                            with torch.no_grad():
                                net(x)
                        else:
                            opt.zero_grad()
                            net(x).float().square().mean().backward()
                            opt.step()
                    n += i >= 1
                torch.cuda.synchronize()
                row[f"{mode}_entries_per_s"] = int(n * B * T / (time.time() - t0))
                row[f"{mode}_fights_in_real_time"] = row[f"{mode}_entries_per_s"] // 300
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                B //= 2
    print(json.dumps(row), flush=True)
    del net, opt
    torch.cuda.empty_cache()
