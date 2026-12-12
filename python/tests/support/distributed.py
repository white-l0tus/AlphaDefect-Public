"""ddp 공용 테스트 도구."""
import hashlib
import torch
import torch.distributed as dist
from tests.support.models import batch_of, varied_frame
from sts2rl.model import ModelConfig, PolicyValueNet, batch_to, cand_attn_meta
from sts2rl.muon import Muon, select
from sts2rl.schedulefree import AdamScheduleFree
from sts2rl.train import guarded_step, skip_step


def digest(state):
    h = hashlib.sha256()

    def visit(x):
        if isinstance(x, dict):
            for k, v in sorted(x.items(), key=lambda kv: str(kv[0])):
                visit(k)
                visit(v)
        elif isinstance(x, (tuple, list)):
            for v in x:
                visit(v)
        elif isinstance(x, torch.Tensor):
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.detach().contiguous().numpy().tobytes())
        else:
            h.update(repr(x).encode() + b"\0")

    visit(state)
    return h.hexdigest()


class Learner:
    def __init__(self):
        torch.manual_seed(1234)
        self.net = PolicyValueNet(
            ModelConfig(
                d=64,
                layers=2,
                heads=4,
                ff_mult=4,
                cand_attn=True,
                cand_attn_cross=False,
                cand_edge_bias=True,
                cand_zero_sum=True,
                unified_cand=True,
                combat_aux=True,
                future_head=True,
            )
        ).train()
        self.mu = Muon(select(self.net), lr=0.0001, sf=True)
        self.fh = [p for n, p in self.net.named_parameters() if n.startswith("fh_")]
        self.main = [p for n, p in self.net.named_parameters() if not n.startswith("fh_")]
        self.ad = AdamScheduleFree(self.main, lr=0.0001)
        self.ad.muon = self.mu
        self.fa = torch.optim.Adam(self.fh, lr=0.0001, eps=1e-5)
        self.ema = {n: p.detach().clone() for n, p in self.net.named_parameters()}

    def state(self):
        return (
            self.net.state_dict(),
            self.mu.state_dict(),
            self.ad.state_dict(),
            self.fa.state_dict(),
            self.ema,
        )

    def backward(self, indices, step, distributed):
        b = batch_of([varied_frame(3 + i % 4, 100 * step + i) for i in indices], [i % 2 for i in indices])
        meta = cand_attn_meta(
            *(b[k].numpy() for k in ("core_idx", "core_mask", "cand_step", "cand_slot")),
            int(b["width"]),
            cross=False,
        )
        b["ca_groups"] = batch_to("ca_groups", meta["ca_groups"], torch.from_numpy)
        self.net.zero_grad(set_to_none=True)
        lg, v, _phi, ex = self.net.forward_all(b)
        policy = torch.distributions.Categorical(logits=lg)
        i = torch.tensor(indices)
        lp = policy.log_prob(i % 3)
        keep = (i % 3 != 0).float()
        w = (i % 5).float() / 4
        ratio = (lp + 1.5).exp()
        adv = (i - 15.0) / 10
        counts = torch.stack([w.sum(), keep.sum()])
        scale = dist.get_world_size() if distributed else 1
        if distributed:
            dist.all_reduce(counts)
        loss = -scale * (w * torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)).sum() / counts[0]
        loss += (((v - adv) ** 2).mean() - 0.01 * policy.entropy().mean()) * (scale * len(i) / 32)
        # Auxiliary labels occur only on the second shard. phi is globally unused.
        if int(i.max()) >= 16:
            mask = i >= 16
            loss += scale * ex["aux"][mask].square().sum() / 32
            rows = mask[b["cand_step"]]
            loss += scale * ex["fh"][rows].square().sum() / 1024
        loss.backward()
        kl = scale * ((ratio.detach() - 1 - lp.detach() - 1.5) * keep).sum() / counts[1]
        if distributed:
            dist.all_reduce(kl)
            kl.div_(scale)
        return kl.item()

    def advance(self, distributed, sync=None, zero_step=False):
        """sync：分布式路径（L1-c）——免调度 Adam 不按 bad.item() 跳过，非有限步改为梯度 0 的一步。
        zero_step：单卡对照照这个新语义补走那一步（跳过后把有梯度的参数的梯度清 0 再 step）。"""
        bad = guarded_step(self.net, self.ad, 0.5, [self.fh], distributed=distributed, sync=sync)
        skip_step(self.fa, bad, guarded_step.last_bad_host)
        if zero_step and bool(bad):
            for p in self.main:
                if p.grad is not None:
                    p.grad = torch.zeros_like(p)
            self.ad.step()
        if not bool(bad):
            for name, p in self.net.named_parameters():
                self.ema[name].lerp_(p.detach(), 0.01)
        return not bool(bad)
