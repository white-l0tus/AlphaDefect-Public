"""동일 전역 미니배치를 나누는 PPO 프로토타입. 프로세스 그룹은 호출자가 초기화한다."""
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def public_hl_loss(logits, target):
    """HL-Gauss의 행별 교차 엔트로피. 분산 학습에서는 전역 행 수로 정규화한다."""
    return -(target * logits.float().log_softmax(-1)).sum(-1)


class DDPLearner:
    def __init__(self, model):
        device = next(model.parameters()).device
        ids = [device.index] if device.type == "cuda" else None
        self.model = DistributedDataParallel(model, device_ids=ids, find_unused_parameters=True)
        self.world_size = dist.get_world_size()

    def local_indices(self, global_indices):
        return global_indices.tensor_split(self.world_size)[dist.get_rank()]

    @staticmethod
    def _sum(value):
        total = value.detach().clone()
        dist.all_reduce(total)
        return total

    def loss(self, terms):
        """모든 rank가 같은 순서로 (계수 적용 분자, 분모)를 전달한다. 빈 마스크의 기여는 0이다."""
        numerators, counts = zip(*terms)
        counts = self._sum(torch.stack(counts))
        denominators = torch.where(counts > 0, counts, 1.0)
        # DDP backward가 rank 수로 나누므로 전역 합의 기울기를 복원한다.
        return (torch.stack(numerators) / denominators).sum() * self.world_size

    def ppo_loss(self, logits, value, batch, *, clip, vf_coef, entropy_weight, extra_terms=(),
                 public_hl_logits=None, hl_target=None, pub_val_hl_coef=0.1):
        policy = torch.distributions.Categorical(logits=logits.float(), validate_args=False)
        # gather는 빈 마지막 shard에서도 동작한다.
        lp = policy.logits.gather(1, batch["ppo_a"][:, None]).squeeze(1)
        ratio = (lp - batch["ppo_olp"]).exp()
        adv, weight = batch["ppo_adv"], batch["ppo_w"]
        surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
        count = value.new_tensor(value.numel(), dtype=torch.float32)
        terms = [(-(weight * surrogate).sum(), weight.sum()),
                 (vf_coef * (value.float() - batch["ppo_ret"]).square().sum(), count),
                 (-(entropy_weight * policy.entropy()).sum(), count)]
        if public_hl_logits is not None:
            ce = public_hl_loss(public_hl_logits, hl_target)
            terms.append((pub_val_hl_coef * ce.sum(), count))
        delta = lp.detach() - batch["ppo_klp"]
        keep = batch["ppo_klw"]
        kl_parts = self._sum(torch.stack([((delta.exp() - 1 - delta) * keep).sum(), keep.sum()]))
        return self.loss([*terms, *extra_terms]), kl_parts[0] / kl_parts[1].clamp_min(1)

    @torch.no_grad()
    def update_fh_sd(self, sd, targets, mask):
        count = self._sum(mask.sum())
        mean = self._sum((targets * mask[:, None]).sum(0)) / count.clamp_min(1)
        variance = self._sum(((targets - mean).square() * mask[:, None]).sum(0)) / count.clamp_min(1)
        sd.lerp_(variance.sqrt().clamp_min(1e-3), 0.01 * (count > 16).float())

    def step(self, optimizer, max_norm, *, own_clip=(), bad_local=False):
        """DDP backward 완료 뒤 호출한다. skip 시 모든 옵티마이저 상태를 보존한다."""
        params = list(self.model.parameters())
        separate = {id(p) for group in own_clip for p in group}
        groups = [[p for p in params if id(p) not in separate], *own_clip]
        bad = torch.as_tensor(bad_local, device=params[0].device, dtype=torch.int32).clone()
        for group in groups:
            if any(p.grad is not None for p in group):
                norm = torch.nn.utils.clip_grad_norm_(group, max_norm)
                bad |= (~torch.isfinite(norm)).int()
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.item():
            return False
        muon = getattr(optimizer, "muon", None)
        if muon is not None:
            muon.step(params[0].new_ones(()))
            for p in muon.params:
                p.grad = None
        optimizer.step()
        return True

    @staticmethod
    def epoch_stop(global_kl_sum, accepted_batches, target_kl):
        # ppo_loss에서 이미 전역화한 KL을 성공한 미니배치마다 한 번 누적한다.
        return global_kl_sum / max(accepted_batches, 1) > 1.5 * target_kl

    def publish(self, update_ema, publish_weights):
        if dist.get_rank() == 0:
            update_ema(self.model.module)
            publish_weights()
