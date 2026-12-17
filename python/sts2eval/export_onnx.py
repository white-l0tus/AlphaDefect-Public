"""조립된 고정 크기 배치용 공개 추론 ONNX 내보내기. 입력 패딩은 actor_cg.StaticBatch와 같다."""
import torch


class PublicExport(torch.nn.Module):
    def __init__(self, net, batch, *, skip_aux=False):
        super().__init__()
        if not net.cfg.public_value_head:
            raise ValueError("공개 가치 헤드가 필요합니다")
        self.net = net
        self.skip_aux = skip_aux
        self.constants = {k: v for k, v in batch.items() if not torch.is_tensor(v)}
        # Dynamo는 쓰이지 않은 인자도 그래프 입력으로 남긴다. 비공개 열은 전달하지 않는다.
        self.inputs = tuple(k for k in batch if k not in self.constants
                            and not k.startswith(("draw_", "priv_", "roll_", "fut_", "orc_")))
        self.outputs = ["logits", "v_pub"]
        if not skip_aux:
            for name, enabled in (("surv", net.cfg.survival_head), ("aux_v5", net.cfg.combat_aux_v5),
                                  ("cand_room", net.cfg.cand_room_head), ("hp_dist", net.cfg.combat_hp_dist)):
                if enabled:
                    self.outputs.append(name)

    def forward(self, *args):
        b = {**self.constants, **dict(zip(self.inputs, args))}
        logits, value, _, ex = self.net.forward_all(b, export_public=True, skip_aux=self.skip_aux)
        return (logits, value, *(ex[k] for k in self.outputs[2:]))


@torch.no_grad()
def export_onnx(net, batch, path, *, skip_aux=False):
    """eval 모드의 망과 StaticBatch.inputs를 받는다. 미사용 입력은 ONNX에서 제거된다."""
    import onnx
    if net.training:
        raise ValueError("내보내기 전 net.eval()을 호출하세요")
    wrapper = PublicExport(net, batch, skip_aux=skip_aux).eval()
    torch.onnx.export(wrapper, tuple(batch[k] for k in wrapper.inputs), path, input_names=list(wrapper.inputs),
                      output_names=wrapper.outputs, opset_version=18, dynamo=True, external_data=False)
    graph = onnx.load(path)
    used = {key for node in graph.graph.node for key in node.input}
    for entry in list(graph.graph.input):
        if entry.name not in used:
            graph.graph.input.remove(entry)
    onnx.helper.set_model_props(graph, {"surv_mode": net.cfg.survival_mode})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def main():
    """python -m sts2eval.export_onnx CHECKPOINT OUTPUT --weights ema [--skip-aux]"""
    import argparse
    import numpy as np
    from sts2env import protocol as p
    from sts2rl.actor_cg import StaticBatch
    from sts2rl.features import Ragged, collate_ragged
    from .policy import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--weights", default="auto")
    parser.add_argument("--skip-aux", action="store_true")
    parser.add_argument("--bucket", type=int, nargs=5, default=(1, 48, 96, 160, 32),
                        metavar=("FRAMES", "CORE", "MEMORY", "TOKENS", "CANDIDATES"))
    args = parser.parse_args()
    policy = load_policy(args.checkpoint, weights=args.weights)
    header = np.zeros(p.HEADER_INTS, np.int32)
    header[:4] = policy.contract.obs_format, int(p.DecisionKind.COMBAT), 1, 1
    frame = p.Obs(header, np.array([[p.TokenKind.GLOBAL, 0, 0, -1, 0]], np.int32),
                  np.zeros((1, p.TOK_FEATS), np.float32), np.zeros((1, 2), np.float32),
                  np.array([[0, -1, -1, 0, 0]], np.int32), np.zeros((1, p.CAND_FEATS), np.float32))
    if policy.contract.tactical_calc:
        frame.tac_glob = np.zeros(p.TAC_GLOB, np.float32)
        frame.tac_cand = np.zeros((1, p.tac_cand_width(policy.contract.tactical_calc)), np.float32)
    batch = collate_ragged(Ragged.from_obs([frame], np.ones(1, np.int64)), **policy.contract.collate_kwargs()).to("cpu")
    static = StaticBatch(batch, tuple(args.bucket), torch.device("cpu"))
    static.copy(batch)
    export_onnx(policy.net, static.inputs, args.output, skip_aux=args.skip_aux)


if __name__ == "__main__":
    main()
