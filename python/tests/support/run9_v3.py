"""run9_v3 공용 테스트 도구."""
def source(net):
    return {"state": net.state_dict(), "config": {"model": vars(net.cfg)},
            "content_names": list(net.content_names), "vocab_n": 2048, "obs_format": 27}
