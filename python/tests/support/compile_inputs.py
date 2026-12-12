"""actor_compile 공용 테스트 도구."""
from tests.support.models import batch_of, select_frame, strikes_frame, varied_frame


def make_batch(size, n, seed):
    frames = [varied_frame(n, seed), select_frame(), strikes_frame()]
    obs = [frames[i % 3] for i in range(size)]
    return batch_of(obs, [int(i % 3 == 1) for i in range(size)], dedup="all")
