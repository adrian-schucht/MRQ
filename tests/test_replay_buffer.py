import pytest

import numpy as np
import torch

from MRQ.buffer import ReplayBuffer

@pytest.fixture
def empty_buffer():
    return ReplayBuffer(
        obs_shape=(1,),
        action_dim=1,
        max_action=10.0,
        pixel_obs=False,
        device=torch.device("cpu"),
        history=1,
        horizon=3,
        max_size=10,
        batch_size=100,
        prioritized=False,
        normalize_actions=False,
    )

def add(buffer, obs, next_obs, term, trunc):
    buffer.add(
        state=torch.tensor([float(obs)]),
        action=12.0,
        reward=7,
        next_state=torch.tensor([float(next_obs)]),
        terminated=term,
        truncated=trunc,
    )

@pytest.fixture
def prefilled_buffer(empty_buffer):
    buf = empty_buffer
    for i in range(4):
        add(buf, obs=i, next_obs=i+1, term=False, trunc=False)
    return buf

def test_subtrajectory_replay_buffer_no_end(prefilled_buffer):
    buf = prefilled_buffer
    add(buf, obs=4, next_obs=5, term=False, trunc=False)
    assert (buf.mask == torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_termination(prefilled_buffer):
    buf = prefilled_buffer
    add(buf, obs=4, next_obs=5, term=True, trunc=False)
    assert (buf.mask == torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_truncation(prefilled_buffer):
    buf = prefilled_buffer
    add(buf, obs=4, next_obs=5, term=False, trunc=True)
    assert (buf.mask == torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_has_horizon_as_min_episode_len(empty_buffer):
    buf = empty_buffer
    for i in range(3):
        add(buf, obs=i, next_obs=i+1, term=False, trunc=False)
    assert buf.mask.any()
    # ensure subtrajectories can be generated from a minimum-length episode
    state, *_ = buf.sample(
        horizon=3,
        include_intermediate=True,
    )
    assert len(state) > 0

def test_subtrajectory_replay_buffer_respects_episode_boundaries_on_termination(prefilled_buffer):
    buf = prefilled_buffer # all non-negative
    add(buf, obs=4, next_obs=5, term=True, trunc=False) # still non-negative

    for i in range(-4, 0): # next episode, all negative
        add(buf, obs=i, next_obs=i-1, term=False, trunc=False)

    obs_subseqs, *_ = buf.sample(
        horizon=3,
        include_intermediate=True,
    )
    for obs_subseq in obs_subseqs:
        assert (obs_subseq >= 0).all() or (obs_subseq <= 0).all()

def test_subtrajectory_replay_buffer_may_produce_termination_transitions(prefilled_buffer):
    buf = prefilled_buffer
    marker = 5.0
    add(buf, obs=4, next_obs=marker, term=True, trunc=False)

    _, _, next_state, _, _ = buf.sample(
        horizon=3,
        include_intermediate=True,
    )
    assert torch.tensor([marker]) in next_state

def test_subtrajectory_replay_buffer_may_not_produce_truncation_transitions(prefilled_buffer):
    buf = prefilled_buffer
    marker = 5.0
    add(buf, obs=4, next_obs=marker, term=False, trunc=True)

    _, _, next_state, _, _ = buf.sample(
        horizon=3,
        include_intermediate=True,
    )
    assert torch.tensor([marker]) not in next_state
