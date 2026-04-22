import pytest

import numpy as np
import torch

from MRQ.buffer import ReplayBuffer

@pytest.fixture
def strb_for_masking():
    buffer = ReplayBuffer(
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
    for i in range(4):
        buffer.add(
            state=torch.tensor([float(i)]),
            action=12.0,
            reward=7,
            next_state=torch.tensor([i+1.0]),
            terminated=False,
            truncated=False,
        )
    return buffer

def test_subtrajectory_replay_buffer_no_end(strb_for_masking):
    strb_for_masking.add(
        state=torch.tensor([4.0]),
        action=12.0,
        reward=7,
        next_state=torch.tensor([5.0]),
        terminated=False,
        truncated=False,
    )
    assert (strb_for_masking.mask == torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_termination(strb_for_masking):
    strb_for_masking.add(
        state=torch.tensor([4.0]),
        action=12.0,
        reward=7,
        next_state=torch.tensor([5.0]),
        terminated=True,
        truncated=False,
    )
    assert (strb_for_masking.mask == torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_truncation(strb_for_masking):
    strb_for_masking.add(
        state=torch.tensor([4.0]),
        action=12.0,
        reward=7,
        next_state=torch.tensor([5.0]),
        terminated=False,
        truncated=True,
    )
    assert (strb_for_masking.mask == torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])).all()

def test_subtrajectory_replay_buffer_respects_episode_boundaries_on_termination(strb_for_masking):
    buffer = strb_for_masking # all non-negative
    buffer.add(
        state=torch.tensor([4.0]),
        action=12.0,
        reward=7,
        next_state=torch.tensor([5.0]),
        terminated=True,
        truncated=False,
    ) # still non-negative
    for i in range(-4, 0): # next episode, all negative
        buffer.add(
            state=torch.tensor([float(i)]),
            action=12.0,
            reward=7,
            next_state=torch.tensor([i-1.0]),
            terminated=False,
            truncated=False,
        )
    obs_subseqs, *_ = buffer.sample(
        horizon=3,
        include_intermediate=True,
    )
    for obs_subseq in obs_subseqs:
        assert (obs_subseq >= 0).all() or (obs_subseq <= 0).all()

