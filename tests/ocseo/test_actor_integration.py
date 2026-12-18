"""End-to-end CPU test of the veRL legacy actor with loss_mode=ocseo.

Runs the real DataParallelPPOActor.update_policy on a tiny random Qwen2 model
(no FSDP, single gloo process). Skipped if veRL's import deps are missing.
"""

import copy
import os

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tensordict")
pytest.importorskip("omegaconf")

from omegaconf import OmegaConf  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _dist():
    if not torch.distributed.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29533")
        torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    # These tests run on CPU tensors. With flash-attn installed (the GPU env), veRL
    # routes log-probs through flash-attn's Triton cross-entropy, which needs CUDA.
    import verl.utils.torch_functional as tf

    saved = tf.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE
    tf.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = False
    yield
    tf.FLAH_ATTN_CROSS_ENTROPY_LOSS_AVAILABLE = saved


def _model(seed=0):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=37, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    cfg._attn_implementation = "eager"
    return Qwen2ForCausalLM(cfg).float()


def _config(**policy_loss):
    pl = {"loss_mode": "ocseo", "ocseo_lambda": 0.5, "ocseo_tau": 0.05, **policy_loss}
    return OmegaConf.create({
        "use_remove_padding": False, "use_fused_kernels": False, "ulysses_sequence_parallel_size": 1,
        "use_dynamic_bsz": False, "use_prefix_grouper": False, "entropy_from_logits_with_chunking": False,
        "use_torch_compile": False, "entropy_checkpointing": False, "calculate_entropy": False,
        "fsdp_config": {"dtype": "float32"}, "policy_loss": pl,
        "ppo_mini_batch_size": 4, "ppo_micro_batch_size_per_gpu": 2, "ppo_epochs": 1,
        "use_kl_loss": False, "entropy_coeff": 0.0, "loss_agg_mode": "token-mean", "grad_clip": 1.0,
        "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.2, "clip_ratio_c": 3.0,
        "global_batch_info": {}, "use_rollout_log_probs": False, "ppo_max_token_len_per_gpu": 1024,
    })


def _batch(model, with_teacher=True):
    from verl import DataProto

    torch.manual_seed(1)
    B, P, R, TP = 4, 3, 5, 6
    prompt = torch.randint(1, 37, (B, P))
    resp = torch.randint(1, 37, (B, R))
    resp_mask = torch.ones(B, R)
    resp_mask[1, 3:] = 0  # trailing padding
    resp[1, 3:] = 0
    input_ids = torch.cat([prompt, resp], 1)
    attn = torch.cat([torch.ones(B, P), resp_mask], 1).long()
    pos = (attn.cumsum(-1) - 1).clamp_min(0)
    scores = torch.zeros(B, R)
    rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
    scores[torch.arange(B), resp_mask.sum(-1).long() - 1] = rewards
    adv = ((rewards - rewards.mean()) / rewards.std())[:, None] * resp_mask
    td = {
        "responses": resp, "response_mask": resp_mask, "input_ids": input_ids,
        "attention_mask": attn, "position_ids": pos, "advantages": adv,
        "token_level_scores": scores,
    }
    if with_teacher:
        tprompt = torch.randint(1, 37, (B, TP))
        t_ids = torch.cat([tprompt, resp], 1)
        t_attn = torch.cat([torch.ones(B, TP), resp_mask], 1).long()
        td.update({
            "teacher_input_ids": t_ids, "teacher_attention_mask": t_attn,
            "teacher_position_ids": (t_attn.cumsum(-1) - 1).clamp_min(0),
            "teacher_available": torch.tensor([True, True, True, False]),
        })
    data = DataProto.from_dict(tensors=td, meta_info={"temperature": 1.0, "pad_token_id": 0, "global_steps": 1})
    with torch.no_grad():
        from verl.workers.actor.dp_actor import DataParallelPPOActor

        probe = DataParallelPPOActor(_config(ocseo_actuator="global", ocseo_lambda=0.0), model, None)
        lp = probe._forward_micro_batch({**data.batch, "pad_token_id": 0}, temperature=1.0)["log_probs"]
    data.batch["old_log_probs"] = lp
    return data


def _run(cfg, model, data):
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    actor = DataParallelPPOActor(cfg, model, opt)
    metrics = actor.update_policy(copy.deepcopy(data))
    return actor, metrics


def _flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_ocseo_da_update_runs_and_logs():
    base = _model()
    data = _batch(base)
    model = copy.deepcopy(base)
    actor, m = _run(_config(), model, data)
    assert actor._teacher_mode == "ocseo_live" and actor._teacher_shadow is None
    for k in ("ocseo/selected_frac", "ocseo/abstain_frac", "ocseo/old_lp_parity_max", "actor/ocseo_aux_loss"):
        assert k in m, k
    parity = m["ocseo/old_lp_parity_max"]
    parity = parity[0] if isinstance(parity, list) else parity
    assert parity < 1e-4  # scoring pass sees exactly pi_old
    assert torch.isfinite(_flat(model)).all()


def test_zero_strength_reproduces_baseline_update():
    base = _model()
    data = _batch(base)
    m_zero, m_global0 = copy.deepcopy(base), copy.deepcopy(base)
    _run(_config(ocseo_lambda=0.0, ocseo_alpha=0.0, ocseo_beta=0.0), m_zero, data)
    _run(_config(ocseo_actuator="global", ocseo_lambda=0.0), m_global0, _batch(base, with_teacher=False))
    assert torch.allclose(_flat(m_zero), _flat(m_global0), atol=1e-7)


def test_positive_strength_changes_update():
    base = _model()
    data = _batch(base)
    m_zero, m_da = copy.deepcopy(base), copy.deepcopy(base)
    _run(_config(ocseo_lambda=0.0), m_zero, data)
    _run(_config(ocseo_lambda=5.0, ocseo_score="none"), m_da, data)
    assert not torch.allclose(_flat(m_zero), _flat(m_da))


def test_fixed_teacher_uses_initial_shadow():
    base = _model()
    data = _batch(base)
    actor, _ = _run(_config(ocseo_teacher="fixed"), copy.deepcopy(base), data)
    assert actor._teacher_mode == "fixed" and actor._teacher_shadow is not None


def test_missing_teacher_inputs_raise():
    base = _model()
    data = _batch(base, with_teacher=False)
    with pytest.raises(ValueError, match="teacher"):
        _run(_config(), copy.deepcopy(base), data)


def test_batch_median_tau_and_shuffle_run_end_to_end():
    base = _model()
    data = _batch(base)
    _, m = _run(_config(ocseo_tau_mode="batch_median", ocseo_direction_control="shuffle",
                        ocseo_actuator="da_hybrid"), copy.deepcopy(base), data)
    tau = m["ocseo/tau"]
    tau = tau[0] if isinstance(tau, list) else tau
    assert 0 < tau < 1
    assert "ocseo/weight_mass" in m
