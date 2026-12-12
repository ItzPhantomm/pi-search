"""Tests for the ~150K-parameter trainable neural ranker."""

from pathlib import Path

from pi_search.neural_weights import (
    PiNeuralRanker,
    TrainingSample,
    _normalize_topic_candidates,
    run_auto_train,
    run_training,
)


def test_parameter_count_around_700k():
    model = PiNeuralRanker()
    assert model.slow_params == 502_337
    assert 195_000 <= model.plastic_params <= 205_000
    assert model.plastic_params == 198_644
    assert model.total_params == 700_981


def test_training_reduces_loss_and_saves_weights(tmp_path: Path):
    w_path = tmp_path / "test_150k.npz"
    r_path = tmp_path / "replay.jsonl"
    rep = run_training(
        topics=[],
        epochs=20,
        lr=0.01,
        use_wiki=False,
        weights_path=w_path,
        replay_path=r_path,
    )
    assert rep.slow_params == 502_337
    assert rep.plastic_params == 198_644
    assert rep.total_params == 700_981
    assert rep.final_loss < rep.initial_loss
    assert rep.final_acc > rep.initial_acc
    assert rep.lm_windows > 0
    assert rep.lm_after_ppl < rep.lm_before_ppl
    assert len(rep.topic_improvements) >= 1
    assert w_path.exists()

    loaded = PiNeuralRanker.load_or_init(w_path)
    assert loaded.train_steps > 0
    s_pos = loaded.score_batch(["LOCATION"], ["AlbertEinstein"], ["KNOWN_FOR"], ["Relativity"])[0]
    s_neg = loaded.score_batch(["LOCATION"], ["AlbertEinstein"], ["KNOWN_FOR"], ["Mars"])[0]
    assert s_pos > s_neg
    gen = loaded.generate_english("AlbertEinstein", prompt="Albert Einstein ")
    assert len(gen) > len("Albert Einstein")


def test_brain_plastic_online_adaptation():
    model = PiNeuralRanker()
    before = float(model.score_batch(["LOCATION"], ["NewEntityX"], ["LOCATED_IN"], ["India"])[0])
    samples = [
        TrainingSample(intent="LOCATION", subject="NewEntityX", relation="LOCATED_IN", obj="India", label=1.0)
        for _ in range(4)
    ]
    delta = model.plastic_adapt(samples, eta_fast=0.08, decay=0.001)
    after = float(model.score_batch(["LOCATION"], ["NewEntityX"], ["LOCATED_IN"], ["India"])[0])
    assert delta > 0.0
    assert after > before


def test_unseen_subject_does_not_saturate_on_unrelated_triples(tmp_path: Path):
    w_path = tmp_path / "test_unseen.npz"
    r_path = tmp_path / "replay.jsonl"
    run_training(
        topics=[],
        epochs=20,
        lr=0.01,
        use_wiki=False,
        weights_path=w_path,
        replay_path=r_path,
    )
    loaded = PiNeuralRanker.load_or_init(w_path)
    p_unrelated = float(loaded.score_batch(["GENERAL"], ["Fishes"], ["LOCATED_IN"], ["Milky Way"])[0])
    assert p_unrelated < 0.75


def test_topic_normalization_and_auto_train_cycle(tmp_path: Path):
    cands = _normalize_topic_candidates("What are Fishes?")
    assert "Fishes" in cands
    assert "Fish" in cands

    w_path = tmp_path / "test_auto.npz"
    r_path = tmp_path / "replay.jsonl"
    seen_epochs = []
    seen_cycles = []
    reports = run_auto_train(
        cycles=1,
        epochs_per_cycle=6,
        topics_per_cycle=1,
        use_wiki=False,
        interval_sec=0.0,
        weights_path=w_path,
        replay_path=r_path,
        on_epoch=lambda ep, l, a: seen_epochs.append(ep),
        on_cycle=lambda cyc, bt, lh, rep, pr: seen_cycles.append((cyc, bt, pr)),
    )
    assert len(reports) == 1
    assert seen_epochs == [1, 2, 3, 4, 5, 6]
    assert len(seen_cycles) == 1
    assert len(seen_cycles[0][2]) >= 1
