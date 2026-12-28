"""Independent tree-level votes, including rows with no out-of-bag prediction."""
import numpy as np
import pytest
from braid.scoring.model import TranscriptScorer


def test_votes_only_oob_balanced_accuracy():
    model = TranscriptScorer()
    X = np.repeat(np.linspace(0, 2, 100)[:, None], model.n_features, axis=1)
    y = (X[:, 0] > 1.25).astype(int)
    model.train(X, y, n_estimators=1, max_depth=2)
    forest = model._model
    tree, = forest.estimators_
    if hasattr(forest, "estimators_samples_"):
        used, = forest.estimators_samples_
    else:
        used = np.random.RandomState(tree.random_state).randint(len(y), size=len(y))
    held = sorted(set(range(len(y))) - set(used))
    assert len(held) < len(y)
    actual = y[held]
    predicted = tree.predict(X[held])
    rates = [sum(predicted[actual == k] == k) / sum(actual == k) for k in (0,1)]
    assert model._training_metadata["oob_balanced_accuracy"] == pytest.approx(sum(rates)/2)
    assert model._training_metadata["oob_n_valid"] == len(held)


def test_no_oob_score_without_both_classes():
    model = TranscriptScorer()
    model.train(np.zeros((2,model.n_features)), np.array([0,1]), n_estimators=1)
    assert model._training_metadata["oob_balanced_accuracy"] is None


def test_class_order_and_label_alignment():
    import pandas as pd
    from types import SimpleNamespace
    model = TranscriptScorer()
    X = pd.DataFrame(np.zeros((2,model.n_features)), index=["01","1"],columns=model._feature_names)
    with pytest.raises(ValueError):
        model.train(X,pd.Series([0,1],index=["1","01"]),n_estimators=1)
    model._model = SimpleNamespace(classes_=np.array([1,0]),
                  predict_proba=lambda m: np.array([[.11,.89],[.79,.21]])[:len(m)])
    model._trained = True
    assert model.score(X.iloc[0]) == .11
    np.testing.assert_allclose(model.score_batch(X),[.11,.79])
