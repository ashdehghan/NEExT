"""Tests for FeatureImportance: held-out protocol and the unsupervised ordering."""

import networkx as nx
import pandas as pd
import pytest

from NEExT.framework import NEExT
from NEExT.ml_models import FeatureImportance, MLModels

FEATURES = ["page_rank", "degree_centrality", "closeness_centrality", "clustering_coefficient"]


def _collection_and_features(n_graphs=24):
    nxt = NEExT(log_level="ERROR")
    graphs = []
    for k in range(n_graphs):
        if k % 2 == 0:
            g = nx.erdos_renyi_graph(20, 0.2, seed=k)
        else:
            g = nx.barabasi_albert_graph(20, 2, seed=k)
        g.graph["label"] = k % 2
        graphs.append(g)
    collection = nxt.load_from_networkx(graphs)
    features = nxt.compute_node_features(collection, feature_list=FEATURES, show_progress=False)
    return collection, features


@pytest.mark.parametrize("algorithm", ["supervised_greedy", "supervised_fast"])
def test_holdout_graphs_never_reach_supervised_selection(monkeypatch, algorithm):
    collection, features = _collection_and_features()
    seen_graph_ids = set()
    original_init = MLModels.__init__

    def recording_init(self, graph_collection, embeddings, *args, **kwargs):
        seen_graph_ids.update(graph.graph_id for graph in graph_collection.graphs)
        seen_graph_ids.update(embeddings.embeddings_df["graph_id"].tolist())
        original_init(self, graph_collection, embeddings, *args, **kwargs)

    monkeypatch.setattr(MLModels, "__init__", recording_init)

    importance = FeatureImportance(
        graph_collection=collection,
        features=features,
        algorithm=algorithm,
        n_iterations=2,
        n_jobs=1,
        parallel_backend="thread",
        holdout_size=0.25,
    )
    results = importance.compute()

    assert len(importance.heldout_graph_ids) == 6
    assert seen_graph_ids
    assert seen_graph_ids.isdisjoint(importance.heldout_graph_ids)
    assert seen_graph_ids == set(importance.train_graph_ids)
    assert len(results["heldout_performance"]) == len(features.feature_columns)
    assert results["heldout_performance"].between(0.0, 1.0).all()


def test_without_holdout_keeps_previous_output():
    collection, features = _collection_and_features()
    results = FeatureImportance(
        graph_collection=collection,
        features=features,
        algorithm="supervised_fast",
        n_iterations=2,
        n_jobs=1,
        parallel_backend="thread",
    ).compute()

    assert "heldout_performance" not in results.columns
    assert sorted(results["feature_name"]) == sorted(features.feature_columns)


def test_unsupervised_order_is_deterministic_and_complete():
    collection, features = _collection_and_features()

    def run(seed):
        return FeatureImportance(
            graph_collection=collection,
            features=features,
            algorithm="unsupervised",
            random_state=seed,
            unsupervised_n_pairs=100,
        ).compute()

    first = run(7)
    second = run(7)

    assert first["feature_name"].tolist() == second["feature_name"].tolist()
    assert sorted(first["feature_name"]) == sorted(features.feature_columns)
    assert first["max_abs_correlation"].iloc[0] == 0.0
    assert first["variance"].iloc[0] == first["variance"].max()


def test_node_sampling_is_reproducible_with_seed():
    collection, _ = _collection_and_features()
    collection.node_sample_rate = 0.5

    collection.sample_nodes(random_seed=3)
    first = [list(graph.sampled_nodes) for graph in collection.graphs]
    collection.sample_nodes(random_seed=3)
    second = [list(graph.sampled_nodes) for graph in collection.graphs]

    assert first == second


def test_scoring_selects_the_metric(monkeypatch):
    """Greedy selection maximises the requested metric, and accuracy stays the default."""
    collection, features = _collection_and_features()
    original_compute = MLModels.compute

    def fake_compute(self):
        results = original_compute(self)
        results["accuracy"], results["f1_score"] = [0.25], [0.75]
        return results

    monkeypatch.setattr(MLModels, "compute", fake_compute)
    kwargs = {"feature_importance_algorithm": "supervised_greedy", "n_iterations": 1, "n_jobs": 1, "parallel_backend": "thread"}
    nxt = NEExT(log_level="ERROR")
    assert set(nxt.compute_feature_importance(collection, features, **kwargs)["avg_performance"]) == {0.25}
    assert set(nxt.compute_feature_importance(collection, features, scoring="f1_macro", **kwargs)["avg_performance"]) == {0.75}


def test_heldout_performance_uses_the_requested_metric(monkeypatch):
    collection, features = _collection_and_features()
    monkeypatch.setattr("NEExT.ml_models.feature_importance.f1_score", lambda *args, **kwargs: 0.123)
    kwargs = {"graph_collection": collection, "features": features, "algorithm": "unsupervised", "holdout_size": 0.25}
    assert set(FeatureImportance(scoring="f1_macro", **kwargs).compute()["heldout_performance"]) == {0.123}
    assert 0.123 not in set(FeatureImportance(**kwargs).compute()["heldout_performance"])


def test_unknown_scoring_is_rejected():
    collection, features = _collection_and_features(4)
    with pytest.raises(ValueError):
        FeatureImportance(graph_collection=collection, features=features, algorithm="unsupervised", scoring="roc")


def _set_labels(collection, labels):
    for graph, label in zip(collection.graphs, labels):
        graph.graph_label = label


def _kinds_of_model_trained(monkeypatch, collection, features, **kwargs):
    kinds, original_init = set(), MLModels.__init__

    def recording_init(self, *args, **init_kwargs):
        kinds.add(init_kwargs["model_type"])
        original_init(self, *args, **init_kwargs)

    monkeypatch.setattr(MLModels, "__init__", recording_init)
    FeatureImportance(
        graph_collection=collection, features=features, algorithm="supervised_fast", n_iterations=2, n_jobs=1, parallel_backend="thread", **kwargs
    ).compute()
    return kinds


def test_whole_float_labels_are_classes_with_a_warning(monkeypatch):
    collection, features = _collection_and_features()
    _set_labels(collection, [float(k % 2) for k in range(24)])
    with pytest.warns(UserWarning, match="task='regression'"):
        assert _kinds_of_model_trained(monkeypatch, collection, features) == {"classifier"}


def test_task_regression_overrides_whole_float_labels(monkeypatch):
    collection, features = _collection_and_features()
    _set_labels(collection, [float(k) for k in range(24)])
    assert _kinds_of_model_trained(monkeypatch, collection, features, task="regression") == {"regressor"}


def test_fractional_labels_are_regression_targets(monkeypatch):
    collection, features = _collection_and_features()
    _set_labels(collection, [k / 7 for k in range(24)])
    assert _kinds_of_model_trained(monkeypatch, collection, features) == {"regressor"}


@pytest.mark.filterwarnings("ignore:Graph labels are floats")
def test_supervised_selection_on_egonets_classifies():
    nxt = NEExT(log_level="ERROR")
    g = nx.barabasi_albert_graph(40, 2, seed=1)
    nodes = pd.DataFrame({"node_id": list(g.nodes), "label": [int(g.degree(v) > 3) for v in g.nodes]})
    edges = pd.DataFrame(list(g.edges), columns=["src_node_id", "dest_node_id"])
    graph = nxt.load_single_graph_from_dfs(edges_df=edges, nodes_df=nodes, graph_type="igraph")
    egonets = nxt.compute_k_hop_egonets(graph, k_hop=1, egonet_feature_target="label")
    features = nxt.compute_node_features(egonets, feature_list=FEATURES, feature_scope="global", show_progress=False)
    importance = FeatureImportance(
        graph_collection=egonets, features=features, algorithm="supervised_greedy", n_iterations=2, n_jobs=1, parallel_backend="thread"
    )
    assert importance._is_classifier()
    assert importance.compute()["avg_performance"].between(0.5, 1.0).all()  # accuracies, not errors of a regression
