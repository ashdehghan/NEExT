import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from NEExT.collections import GraphCollection
from NEExT.collections.egonet_collection import EgonetCollection
from NEExT.embeddings import Embeddings, GNNEmbeddings, GraphEmbeddings, compute_embedding_similarity
from NEExT.features import Features, StructuralNodeFeatures
from NEExT.ml_models import FeatureImportance

from .io import GraphIO


class NEExT:
    """
    Main interface class for the NEExT framework.

    This class maintains the state of various components and provides
    a unified interface for users to interact with the framework.

    Attributes:
        logger: Logger instance for the framework
    """

    def __init__(self, log_level: str = "INFO"):
        """
        Initialize the NEExT framework.

        Args:
            log_level: Initial logging level (default: "INFO")
        """
        # Initialize logger
        self.logger = logging.getLogger("NEExT")
        level_map = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL}
        self.logger.setLevel(level_map.get(log_level.upper(), logging.INFO))

        # Create console handler with formatting
        console_handler = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # Initialize components
        self.graph_io = GraphIO(logger=self.logger)

        self.logger.info("NEExT framework initialized")

    def set_log_level(self, level: str) -> None:
        """
        Set the logging level for the framework.

        Args:
            level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
        """
        level_map = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL}

        if level.upper() not in level_map:
            self.logger.error(f"Invalid log level: {level}")
            raise ValueError(f"Invalid log level. Choose from: {', '.join(level_map.keys())}")

        log_level = level_map[level.upper()]
        self.logger.setLevel(log_level)
        self.logger.info(f"Log level set to: {level}")

    def read_from_csv(
        self,
        edges_path: Union[str, Path],
        node_graph_mapping_path: Union[str, Path],
        graph_label_path: Optional[Union[str, Path]] = None,
        node_features_path: Optional[Union[str, Path]] = None,
        edge_features_path: Optional[Union[str, Path]] = None,
        graph_type: str = "networkx",
        reindex_nodes: bool = True,
        filter_largest_component: bool = True,
        node_sample_rate: float = 1.0,
        random_seed: int = 13,
    ) -> GraphCollection:
        """
        Read graph data from CSV files and return a graph collection.

        Args:
            edges_path: Path to edges CSV file (src_node_id, dest_node_id)
            node_graph_mapping_path: Path to node-graph mapping CSV file (node_id, graph_id)
            graph_label_path: Optional path to graph labels CSV file (graph_id, graph_label)
            node_features_path: Optional path to node features CSV file
            edge_features_path: Optional path to edge features CSV file
            graph_type: Backend to use ("networkx" or "igraph"). Defaults to "networkx"
            reindex_nodes: Whether to reindex nodes to start from 0 (default: True)
            filter_largest_component: Whether to keep only the largest connected
                                    component of each graph (default: True)
            node_sample_rate: Rate at which to sample nodes from each graph (default: 1.0).
                            Must be between 0 and 1.
            random_seed: Seed for node sampling when node_sample_rate < 1 (default: 13)

        Returns:
            GraphCollection: Collection of graphs loaded from CSV files
        """
        self.logger.info("Reading graph data from CSV files")
        self.logger.debug(f"Edges path: {edges_path}")
        self.logger.debug(f"Node-graph mapping path: {node_graph_mapping_path}")
        self.logger.debug(f"Reindex nodes: {reindex_nodes}")
        self.logger.debug(f"Filter largest component: {filter_largest_component}")
        self.logger.debug(f"Node sample rate: {node_sample_rate}")

        try:
            graph_collection = self.graph_io.read_from_csv(
                edges_path=edges_path,
                node_graph_mapping_path=node_graph_mapping_path,
                graph_label_path=graph_label_path,
                node_features_path=node_features_path,
                edge_features_path=edge_features_path,
                graph_type=graph_type,
                reindex_nodes=reindex_nodes,
                filter_largest_component=filter_largest_component,
                node_sample_rate=node_sample_rate,
                random_seed=random_seed,
            )
            self.logger.info("Successfully loaded graph collection")
            self.logger.debug(f"Loaded {len(graph_collection.graphs)} graphs")
            return graph_collection
        except Exception as e:
            self.logger.error(f"Failed to read CSV files: {str(e)}")
            raise

    def load_from_networkx(
        self,
        nx_graphs: List,
        graph_type: str = "networkx",
        reindex_nodes: bool = True,
        filter_largest_component: bool = True,
        node_sample_rate: float = 1.0,
        random_seed: int = 13,
    ) -> GraphCollection:
        """
        Create a GraphCollection from a list of NetworkX graphs.

        Args:
            nx_graphs (List): List of NetworkX graph objects
            graph_type (str): Backend to use ("networkx" or "igraph"). Defaults to "networkx"
            reindex_nodes (bool): Whether to reindex nodes to start from 0 (default: True)
            filter_largest_component (bool): Whether to keep only the largest connected
                                           component of each graph (default: True)
            node_sample_rate (float): Rate at which to sample nodes from each graph (default: 1.0).
                                    Must be between 0 and 1.
            random_seed: Seed for node sampling when node_sample_rate < 1 (default: 13)

        Returns:
            GraphCollection: Collection of graphs created from the NetworkX graphs
        """
        self.logger.info(f"Loading {len(nx_graphs)} NetworkX graphs")
        self.logger.debug(f"Graph type: {graph_type}")
        self.logger.debug(f"Reindex nodes: {reindex_nodes}")
        self.logger.debug(f"Filter largest component: {filter_largest_component}")
        self.logger.debug(f"Node sample rate: {node_sample_rate}")

        try:
            graph_collection = self.graph_io.load_from_networkx(
                nx_graphs=nx_graphs,
                graph_type=graph_type,
                reindex_nodes=reindex_nodes,
                filter_largest_component=filter_largest_component,
                node_sample_rate=node_sample_rate,
                random_seed=random_seed,
            )
            self.logger.info("Successfully loaded NetworkX graphs into collection")
            self.logger.debug(f"Loaded {len(graph_collection.graphs)} graphs")
            return graph_collection
        except Exception as e:
            self.logger.error(f"Failed to load NetworkX graphs: {str(e)}")
            raise

    def load_single_graph_from_dfs(
        self,
        edges_df: pd.DataFrame,
        nodes_df: Optional[pd.DataFrame] = None,
        graph_id: Union[int, str] = 0,
        graph_type: str = "networkx",
        reindex_nodes: bool = True,
        filter_largest_component: bool = True,
        node_sample_rate: float = 1.0,
        random_seed: int = 13,
    ) -> GraphCollection:
        """
        Load a single graph from DataFrames without a node-graph mapping.

        All nodes belong to one graph. The node set comes from nodes_df when
        provided, otherwise from the unique edge endpoints (isolated nodes
        therefore require nodes_df).

        Args:
            edges_df: Edge list with 'src_node_id' and 'dest_node_id' columns;
                extra columns are treated as edge features
            nodes_df: Optional node table with a unique 'node_id' column; extra
                columns are treated as node features
            graph_id: Identifier assigned to the single graph (default: 0)
            graph_type: Backend to use ("networkx" or "igraph"). Defaults to "networkx"
            reindex_nodes: Whether to reindex nodes to start from 0 (default: True)
            filter_largest_component: Whether to keep only the largest connected
                                    component of the graph (default: True)
            node_sample_rate: Rate at which to sample nodes (default: 1.0).
                            Must be between 0 and 1.
            random_seed: Seed for node sampling when node_sample_rate < 1 (default: 13)

        Returns:
            GraphCollection: Collection containing the single graph
        """
        self.logger.info("Loading single graph from DataFrames")
        self.logger.debug(f"Graph type: {graph_type}")
        self.logger.debug(f"Reindex nodes: {reindex_nodes}")
        self.logger.debug(f"Filter largest component: {filter_largest_component}")
        self.logger.debug(f"Node sample rate: {node_sample_rate}")

        try:
            graph_collection = self.graph_io.load_single_graph_from_dfs(
                edges_df=edges_df,
                nodes_df=nodes_df,
                graph_id=graph_id,
                graph_type=graph_type,
                reindex_nodes=reindex_nodes,
                filter_largest_component=filter_largest_component,
                node_sample_rate=node_sample_rate,
                random_seed=random_seed,
            )
            self.logger.info("Successfully loaded single graph into collection")
            self.logger.debug(f"Loaded {len(graph_collection.graphs)} graphs")
            return graph_collection
        except Exception as e:
            self.logger.error(f"Failed to load single graph: {str(e)}")
            raise

    def get_collection_info(self, graph_collection: GraphCollection) -> dict:
        """
        Get basic information about a graph collection.

        This method is deprecated. Use graph_collection.describe() instead.

        Args:
            graph_collection: The graph collection to get information about

        Returns:
            dict: Dictionary containing collection information
        """
        self.logger.warning("get_collection_info is deprecated. Use graph_collection.describe() instead.")
        info = graph_collection.describe()
        self.logger.debug(f"Collection info: {info}")
        return info

    def compute_node_features(
        self,
        graph_collection: GraphCollection,
        feature_list: List[str],
        feature_vector_length: int = 3,
        normalize_features: bool = True,
        show_progress: bool = True,
        n_jobs: int = 1,
        my_feature_methods: list = None,
        parallel_backend: Literal["loky", "threading"] = "loky",
        profile_features: bool = False,
        joblib_kwargs: Optional[dict[str, Any]] = None,
        feature_scope: Literal["local", "global"] = "local",
        node_embedding_params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Features:
        """
        Compute node features for all graphs in the collection.

        Args:
            graph_collection: Collection of graphs to compute features for
            feature_list: List of features to compute (e.g., ["page_rank", "degree_centrality"])
            feature_vector_length: Length of feature vector for each node (default: 3)
            normalize_features: Whether to normalize features across all nodes (default: True)
            show_progress: Whether to show progress bars during computation (default: True)
            n_jobs: Number of parallel jobs to use. Defaults to 1 for sequential execution.
            my_feature_methods: Optional list of custom feature method definitions
            parallel_backend: Joblib backend for parallel execution, either "loky" or "threading" (default: "loky")
            profile_features: Whether to log per graph-feature timing records at INFO level (default: False)
            joblib_kwargs: Optional advanced keyword arguments passed to joblib.Parallel for parallel execution
            feature_scope: Where features are computed (default: "local").
                "local" computes features within each graph of the collection —
                for an EgonetCollection that means within each egonet subgraph,
                so centralities are relative to the extracted bag.
                "global" (EgonetCollection only) computes features once on the
                source GraphCollection the egonets were built from — true
                full-graph values, with feature_vector_length hop aggregations
                over the real neighborhoods — then projects each source node's
                vector onto every egonet it is a member of. With
                normalize_features=True the normalization is fit on the source
                rows (one row per source node) before projection, so bag
                overlap cannot skew it; a k_hop=0 singleton bag carries the
                node's true full-graph features.
            node_embedding_params: Keyword arguments per structural node embedding named in
                feature_list ("struc2vec", "role2vec", "graphwave"), e.g. {"struc2vec": {"dim": 32}}.
                These embeddings are fit on whole graphs, so on an EgonetCollection they require
                feature_scope="global"; each becomes one feature group (selected as a block).

        Returns:
            Features: Container with computed feature data for all nodes
        """
        if feature_scope not in ("local", "global"):
            raise ValueError(f"feature_scope must be 'local' or 'global', got {feature_scope!r}")
        target_collection = graph_collection
        if feature_scope == "global":
            if not isinstance(graph_collection, EgonetCollection):
                raise ValueError(
                    "feature_scope='global' requires an EgonetCollection (features are computed on the "
                    "source graphs and projected onto egonet members); for a plain GraphCollection use "
                    "the default feature_scope='local'."
                )
            source = getattr(graph_collection, "source_graph_collection", None)
            if source is None:
                raise ValueError(
                    "This EgonetCollection has no source_graph_collection. Rebuild the egonets with "
                    "compute_k_hop_egonets / compute_random_walk_egonets / compute_leiden_egonets, or "
                    "set egonet_collection.source_graph_collection to the source GraphCollection."
                )
            target_collection = source

        from NEExT.node_embeddings import NODE_EMBEDDING_FEATURES

        requested_embeddings = [name for name in feature_list if name in NODE_EMBEDDING_FEATURES]
        if requested_embeddings and feature_scope == "local" and isinstance(graph_collection, EgonetCollection):
            raise ValueError(
                f"{requested_embeddings} are fit on whole graphs; on an EgonetCollection use feature_scope='global' so they "
                "are computed on the source graph and projected onto the egonet members."
            )

        self.logger.info(f"Computing node features: {feature_list} (scope: {feature_scope})")

        node_features = StructuralNodeFeatures(
            graph_collection=target_collection,
            feature_list=feature_list,
            feature_vector_length=feature_vector_length,
            normalize_features=normalize_features,
            show_progress=show_progress,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            profile_features=profile_features,
            joblib_kwargs=joblib_kwargs,
            node_embedding_params=node_embedding_params,
        )

        if my_feature_methods:
            for entry in my_feature_methods:
                node_features.register_metric(entry["feature_name"], entry["feature_function"])

        features = node_features.compute()
        if feature_scope == "global":
            features = graph_collection.project_source_features(features)
        self.logger.info(f"Computed features for {len(features.features_df)} nodes")

        return features

    def compute_graph_embeddings(
        self,
        graph_collection: GraphCollection,
        features: Features,
        embedding_algorithm: str,
        embedding_dimension: int,
        feature_columns: Optional[List[str]] = None,
        random_state: int = 42,
        memory_size: str = "4G",
        architecture: str = "GCN",
        hidden_dims: Optional[List[int]] = None,
        epochs: int = 100,
        learning_rate: float = 0.01,
        weight_decay: float = 5e-4,
        dropout: float = 0.0,
        pooling: str = "mean",
        early_stopping_patience: int = 10,
        metric: str = "euclidean",
        max_distribution_size: Optional[int] = None,
    ) -> Embeddings:
        """
        Compute graph embeddings based on node features.

        Args:
            graph_collection: Collection of graphs to compute embeddings for
            features: Features object containing node features
            embedding_algorithm: Algorithm to use for embedding computation. One of
                "approx_wasserstein", "wasserstein", "sinkhornvectorizer", or "gnn".
            embedding_dimension: Dimension of the output embeddings
            feature_columns: Specific feature columns to use (default: all)
            random_state: Random seed for reproducibility
            memory_size: Memory limit for algorithms that support it
            metric: Ground metric between node feature vectors for "wasserstein" and
                "sinkhornvectorizer" (default: "euclidean")
            max_distribution_size: Nodes kept per graph by "wasserstein" (exact LOT);
                None keeps every node (default: None)

        The remaining arguments apply only when embedding_algorithm == "gnn"
        (ignored otherwise):
            architecture: GNN architecture ("GCN", "GraphSAGE", or "GIN")
            hidden_dims: Hidden layer dimensions (default [64, 32])
            epochs: Training epochs
            learning_rate: Adam learning rate
            weight_decay: Adam weight decay
            dropout: Dropout rate between layers (0-1)
            pooling: Node-to-graph pooling ("mean", "sum", "max")
            early_stopping_patience: Epochs without val improvement before stopping

        Returns:
            Embeddings: Embeddings object containing computed embeddings
        """
        self.logger.info(f"Computing graph embeddings using {embedding_algorithm}")

        if embedding_algorithm == "gnn":
            gnn_embeddings = GNNEmbeddings(
                graph_collection=graph_collection,
                features=features,
                architecture=architecture,
                embedding_dimension=embedding_dimension,
                random_state=random_state,
                hidden_dims=hidden_dims,
                epochs=epochs,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                dropout=dropout,
                pooling=pooling,
                early_stopping_patience=early_stopping_patience,
            )
            embeddings = gnn_embeddings.compute()
        else:
            graph_embeddings = GraphEmbeddings(
                graph_collection=graph_collection,
                features=features,
                embedding_algorithm=embedding_algorithm,
                embedding_dimension=embedding_dimension,
                feature_columns=feature_columns,
                random_state=random_state,
                memory_size=memory_size,
                metric=metric,
                max_distribution_size=max_distribution_size,
            )
            embeddings = graph_embeddings.compute()

        self.logger.info(f"Computed embeddings for {len(embeddings.embeddings_df)} graphs")

        return embeddings

    def compute_ring_embeddings(
        self,
        egonet_collection: EgonetCollection,
        features: Features,
        max_ring: int,
        embedding_algorithm: str = "approx_wasserstein",
        embedding_dimension: Optional[int] = None,
        feature_columns: Optional[List[str]] = None,
        ring_weights: Optional[Dict[int, float]] = None,
        random_state: int = 42,
        memory_size: str = "4G",
        metric: str = "euclidean",
        max_distribution_size: Optional[int] = None,
    ) -> Embeddings:
        """
        Ring-by-ring egonet embeddings: one block per hop ring around the centre, concatenated.

        Ring 0 is the centre, ring r the members r hops from it in the parent graph; each ring of every
        egonet is embedded separately with ``embedding_algorithm`` and the blocks are placed side by side
        as [centre | ring 1 | ... | ring max_ring], followed by one ``ring<r>_size`` column per ring.
        Needs egonets from compute_k_hop_egonets or compute_random_walk_egonets. See
        ``NEExT.embeddings.ring_embeddings`` for the details and the importance-map helpers.

        Args:
            egonet_collection: Egonets carrying node_rings
            features: Member features (local or global scope)
            max_ring: Deepest ring embedded
            embedding_algorithm: "approx_wasserstein", "wasserstein" or "sinkhornvectorizer"
            embedding_dimension: Dimension per ring block (default and cap: number of feature columns)
            feature_columns: Feature columns to use (default: all)
            ring_weights: Optional fixed multiplier per ring
            random_state, memory_size, metric, max_distribution_size: Vectorizer settings

        Returns:
            Embeddings: one row per egonet
        """
        from NEExT.embeddings.ring_embeddings import compute_ring_embeddings

        self.logger.info(f"Computing ring embeddings (rings 0..{max_ring}, {embedding_algorithm})")
        return compute_ring_embeddings(
            egonet_collection,
            features,
            max_ring=max_ring,
            embedding_algorithm=embedding_algorithm,
            embedding_dimension=embedding_dimension,
            feature_columns=feature_columns,
            ring_weights=ring_weights,
            random_state=random_state,
            memory_size=memory_size,
            metric=metric,
            max_distribution_size=max_distribution_size,
        )

    def compute_embedding_similarity(
        self,
        embeddings: Embeddings,
        reference_graph_ids: List[Union[str, int]],
    ) -> pd.DataFrame:
        """
        Compute cosine similarity of every embedding row to the centroid of a reference set.

        Args:
            embeddings: Embeddings object containing computed embeddings
            reference_graph_ids: graph_id values whose rows form the reference set

        Returns:
            pd.DataFrame with columns graph_id, cosine_similarity (raw, [-1, 1]),
            and similarity ((cosine + 1) / 2, in [0, 1])
        """
        self.logger.info(f"Computing embedding similarity against {len(reference_graph_ids)} reference graph(s)")
        return compute_embedding_similarity(embeddings, reference_graph_ids)

    def train_ml_model(
        self,
        graph_collection: GraphCollection,
        embeddings: Embeddings,
        model_type: Literal["classifier", "regressor"],
        balance_dataset: bool = False,
        sample_size: int = 5,
        n_jobs: int = -1,
        parallel_backend: str = "process",
    ) -> Dict:
        """
        Train and evaluate a machine learning model using graph embeddings.

        Args:
            graph_collection: Collection of graphs with labels
            embeddings: Embeddings object containing graph embeddings
            model_type: Type of model to train ("classifier" or "regressor")
            balance_dataset: Whether to balance the dataset for classification (default: False)
            sample_size: Number of training/testing iterations (default: 5)
            n_jobs: Number of parallel jobs (-1 for all CPUs)
            parallel_backend: Parallelization backend ("process" or "thread")

        Returns:
            Dict: Dictionary containing model information and evaluation metrics
        """
        self.logger.info(f"Training {model_type} model on graph embeddings")

        from .ml_models import MLModels

        ml_models = MLModels(
            graph_collection=graph_collection,
            embeddings=embeddings,
            model_type=model_type,
            balance_dataset=balance_dataset,
            sample_size=sample_size,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
        )

        results = ml_models.compute()

        if model_type == "classifier":
            self.logger.info(f"Model trained with average accuracy: {np.mean(results['accuracy']):.4f}")
        else:
            self.logger.info(f"Model trained with average RMSE: {np.mean(results['rmse']):.4f}")

        return results

    def compute_k_hop_egonets(
        self,
        graph_collection: GraphCollection,
        k_hop: int = 1,
        egonet_feature_target: Optional[str] = None,
        skip_features: Optional[List[str]] = None,
        nodes_to_sample: Optional[Dict[int, List[int]]] = None,
        sample_fraction: float = 1.0,
        random_seed: int = 13,
    ) -> EgonetCollection:
        """
        Decompose graphs into k-hop egonets (per-node subgraphs).

        Args:
            graph_collection: Collection of graphs to decompose
            k_hop: Number of hops for neighborhood extraction (default: 1)
            egonet_feature_target: Node attribute to use as egonet label (default: None)
            skip_features: Node features to exclude from egonets (default: None)
            nodes_to_sample: Dict mapping graph_id to list of nodes to always include
            sample_fraction: Fraction of nodes to sample egonets for (default: 1.0)
            random_seed: Random seed for node sampling (default: 13)

        Returns:
            EgonetCollection: Collection of egonets
        """
        self.logger.info(f"Computing {k_hop}-hop egonets")

        egonet_collection = EgonetCollection(
            graph_type=graph_collection.graph_type,
            egonet_feature_target=egonet_feature_target,
            skip_features=skip_features or [],
        )
        egonet_collection.compute_k_hop_egonets(
            graph_collection=graph_collection,
            k_hop=k_hop,
            nodes_to_sample=nodes_to_sample,
            sample_fraction=sample_fraction,
            random_seed=random_seed,
        )

        self.logger.info(f"Created {len(egonet_collection.graphs)} egonets")
        return egonet_collection

    def compute_random_walk_egonets(
        self,
        graph_collection: GraphCollection,
        walk_length: int = 10,
        n_walks: int = 100,
        restart_prob: float = 0.15,
        min_visits: int = 3,
        max_egonet_size: Optional[int] = None,
        weight_by_visits: bool = True,
        egonet_feature_target: Optional[str] = None,
        skip_features: Optional[List[str]] = None,
        nodes_to_sample: Optional[Dict[int, List[int]]] = None,
        sample_fraction: float = 1.0,
        random_seed: int = 13,
        sampler: str = "random",
        weighting: str = "visits",
    ) -> EgonetCollection:
        """
        Decompose graphs into random-walk egonets (visited-node subgraphs).

        Runs one random walk with restart of n_walks * walk_length steps from
        each sampled center: each step jumps back to the center with
        probability restart_prob, otherwise moves to a random neighbor. Visited
        nodes form the egonet; normalized visit frequencies (an estimate of the
        center's personalized PageRank) become membership weights
        (Egonet.node_weights) consumed by graph embeddings as the bag's
        distribution mass. Neighborhoods conform to
        community structure and vary smoothly between adjacent centers.

        Args:
            graph_collection: Collection of graphs to decompose
            walk_length: Steps per walk segment; the walk takes
                n_walks * walk_length steps in total (default: 10)
            n_walks: Walk segments per center; only the product
                n_walks * walk_length matters (default: 100)
            restart_prob: Per-step probability of returning to the center;
                0.0 gives pure walks (default: 0.15)
            min_visits: Minimum visit events for membership; noise floor
                against the one-visit fringe (default: 3)
            max_egonet_size: Keep only the top-N most visited members
                (default: None)
            weight_by_visits: Attach normalized visit frequencies as
                node_weights (default: True)
            egonet_feature_target: Node attribute to use as egonet label (default: None)
            skip_features: Node features to exclude from egonets (default: None)
            nodes_to_sample: Dict mapping graph_id to list of nodes to always include
            sample_fraction: Fraction of nodes to sample egonets for (default: 1.0)
            random_seed: Random seed for node sampling and walks (default: 13)
            sampler: "random" (walk with restart), "scheduled" (fixed number of walks of each length, the
                restart coin replaced by its expectation) or "exact" (exact personalized PageRank, no sampling)
                (default: "random")
            weighting: "visits" or "degree_corrected" (visits divided by degree, then normalised)
                (default: "visits")

        Returns:
            EgonetCollection: Collection of egonets
        """
        self.logger.info(f"Computing random-walk egonets ({n_walks * walk_length} steps per center, restart={restart_prob})")

        egonet_collection = EgonetCollection(
            graph_type=graph_collection.graph_type,
            egonet_feature_target=egonet_feature_target,
            skip_features=skip_features or [],
        )
        egonet_collection.compute_random_walk_egonets(
            graph_collection=graph_collection,
            walk_length=walk_length,
            n_walks=n_walks,
            restart_prob=restart_prob,
            min_visits=min_visits,
            max_egonet_size=max_egonet_size,
            weight_by_visits=weight_by_visits,
            nodes_to_sample=nodes_to_sample,
            sample_fraction=sample_fraction,
            random_seed=random_seed,
            sampler=sampler,
            weighting=weighting,
        )

        self.logger.info(f"Created {len(egonet_collection.graphs)} egonets")
        return egonet_collection

    def compute_leiden_egonets(
        self,
        graph_collection: GraphCollection,
        egonet_feature_target: Optional[str] = None,
        skip_features: Optional[List[str]] = None,
        n_iterations: int = 10,
        resolution: float = 1.0,
        random_seed: int = 13,
    ) -> EgonetCollection:
        """
        Decompose graphs into community-based egonets using Leiden algorithm.

        Requires iGraph backend.

        Args:
            graph_collection: Collection of graphs to decompose
            egonet_feature_target: Node attribute to use as egonet label (default: None)
            skip_features: Node features to exclude from egonets (default: None)
            n_iterations: Number of Leiden iterations (default: 10)
            resolution: Resolution parameter for Leiden (default: 1.0)
            random_seed: Seed for Leiden (default: 13)

        Returns:
            EgonetCollection: Collection of egonets
        """
        self.logger.info("Computing Leiden community egonets")

        egonet_collection = EgonetCollection(
            graph_type=graph_collection.graph_type,
            egonet_feature_target=egonet_feature_target,
            skip_features=skip_features or [],
        )
        egonet_collection.compute_leiden_egonets(
            graph_collection=graph_collection,
            n_iterations=n_iterations,
            resolution=resolution,
            random_seed=random_seed,
        )

        self.logger.info(f"Created {len(egonet_collection.graphs)} egonets")
        return egonet_collection

    def compute_leiden_patches(
        self,
        graph_collection: GraphCollection,
        egonet_feature_target: Optional[str] = None,
        skip_features: Optional[List[str]] = None,
        resolution: float = 1.0,
        n_iterations: int = 10,
        min_patch_size: int = 5,
        expand_one_hop: bool = False,
        random_seed: int = 13,
        patch_label: Literal["majority", "centre", "purity", "distribution"] = "majority",
        purity_threshold: float = 0.8,
    ) -> EgonetCollection:
        """
        Tile each graph into patches: one subgraph per Leiden community.

        Requires iGraph backend. See ``EgonetCollection.compute_leiden_patches`` for the
        merge, expansion, centre and labelling rules.

        Args:
            graph_collection: Collection of graphs to tile
            egonet_feature_target: Node attribute from which patch labels are derived (default: None)
            skip_features: Node features to exclude from the patches (default: None)
            resolution: Leiden resolution; higher gives more, smaller patches (default: 1.0)
            n_iterations: Leiden iterations (default: 10)
            min_patch_size: Communities below this size are merged into a neighbour (default: 5)
            expand_one_hop: Add one-hop neighbours to every patch (default: False)
            random_seed: Seed for Leiden (default: 13)
            patch_label: "majority", "centre", "purity" or "distribution" (default: "majority")
            purity_threshold: Threshold for the "purity" scheme (default: 0.8)

        Returns:
            EgonetCollection: one Egonet per patch, with ``patch_memberships`` per source graph
        """
        self.logger.info("Computing Leiden patches")

        patch_collection = EgonetCollection(
            graph_type=graph_collection.graph_type,
            egonet_feature_target=egonet_feature_target,
            skip_features=skip_features or [],
        )
        patch_collection.compute_leiden_patches(
            graph_collection=graph_collection,
            resolution=resolution,
            n_iterations=n_iterations,
            min_patch_size=min_patch_size,
            expand_one_hop=expand_one_hop,
            random_seed=random_seed,
            patch_label=patch_label,
            purity_threshold=purity_threshold,
        )

        self.logger.info(f"Created {len(patch_collection.graphs)} patches")
        return patch_collection

    def compute_membership_patches(
        self,
        graph_collection: GraphCollection,
        memberships: Dict[int, List[int]],
        egonet_feature_target: Optional[str] = None,
        skip_features: Optional[List[str]] = None,
        expand_one_hop: bool = False,
        patch_label: Literal["majority", "centre", "purity", "distribution"] = "majority",
        purity_threshold: float = 0.8,
    ) -> EgonetCollection:
        """
        Tile each graph into patches from a given partition (for example METIS parts): one patch per class of
        ``memberships[graph_id]``, a list with each node's part. Requires iGraph backend. Patches are built as in
        ``compute_leiden_patches`` (centre, optional one-hop expansion, labels), without merging small parts.

        Returns:
            EgonetCollection: one Egonet per patch, with ``patch_memberships`` per source graph
        """
        patch_collection = EgonetCollection(
            graph_type=graph_collection.graph_type,
            egonet_feature_target=egonet_feature_target,
            skip_features=skip_features or [],
        )
        patch_collection.compute_membership_patches(
            graph_collection=graph_collection,
            memberships=memberships,
            expand_one_hop=expand_one_hop,
            patch_label=patch_label,
            purity_threshold=purity_threshold,
        )
        self.logger.info(f"Created {len(patch_collection.graphs)} patches")
        return patch_collection

    def compute_feature_importance(
        self,
        graph_collection: GraphCollection,
        features: Features,
        feature_importance_algorithm: str,
        embedding_algorithm: str = "approx_wasserstein",
        random_state: int = 42,
        n_iterations: int = 5,
        n_jobs: int = -1,
        parallel_backend: str = "process",
        holdout_size: Optional[float] = None,
        scoring: str = "accuracy",
        task: str = "auto",
    ) -> pd.DataFrame:
        """
        Compute feature importance for graph embeddings.

        Args:
            graph_collection: Collection of graphs to analyze
            features: Features object containing node features
            feature_importance_algorithm: Algorithm to use for importance analysis
                ("supervised_greedy", "supervised_fast", "unsupervised")
            embedding_algorithm: Algorithm to use for embedding computation
            random_state: Random seed for reproducibility
            n_iterations: Number of iterations for computing average performance
            holdout_size: Optional fraction of graphs held out before selection. Selection
                then uses only the remaining graphs, and the result gains a
                ``heldout_performance`` column scored on the held-out graphs.
            scoring: Classification metric for greedy selection and held-out scores,
                "accuracy" (default) or "f1_macro"
            task: "auto" (default), "classification" or "regression". Auto treats whole-number
                labels as classes, including the float labels of ego-nets; pass "regression"
                for whole-number targets such as counts

        Returns:
            pd.DataFrame: DataFrame containing feature importance results
        """
        self.logger.info(f"Computing feature importance using {feature_importance_algorithm}")

        feature_importance = FeatureImportance(
            graph_collection=graph_collection,
            features=features,
            algorithm=feature_importance_algorithm,
            embedding_algorithm=embedding_algorithm,
            random_state=random_state,
            n_iterations=n_iterations,
            n_jobs=n_jobs,
            parallel_backend=parallel_backend,
            holdout_size=holdout_size,
            scoring=scoring,
            task=task,
        )

        results_df = feature_importance.compute()
        self.logger.info("Feature importance analysis completed")

        return results_df

    def generate_synthetic_graphs(
        self,
        preset: Optional[str] = None,
        specs: Optional[List] = None,
        seed: int = 42,
        **kwargs,
    ) -> GraphCollection:
        """Generate synthetic graphs and return a GraphCollection.

        Can use either a named preset or custom GeneratorSpec list.

        Args:
            preset: Name of a preset experiment (e.g., "er_vs_ba", "multiclass_topology",
                "community_gradient", "scalability", "variable_size", "anomaly_detection").
            specs: List of (GeneratorSpec, count) tuples for custom generation.
            seed: Random seed for reproducibility.
            **kwargs: Additional arguments passed to the preset function.

        Returns:
            GraphCollection ready for feature computation and embedding.
        """
        from NEExT.generators import GraphGenerator, SyntheticPresets

        self.logger.info("Generating synthetic graphs")

        if preset is not None:
            presets = SyntheticPresets(seed=seed)
            preset_methods = {
                "er_vs_ba": presets.binary_classification_er_vs_ba,
                "multiclass_topology": presets.multiclass_topology,
                "community_gradient": presets.community_strength_gradient,
                "scalability": presets.scalability_test,
                "variable_size": presets.variable_size_classification,
                "anomaly_detection": presets.egonet_anomaly_detection,
            }
            if preset not in preset_methods:
                raise ValueError(f"Unknown preset '{preset}'. Available: {list(preset_methods.keys())}")
            graphs = preset_methods[preset](**kwargs)
        elif specs is not None:
            gen = GraphGenerator(seed=seed)
            graphs = gen.generate_collection(specs, shuffle=kwargs.get("shuffle", True))
        else:
            raise ValueError("Either 'preset' or 'specs' must be provided")

        self.logger.info(f"Generated {len(graphs)} synthetic graphs")
        return self.load_from_networkx(graphs)
