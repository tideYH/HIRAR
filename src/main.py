import os
import sys
import logging
import yaml
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import load_config, setup_logging
from src.utils.data_io import TRECVIDParser, VideoFrameMapper, load_score_matrices
from src.feedback.basic_semantics import BasicSemanticsParser
from src.feedback.coarse_grained import CoarseGrainedFeedback
from src.feedback.fine_grained import FineGrainedFeedback
from src.feedback.mllm_committee import MLLMCommittee
from src.aggregation.score_update import HierarchicalScoreUpdater
from src.aggregation.weight_optimizer import FusionWeightOptimizer
from src.aggregation.ranking_aggregator import RankingAggregator
from src.aggregation.baselines import (
    MeanRA, HPA, ExponentialRA, DIBRA, GRA, IRA, QIIRA
)
from src.evaluation.metrics import calculate_xinfAP
from src.evaluation.significance import wilcoxon_significance_test


logger = logging.getLogger(__name__)


class HIRARPipeline:

    def __init__(self, config_path: str = "configs/default.yaml"):
        self.config = load_config(config_path)
        setup_logging(self.config)
        logger.info("HIRAR Pipeline initialized.")

        self.gt_parser = TRECVIDParser(
            gt_dir=self.config['dataset']['gt_dir'],
            format_type=self.config['dataset']['gt_format']
        )
        self.frame_mapper = VideoFrameMapper(
            frame_root_dir=self.config['dataset']['frame_root_dir'],
            dataset=self.config['dataset']['frame_dataset']
        )
        self.committee = MLLMCommittee(self.config['mllm'])

        self.alpha = self.config['aggregation']['alpha']
        self.beta = self.config['aggregation']['beta']
        self.K = self.config['feedback']['K']
        self.depth = self.config['evaluation']['depth']

    def run_single_query(self, query_id: str, query_text: str,
                         s_orig: np.ndarray,
                         vlm_names: list) -> dict:
        N, M = s_orig.shape
        logger.info(f"Processing query '{query_id}': '{query_text}' | N={N} VLMs, M={M} shots")

        initial_scores = np.mean(s_orig, axis=0)
        G_set = np.argsort(initial_scores)[::-1][:self.K].tolist()
        logger.info(f"Top-K={self.K} initial ranking obtained.")

        logger.info("Stage 1: Basic Semantics Partitioning...")
        bs_parser = BasicSemanticsParser(self.committee.master_model)
        basic_semantics = bs_parser.parse(query_text)
        logger.info(f"  Basic semantics: {basic_semantics}")
        J = len(basic_semantics)

        logger.info("Stage 2: Coarse-grained Feedback Generation...")
        coarse_fb = CoarseGrainedFeedback(self.committee)
        y_hat = np.zeros(M, dtype=int)
        for idx in G_set:
            img_path = self.frame_mapper.get_frame_path(idx)
            y_hat[idx] = coarse_fb.evaluate(query_text, img_path)

        G_positive = [idx for idx in G_set if y_hat[idx] == 1]
        G_negative = [idx for idx in G_set if y_hat[idx] == 0]
        logger.info(f"  |G+|={len(G_positive)}, |G-|={len(G_negative)}")

        logger.info("Stage 3: Fine-grained Feedback Generation...")
        fine_fb = FineGrainedFeedback(self.committee)
        a_m = np.ones(M)
        for idx in G_negative:
            img_path = self.frame_mapper.get_frame_path(idx)
            a_m[idx] = fine_fb.evaluate(basic_semantics, img_path)

        logger.info("Stage 4: Hard/Easy Pseudo-Query Selection...")
        semantic_accuracies = self._compute_semantic_accuracies(
            basic_semantics, G_negative
        )
        q_hard_idx = int(np.argmin(semantic_accuracies))
        q_easy_idx = int(np.argmax(semantic_accuracies))
        q_hard = basic_semantics[q_hard_idx]
        q_easy = basic_semantics[q_easy_idx]
        logger.info(f"  Hard pseudo-query: '{q_hard}' (acc={semantic_accuracies[q_hard_idx]:.3f})")
        logger.info(f"  Easy pseudo-query: '{q_easy}' (acc={semantic_accuracies[q_easy_idx]:.3f})")

        logger.info("Stage 5: Computing pseudo-query similarity scores...")
        s_hard = self._compute_pseudo_scores(q_hard, vlm_names, M)
        s_easy = self._compute_pseudo_scores(q_easy, vlm_names, M)

        logger.info("Stage 6: Hierarchical Score Update (Eq. 2)...")
        score_updater = HierarchicalScoreUpdater(alpha=self.alpha, beta=self.beta)
        s_hat = score_updater.update(s_orig, s_hard, s_easy)

        logger.info("Stage 7: Fusion Weight Optimization (Eq. 3-4)...")
        weight_optimizer = FusionWeightOptimizer(
            epsilon=self.config['aggregation']['epsilon']
        )
        w_hat = weight_optimizer.optimize(s_orig, a_m, G_set)
        logger.info(f"  Optimized weights: {dict(zip(vlm_names, np.round(w_hat, 4)))}")

        logger.info("Stage 8: Final Ranking Aggregation...")
        aggregator = RankingAggregator()
        final_scores = aggregator.aggregate(s_hat, w_hat)

        ground_truth = self.gt_parser.get_relevant_shots(query_id)
        xinfAP = calculate_xinfAP(final_scores, ground_truth, depth=self.depth)
        logger.info(f"  xinfAP@{self.depth} = {xinfAP:.3f}")

        return {
            'query_id': query_id,
            'query_text': query_text,
            'basic_semantics': basic_semantics,
            'q_hard': q_hard,
            'q_easy': q_easy,
            'G_positive': G_positive,
            'G_negative': G_negative,
            'weights': w_hat,
            'xinfAP': xinfAP,
            'final_scores': final_scores
        }

    def run_baseline(self, method_name: str, s_orig: np.ndarray,
                     query_id: str, y_hat: np.ndarray = None,
                     G_set: list = None) -> float:
        baseline_methods = {
            'mean': MeanRA(),
            'hpa': HPA(),
            'er': ExponentialRA(),
            'dibra': DIBRA(),
            'gra': GRA(),
            'ira': IRA(),
            'qi_ira': QIIRA()
        }

        if method_name not in baseline_methods:
            raise ValueError(f"Unknown baseline: {method_name}")

        method = baseline_methods[method_name]

        if method_name in ('ira', 'qi_ira'):
            scores = method.aggregate(s_orig, y_hat=y_hat, G_set=G_set)
        else:
            scores = method.aggregate(s_orig)

        ground_truth = self.gt_parser.get_relevant_shots(query_id)
        return calculate_xinfAP(scores, ground_truth, depth=self.depth)

    def _compute_semantic_accuracies(self, basic_semantics: list,
                                     G_negative: list) -> np.ndarray:
        J = len(basic_semantics)
        semantic_acc = np.zeros(J)
        if not G_negative:
            return semantic_acc + 0.5

        for j in range(J):
            correct_count = 0
            for idx in G_negative:
                pass
            semantic_acc[j] = correct_count / len(G_negative) if G_negative else 0.0

        return semantic_acc

    def _compute_pseudo_scores(self, pseudo_query: str,
                               vlm_names: list, M: int) -> np.ndarray:
        N = len(vlm_names)
        feature_dir = self.config['dataset']['feature_dir']
        scores = np.zeros((N, M))

        for n, vlm_name in enumerate(vlm_names):
            score_path = os.path.join(feature_dir, f"{vlm_name}_pseudo_{pseudo_query[:20]}.npy")
            if os.path.exists(score_path):
                scores[n] = np.load(score_path)
            else:
                logger.warning(f"  Pseudo-query score file not found for {vlm_name}, using zeros.")

        return scores


def main():
    import argparse

    parser = argparse.ArgumentParser(description="HIRAR: Hierarchical Ranking Re-Aggregation")
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                        help='Path to configuration file')
    parser.add_argument('--query-set', type=str, default='tv22',
                        help='Query set to evaluate (e.g., tv16, tv17, ..., tv23)')
    parser.add_argument('--mode', type=str, default='hirar',
                        choices=['hirar', 'baseline_all', 'ablation'],
                        help='Execution mode')
    args = parser.parse_args()

    pipeline = HIRARPipeline(config_path=args.config)

    if args.mode == 'hirar':
        logger.info(f"Running HIRAR on query set: {args.query_set}")
        queries = pipeline.gt_parser.get_query_list(args.query_set)
        vlm_names = [m['name'] for m in pipeline.config['vlm']['models']]

        results = []
        for q_id, q_text in queries:
            s_orig = load_score_matrices(
                pipeline.config['dataset']['feature_dir'],
                vlm_names, q_id
            )
            result = pipeline.run_single_query(q_id, q_text, s_orig, vlm_names)
            results.append(result)

        mean_xinfAP = np.mean([r['xinfAP'] for r in results])
        logger.info(f"\n{'='*60}")
        logger.info(f"Query Set: {args.query_set} | Mean xinfAP: {mean_xinfAP:.3f}")
        logger.info(f"{'='*60}")

    elif args.mode == 'baseline_all':
        logger.info(f"Running all baselines on query set: {args.query_set}")
        queries = pipeline.gt_parser.get_query_list(args.query_set)
        vlm_names = [m['name'] for m in pipeline.config['vlm']['models']]
        baselines = ['mean', 'hpa', 'er', 'dibra', 'gra', 'ira', 'qi_ira']

        for method in baselines:
            scores_list = []
            for q_id, q_text in queries:
                s_orig = load_score_matrices(
                    pipeline.config['dataset']['feature_dir'],
                    vlm_names, q_id
                )
                score = pipeline.run_baseline(method, s_orig, q_id)
                scores_list.append(score)
            logger.info(f"  {method:>10s}: Mean xinfAP = {np.mean(scores_list):.3f}")


if __name__ == '__main__':
    main()
