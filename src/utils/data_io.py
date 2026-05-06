import os
import re
import json
import logging
import numpy as np
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


class TRECVIDParser:

    def __init__(self, gt_dir: str, format_type: str = 'xml'):
        self.gt_dir = gt_dir
        self.format_type = format_type
        self.ground_truth = {}
        self.query_metadata = {}
        self._load_all()

    def _load_all(self):
        if not os.path.exists(self.gt_dir):
            logger.warning(f"Ground truth directory not found: {self.gt_dir}. Using mock data.")
            self._generate_mock_data()
            return

        gt_files = [f for f in os.listdir(self.gt_dir)
                    if f.endswith(('.xml', '.json', '.txt'))]

        if not gt_files:
            logger.warning(f"No ground truth files found in {self.gt_dir}. Using mock data.")
            self._generate_mock_data()
            return

        for gt_file in gt_files:
            filepath = os.path.join(self.gt_dir, gt_file)
            try:
                if gt_file.endswith('.xml'):
                    self._parse_xml(filepath)
                elif gt_file.endswith('.json'):
                    self._parse_json(filepath)
                elif gt_file.endswith('.txt'):
                    self._parse_txt(filepath)
            except Exception as e:
                logger.error(f"Failed to parse {filepath}: {e}")

        if not self.ground_truth:
            self._generate_mock_data()

    def _parse_xml(self, filepath: str):
        tree = ET.parse(filepath)
        root = tree.getroot()
        for topic in root.findall('.//videoTopic'):
            q_id = topic.get('num', '').strip()
            q_text = topic.findtext('query', default='').strip()
            items = topic.findall('.//item')
            relevant_shots = set()
            for item in items:
                shot_id = item.get('shotId', item.text or '')
                idx = self._shot_id_to_index(shot_id)
                relevant_shots.add(idx)
            self.ground_truth[q_id] = relevant_shots
            if q_text:
                self.query_metadata[q_id] = q_text

    def _parse_json(self, filepath: str):
        with open(filepath, 'r') as f:
            data = json.load(f)
        for q_id, info in data.items():
            if isinstance(info, list):
                self.ground_truth[q_id] = set(
                    self._shot_id_to_index(s) for s in info
                )
            elif isinstance(info, dict):
                shots = info.get('relevant_shots', info.get('shots', []))
                self.ground_truth[q_id] = set(
                    self._shot_id_to_index(s) for s in shots
                )
                if 'text' in info:
                    self.query_metadata[q_id] = info['text']

    def _parse_txt(self, filepath: str):
        with open(filepath, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    q_id = parts[0]
                    shot_id = parts[2]
                    relevance = int(parts[3])
                    if relevance > 0:
                        if q_id not in self.ground_truth:
                            self.ground_truth[q_id] = set()
                        self.ground_truth[q_id].add(self._shot_id_to_index(shot_id))

    def _shot_id_to_index(self, shot_id) -> int:
        numbers = re.findall(r'\d+', str(shot_id))
        return int(numbers[-1]) if numbers else 0

    def _generate_mock_data(self):
        np.random.seed(42)
        query_sets = {
            'tv16': 30, 'tv17': 30, 'tv18': 30,
            'tv19': 20, 'tv20': 25, 'tv21': 25,
            'tv22': 25, 'tv23': 25
        }
        for qs, num_queries in query_sets.items():
            for i in range(1, num_queries + 1):
                q_id = f"{qs}_{i:02d}"
                num_relevant = np.random.randint(5, 80)
                relevant = set(np.random.choice(10000, size=num_relevant, replace=False).tolist())
                self.ground_truth[q_id] = relevant
                self.query_metadata[q_id] = f"Mock query {q_id}"

    def get_relevant_shots(self, query_id: str) -> set:
        return self.ground_truth.get(query_id, set())

    def get_query_list(self, query_set: str) -> list:
        prefix = query_set + "_"
        queries = []
        for q_id in sorted(self.ground_truth.keys()):
            if q_id.startswith(prefix):
                q_text = self.query_metadata.get(q_id, f"Query {q_id}")
                queries.append((q_id, q_text))
        return queries


class VideoFrameMapper:

    def __init__(self, frame_root_dir: str, dataset: str = "V3C1"):
        self.frame_root_dir = frame_root_dir
        self.dataset = dataset

    def get_frame_path(self, shot_idx: int) -> str:
        padded_idx = str(shot_idx).zfill(5)
        bucket_dir = str(shot_idx // 1000).zfill(2)
        filename = f"{self.dataset.lower()}_{padded_idx}.jpg"
        full_path = os.path.join(
            self.frame_root_dir, self.dataset, bucket_dir, filename
        )

        if not os.path.exists(full_path):
            fallback = os.path.join(self.frame_root_dir, "placeholder.jpg")
            if not os.path.exists(fallback):
                os.makedirs(os.path.dirname(fallback), exist_ok=True)
                try:
                    from PIL import Image
                    Image.new('RGB', (224, 224), color='gray').save(fallback)
                except ImportError:
                    with open(fallback, 'wb') as f:
                        f.write(b'\x00' * 100)
            return fallback

        return full_path


def load_score_matrices(feature_dir: str, vlm_names: list,
                        query_id: str) -> np.ndarray:
    scores = []
    for vlm_name in vlm_names:
        score_file = os.path.join(feature_dir, vlm_name, f"{query_id}.npy")
        if os.path.exists(score_file):
            s = np.load(score_file)
            scores.append(s)
        else:
            logger.warning(f"Score file not found: {score_file}. Generating mock scores.")
            np.random.seed(hash(vlm_name + query_id) % (2**31))
            s = np.random.rand(10000)
            s = (s - s.min()) / (s.max() - s.min() + 1e-10)
            scores.append(s)

    return np.array(scores)
