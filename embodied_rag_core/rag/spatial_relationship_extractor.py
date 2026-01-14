import asyncio
import re
import traceback
from typing import List, Dict, Any

import networkx as nx
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm

from .config import Config


class SpatialRelationshipExtractor:
    """Extracts spatial relationships and builds hierarchical clusters."""

    def __init__(self, llm_interface):
        self.llm = llm_interface
        self.cluster_distance_threshold = Config.SPATIAL["cluster_distance_threshold"]
        self.spatial_threshold = Config.SPATIAL["spatial_threshold"]
        self.vertical_threshold = Config.SPATIAL["vertical_threshold"]
        self.cardinal_directions = Config.CARDINAL_DIRECTIONS

    def _get_leaf_positions(self, members, G=None, visited=None):
        if visited is None:
            visited = set()

        positions = []
        member_groups = {}
        for member in members:
            if isinstance(member, dict):
                member_id = member.get("id")
                if member_id:
                    base_name = re.sub(r"\d+$", "", member_id)
                    member_groups.setdefault(base_name, []).append(member)

        for _, group in member_groups.items():
            for member in group:
                member_id = member.get("id")
                member_type = member.get("type")

                if member_id is None or member_id in visited:
                    continue

                visited.add(member_id)

                if member_type == "cluster":
                    if G and member_id in G:
                        neighbors = list(G.neighbors(member_id))
                        for neighbor in neighbors:
                            if neighbor not in visited:
                                node_data = G.nodes[neighbor]
                                child_positions = self._get_leaf_positions([{"id": neighbor, **node_data}], G, visited)
                                positions.extend(child_positions)
                else:
                    pos = self._get_position(member)
                    if not np.all(pos == 0):
                        positions.append(pos)
        return positions

    async def extract_relationships(self, objects: List[Dict[str, Any]]):
        G = nx.Graph()
        filtered_objects = [
            obj for obj in objects if not (isinstance(obj.get("id", ""), str) and "drone" in obj.get("id", "").lower())
        ]

        valid_positions = []
        valid_objects = []
        object_groups = {}
        for obj in filtered_objects:
            pos = self._get_position(obj)
            if not np.all(pos == 0):
                base_name = re.sub(r"\d+$", "", obj["id"])
                object_groups.setdefault(base_name, []).append(obj)
                valid_positions.append(pos)
                valid_objects.append(obj)
                G.add_node(obj["id"], **obj, level=0)

        if len(valid_positions) < 2:
            return G

        positions_array = np.array(valid_positions)
        current_nodes = valid_objects.copy()
        current_level = 0
        base_threshold = self.cluster_distance_threshold
        max_level = 5

        while len(current_nodes) > 1 and current_level < max_level:
            level = current_level + 1
            current_positions = []
            current_ids = []
            position_map = {}

            for node in current_nodes:
                pos = self._get_position(node)
                if not np.all(pos == 0):
                    current_positions.append(pos)
                    current_ids.append(node["id"])
                    position_map[node["id"]] = pos

            positions_array = np.array(current_positions)
            level_threshold = self.cluster_distance_threshold * (1 + (level * 1.0))

            try:
                clustering = AgglomerativeClustering(
                    n_clusters=None, distance_threshold=level_threshold, metric="euclidean", linkage="complete"
                )

                labels = clustering.fit_predict(positions_array)
                clusters = {}
                single_nodes = []

                for idx, label in enumerate(labels):
                    clusters.setdefault(label, []).append(current_ids[idx])

                final_clusters = {}
                for label, members in clusters.items():
                    if len(members) == 1:
                        single_nodes.extend(members)
                    else:
                        final_clusters[label] = members

                if single_nodes:
                    for node_id in single_nodes:
                        node_pos = position_map[node_id]
                        min_dist = float("inf")
                        best_cluster = None

                        for label, members in final_clusters.items():
                            cluster_positions = [position_map[m] for m in members]
                            avg_pos = np.mean(cluster_positions, axis=0)
                            dist = np.linalg.norm(node_pos - avg_pos)

                            if dist < min_dist:
                                min_dist = dist
                                best_cluster = label

                        if best_cluster is not None and min_dist <= level_threshold:
                            final_clusters[best_cluster].append(node_id)
                        else:
                            new_label = max(final_clusters.keys()) + 1 if final_clusters else 0
                            final_clusters[new_label] = [node_id]

                new_nodes = []
                cluster_info = []

                for label, members in final_clusters.items():
                    member_objects = []
                    for member_id in members:
                        if G.has_node(member_id):
                            node_data = G.nodes[member_id]
                            member_objects.append({"id": member_id, **node_data})

                    leaf_positions = self._get_leaf_positions(member_objects, G)

                    if leaf_positions:
                        center = np.mean(leaf_positions, axis=0)
                        center_dict = {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])}
                        temp_name = f"area_{level}_cluster_{label}"

                        G.add_node(temp_name, type="cluster", level=level, position=center_dict)

                        for member_id in members:
                            G.add_edge(member_id, temp_name, relationship="part_of")

                        new_nodes.append({"id": temp_name, "type": "cluster", "level": level, "position": center_dict})
                        cluster_info.append({"node_name": temp_name, "member_data": member_objects})

                if level == 1:
                    await self._add_positional_relationships(G, 0, self.spatial_threshold)

                if new_nodes:
                    await self._add_positional_relationships(G, level, self.spatial_threshold)

                    if cluster_info:
                        summary_tasks = [self.llm.generate_community_summary(info["member_data"]) for info in cluster_info]
                        area_infos = await asyncio.gather(*summary_tasks)
                        for info, area_info in zip(cluster_info, area_infos):
                            G.nodes[info["node_name"]].update({"name": area_info["name"], "summary": area_info["summary"]})

                if len(new_nodes) == 0:
                    break

                current_nodes = new_nodes
                current_level = level
            except Exception:
                traceback.print_exc()
                break

        return G

    def _get_position(self, obj):
        try:
            if isinstance(obj, dict):
                pos = obj.get("position")
                if pos is None:
                    return np.array([0, 0, 0])

                if isinstance(pos, dict) and all(k in pos for k in ["x", "y", "z"]):
                    return np.array([pos["x"], pos["y"], pos["z"]])

                if isinstance(pos, str):
                    try:
                        pos = eval(pos.replace("[", "").replace("]", ""))
                    except Exception:
                        return np.array([0, 0, 0])

                if isinstance(pos, (list, tuple)) and len(pos) == 3:
                    return np.array(pos)
                return np.array([0, 0, 0])
            return np.array([0, 0, 0])
        except Exception:
            return np.array([0, 0, 0])

    def _get_cardinal_direction(self, pos1, pos2):
        dx = pos2[0] - pos1[0]
        dy = pos2[1] - pos1[1]
        dz = pos2[2] - pos1[2]

        angle = np.arctan2(dy, dx)
        angle_deg = np.degrees(angle)

        if -45 <= angle_deg <= 45:
            horizontal = "east"
        elif 45 < angle_deg <= 135:
            horizontal = "north"
        elif -135 <= angle_deg < -45:
            horizontal = "south"
        else:
            horizontal = "west"

        vertical = ""
        if abs(dz) > self.vertical_threshold:
            vertical = "above" if dz > 0 else "below"

        distance = np.sqrt(dx**2 + dy**2 + dz**2)
        return horizontal, vertical, distance

    async def _add_positional_relationships(self, G, current_level, level_threshold):
        level_nodes = []
        for node, data in G.nodes(data=True):
            if data.get("level") == current_level:
                level_nodes.append((node, data))

        for i, (node1, data1) in enumerate(level_nodes):
            pos1 = self._get_position(data1)
            if np.all(pos1 == 0):
                continue

            for node2, data2 in level_nodes[i + 1 :]:
                if node1 != node2:
                    pos2 = self._get_position(data2)
                    if np.all(pos2 == 0):
                        continue

                    distance = np.linalg.norm(pos1 - pos2)

                    if distance <= Config.SPATIAL["spatial_threshold"]:
                        horizontal, vertical, _ = self._get_cardinal_direction(pos1, pos2)

                        relationship = horizontal
                        if vertical:
                            relationship += f"_{vertical}"

                        if not G.has_edge(node1, node2):
                            G.add_edge(
                                node1,
                                node2,
                                relationship=relationship,
                                type="spatial",
                                cardinal_direction=relationship,
                                distance=float(distance),
                            )
