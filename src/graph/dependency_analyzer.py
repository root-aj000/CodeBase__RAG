"""
Dependency analyzer for advanced graph operations.
Provides higher-level analysis on top of GraphStore.
"""

import logging
from typing import List, Dict, Any, Set, Tuple, Optional
from collections import defaultdict

from ..storage.graph_store import GraphStore
from ..config import get_config

logger = logging.getLogger(__name__)


class DependencyAnalyzer:
    """
    High-level dependency analysis.
    
    Features:
    - Find affected files for a change
    - Detect circular dependencies
    - Identify module clusters
    - Suggest refactoring opportunities
    """
    
    def __init__(self, graph_store: GraphStore = None, config=None):
        """Initialize the analyzer."""
        self.config = config or get_config()
        self.graph_store = graph_store or GraphStore(config=self.config)
    
    def analyze_impact(self, file_paths: List[str], depth: int = 3) -> Dict[str, Any]:
        """
        Analyze the impact of changing specified files.
        
        Args:
            file_paths: Files being changed
            depth: How deep to trace dependencies
            
        Returns:
            Impact analysis with affected files and risk assessment
        """
        if not self.graph_store._initialized:
            self.graph_store.initialize()
        
        directly_affected = set()
        indirectly_affected = set()
        all_affected = set()
        
        for fp in file_paths:
            fp = fp.replace("\\", "/")
            
            # Get all dependents (files that import this file)
            dependents = self.graph_store.get_dependents(fp, depth=depth)
            
            for dep in dependents:
                source = dep["source"]
                if dep["depth"] == 1:
                    directly_affected.add(source)
                else:
                    indirectly_affected.add(source)
                all_affected.add(source)
        
        # Calculate risk score
        risk_score = self._calculate_risk_score(file_paths, all_affected)
        
        return {
            "changed_files": file_paths,
            "directly_affected": sorted(list(directly_affected)),
            "indirectly_affected": sorted(list(indirectly_affected)),
            "total_affected": len(all_affected),
            "risk_score": risk_score,
            "risk_level": self._risk_level(risk_score),
            "recommendations": self._generate_recommendations(file_paths, all_affected),
        }
    
    def _calculate_risk_score(self, changed: List[str], affected: Set[str]) -> float:
        """Calculate risk score based on impact."""
        if not affected:
            return 0.0
        
        # Base risk from number of affected files
        base_risk = min(len(affected) / 10, 1.0) * 0.5
        
        # Additional risk from hub files
        hub_risk = 0.0
        for fp in changed:
            importance = self.graph_store.get_file_importance(fp)
            if importance.get("is_hub"):
                hub_risk += 0.2
        
        return min(base_risk + hub_risk, 1.0)
    
    def _risk_level(self, score: float) -> str:
        """Convert risk score to level."""
        if score < 0.2:
            return "LOW"
        elif score < 0.5:
            return "MEDIUM"
        elif score < 0.8:
            return "HIGH"
        else:
            return "CRITICAL"
    
    def _generate_recommendations(
        self, 
        changed: List[str], 
        affected: Set[str]
    ) -> List[str]:
        """Generate recommendations for the change."""
        recommendations = []
        
        if len(affected) > 10:
            recommendations.append(
                "Consider breaking the change into smaller, incremental updates"
            )
        
        for fp in changed:
            importance = self.graph_store.get_file_importance(fp)
            if importance.get("is_hub"):
                recommendations.append(
                    f"File '{fp}' is a hub - test changes thoroughly"
                )
        
        if not recommendations:
            recommendations.append("Change appears low-risk")
        
        return recommendations
    
    def find_circular_dependencies(self) -> List[List[str]]:
        """
        Find circular dependencies in the codebase.
        
        Returns:
            List of cycles, each cycle is a list of file paths
        """
        if not self.graph_store._initialized:
            self.graph_store.initialize()
        
        import networkx as nx
        
        try:
            cycles = list(nx.simple_cycles(self.graph_store.file_graph))
            return cycles
        except Exception as e:
            logger.error(f"Error finding cycles: {e}")
            return []
    
    def find_module_clusters(self) -> List[Set[str]]:
        """
        Find clusters of tightly coupled files.
        
        Returns:
            List of file sets that form clusters
        """
        if not self.graph_store._initialized:
            self.graph_store.initialize()
        
        import networkx as nx
        
        # Convert to undirected for community detection
        undirected = self.graph_store.file_graph.to_undirected()
        
        # Find connected components
        components = list(nx.connected_components(undirected))
        
        # Filter out single-file "clusters"
        clusters = [c for c in components if len(c) > 1]
        
        return clusters
    
    def suggest_module_boundaries(self) -> List[Dict[str, Any]]:
        """
        Suggest potential module boundaries for refactoring.
        
        Returns:
            List of suggestions with affected files
        """
        clusters = self.find_module_clusters()
        
        suggestions = []
        for cluster in clusters:
            # Find common prefix
            paths = list(cluster)
            if not paths:
                continue
            
            # Get common directory
            parts = [p.split("/") for p in paths]
            common = []
            for i in range(min(len(p) for p in parts)):
                if len(set(p[i] for p in parts)) == 1:
                    common.append(parts[0][i])
                else:
                    break
            
            common_path = "/".join(common) if common else "root"
            
            suggestions.append({
                "module_path": common_path,
                "files": paths,
                "file_count": len(paths),
            })
        
        return sorted(suggestions, key=lambda x: x["file_count"], reverse=True)
    
    def get_architecture_summary(self) -> Dict[str, Any]:
        """
        Get a high-level architecture summary.
        
        Returns:
            Dictionary with architecture insights
        """
        if not self.graph_store._initialized:
            self.graph_store.initialize()
        
        stats = self.graph_store.get_stats()
        entry_points = self.graph_store.find_entry_points()
        core_modules = self.graph_store.find_core_modules(10)
        clusters = self.find_module_clusters()
        cycles = self.find_circular_dependencies()
        
        return {
            "total_files": stats.get("total_files", 0),
            "total_dependencies": stats.get("total_edges", 0),
            "entry_points": entry_points[:5],
            "core_modules": [{"path": m[0], "imports": m[1]} for m in core_modules[:5]],
            "module_clusters": len(clusters),
            "circular_dependencies": len(cycles),
            "health_score": self._calculate_health_score(
                stats, len(clusters), len(cycles)
            ),
        }
    
    def _calculate_health_score(
        self, 
        stats: Dict, 
        cluster_count: int, 
        cycle_count: int
    ) -> float:
        """Calculate overall codebase health score."""
        total_files = stats.get("total_files", 1)
        total_edges = stats.get("total_edges", 0)
        
        # Penalize for cycles
        cycle_penalty = cycle_count * 0.1
        
        # Check for reasonable dependency ratio
        dep_ratio = total_edges / max(total_files, 1)
        dep_penalty = max(0, (dep_ratio - 5) * 0.1)  # Penalty if avg deps > 5
        
        base_score = 1.0
        score = max(0, base_score - cycle_penalty - dep_penalty)
        
        return round(score, 2)
