"""
Logging and metrics tracking for federated learning.
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
import threading
from collections import defaultdict


@dataclass
class TrainingMetrics:
    """Training metrics data structure."""
    round_number: int
    client_id: Optional[int] = None
    accuracy: float = 0.0
    loss: float = 0.0
    samples_trained: int = 0
    training_time: float = 0.0
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class MetricsTracker:
    """Tracks and stores training metrics."""
    
    def __init__(self, log_dir: str = "./logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.metrics_history: List[TrainingMetrics] = []
        self.client_metrics: Dict[int, List[TrainingMetrics]] = defaultdict(list)
        self.global_metrics: List[TrainingMetrics] = []
        
        self._lock = threading.Lock()
        
        # Create metrics file
        self.metrics_file = self.log_dir / "metrics.json"
        self._load_existing_metrics()
    
    def _load_existing_metrics(self):
        """Load existing metrics from file."""
        if self.metrics_file.exists():
            try:
                with open(self.metrics_file, 'r') as f:
                    data = json.load(f)
                    self.metrics_history = [TrainingMetrics(**m) for m in data.get('history', [])]
                    self.global_metrics = [TrainingMetrics(**m) for m in data.get('global', [])]
                    
                    # Reconstruct client metrics
                    for client_id, metrics_list in data.get('clients', {}).items():
                        self.client_metrics[int(client_id)] = [TrainingMetrics(**m) for m in metrics_list]
            except Exception as e:
                print(f"Warning: Could not load existing metrics: {e}")
    
    def _save_metrics(self):
        """Save metrics to file."""
        with self._lock:
            data = {
                'history': [asdict(m) for m in self.metrics_history],
                'global': [asdict(m) for m in self.global_metrics],
                'clients': {str(k): [asdict(m) for m in v] for k, v in self.client_metrics.items()}
            }
            
            with open(self.metrics_file, 'w') as f:
                json.dump(data, f, indent=2)
    
    def log_client_metrics(self, metrics: TrainingMetrics):
        """Log client-specific metrics."""
        with self._lock:
            self.metrics_history.append(metrics)
            if metrics.client_id is not None:
                self.client_metrics[metrics.client_id].append(metrics)
        
        self._save_metrics()
    
    def log_global_metrics(self, metrics: TrainingMetrics):
        """Log global model metrics."""
        with self._lock:
            self.global_metrics.append(metrics)
        
        self._save_metrics()
    
    def get_client_metrics(self, client_id: int) -> List[TrainingMetrics]:
        """Get metrics for a specific client."""
        return self.client_metrics.get(client_id, [])
    
    def get_global_metrics(self) -> List[TrainingMetrics]:
        """Get global model metrics."""
        return self.global_metrics
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.global_metrics:
            return {"message": "No metrics available"}
        
        latest_global = self.global_metrics[-1]
        best_accuracy = max(m.accuracy for m in self.global_metrics)
        
        return {
            "total_rounds": len(self.global_metrics),
            "latest_accuracy": latest_global.accuracy,
            "latest_loss": latest_global.loss,
            "best_accuracy": best_accuracy,
            "total_clients": len(self.client_metrics),
            "total_samples_trained": sum(m.samples_trained for m in self.metrics_history)
        }


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None, 
                  log_dir: str = "./logs") -> logging.Logger:
    """
    Set up logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
        log_dir: Directory for log files
        
    Returns:
        Configured logger
    """
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    
    # Set up handlers
    handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_formatter = logging.Formatter(log_format, date_format)
    console_handler.setFormatter(console_formatter)
    handlers.append(console_handler)
    
    # File handler
    if log_file:
        file_path = log_path / log_file
        file_handler = logging.FileHandler(file_path)
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_formatter = logging.Formatter(log_format, date_format)
        file_handler.setFormatter(file_formatter)
        handlers.append(file_handler)
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        datefmt=date_format,
        handlers=handlers,
        force=True
    )
    
    return logging.getLogger("FederatedLearning")


class TrainingTimer:
    """Context manager for timing training operations."""
    
    def __init__(self, operation_name: str = "operation"):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        print(f"⏱️ {self.operation_name} completed in {duration:.2f} seconds")
    
    def get_duration(self) -> float:
        """Get the duration of the operation."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0
