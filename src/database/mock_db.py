"""
Mock database for storing federated learning data and results.
"""

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict
import uuid


@dataclass
class ExperimentRecord:
    """Record for a federated learning experiment."""
    experiment_id: str
    name: str
    description: str
    config: Dict[str, Any]
    status: str  # running, completed, failed
    created_at: str
    completed_at: Optional[str] = None
    results: Optional[Dict[str, Any]] = None


@dataclass
class ModelCheckpoint:
    """Model checkpoint record."""
    checkpoint_id: str
    experiment_id: str
    round_number: int
    model_state: Dict[str, Any]
    metrics: Dict[str, Any]
    created_at: str


@dataclass
class ClientData:
    """Client data distribution record."""
    client_id: int
    experiment_id: str
    data_size: int
    class_distribution: Dict[int, int]
    iid: bool


class MockDatabase:
    """Mock database using SQLite for federated learning data."""
    
    def __init__(self, db_path: str = "./data/federated_learning.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        
        self._init_database()
    
    def _init_database(self):
        """Initialize database tables."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Experiments table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT,
                    config TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    results TEXT
                )
            """)
            
            # Model checkpoints table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS model_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    model_state TEXT NOT NULL,
                    metrics TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments (experiment_id)
                )
            """)
            
            # Client data table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS client_data (
                    client_id INTEGER NOT NULL,
                    experiment_id TEXT NOT NULL,
                    data_size INTEGER NOT NULL,
                    class_distribution TEXT NOT NULL,
                    iid BOOLEAN NOT NULL,
                    PRIMARY KEY (client_id, experiment_id),
                    FOREIGN KEY (experiment_id) REFERENCES experiments (experiment_id)
                )
            """)
            
            # Training metrics table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS training_metrics (
                    metric_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    round_number INTEGER NOT NULL,
                    client_id INTEGER,
                    accuracy REAL NOT NULL,
                    loss REAL NOT NULL,
                    samples_trained INTEGER NOT NULL,
                    training_time REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments (experiment_id)
                )
            """)
            
            conn.commit()
    
    def create_experiment(self, name: str, description: str, 
                         config: Dict[str, Any]) -> str:
        """Create a new experiment record."""
        experiment_id = str(uuid.uuid4())
        experiment = ExperimentRecord(
            experiment_id=experiment_id,
            name=name,
            description=description,
            config=config,
            status="running",
            created_at=datetime.now().isoformat()
        )
        
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO experiments 
                    (experiment_id, name, description, config, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    experiment.experiment_id,
                    experiment.name,
                    experiment.description,
                    json.dumps(experiment.config),
                    experiment.status,
                    experiment.created_at
                ))
                conn.commit()
        
        return experiment_id
    
    def update_experiment_status(self, experiment_id: str, status: str, 
                                results: Optional[Dict[str, Any]] = None):
        """Update experiment status and results."""
        completed_at = datetime.now().isoformat() if status == "completed" else None
        
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    UPDATE experiments 
                    SET status = ?, completed_at = ?, results = ?
                    WHERE experiment_id = ?
                """, (
                    status,
                    completed_at,
                    json.dumps(results) if results else None,
                    experiment_id
                ))
                conn.commit()
    
    def save_model_checkpoint(self, experiment_id: str, round_number: int,
                             model_state: Dict[str, Any], 
                             metrics: Dict[str, Any]) -> str:
        """Save model checkpoint."""
        checkpoint_id = str(uuid.uuid4())
        
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO model_checkpoints
                    (checkpoint_id, experiment_id, round_number, model_state, metrics, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    checkpoint_id,
                    experiment_id,
                    round_number,
                    json.dumps(model_state),
                    json.dumps(metrics),
                    datetime.now().isoformat()
                ))
                conn.commit()
        
        return checkpoint_id
    
    def save_client_data(self, experiment_id: str, client_data: List[ClientData]):
        """Save client data distribution."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                for data in client_data:
                    cursor.execute("""
                        INSERT OR REPLACE INTO client_data
                        (client_id, experiment_id, data_size, class_distribution, iid)
                        VALUES (?, ?, ?, ?, ?)
                    """, (
                        data.client_id,
                        experiment_id,
                        data.data_size,
                        json.dumps(data.class_distribution),
                        data.iid
                    ))
                conn.commit()
    
    def save_training_metrics(self, experiment_id: str, metrics: List[Dict[str, Any]]):
        """Save training metrics."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                for metric in metrics:
                    metric_id = str(uuid.uuid4())
                    cursor.execute("""
                        INSERT INTO training_metrics
                        (metric_id, experiment_id, round_number, client_id, 
                         accuracy, loss, samples_trained, training_time, timestamp)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        metric_id,
                        experiment_id,
                        metric.get('round_number', 0),
                        metric.get('client_id'),
                        metric.get('accuracy', 0.0),
                        metric.get('loss', 0.0),
                        metric.get('samples_trained', 0),
                        metric.get('training_time', 0.0),
                        metric.get('timestamp', datetime.now().isoformat())
                    ))
                conn.commit()
    
    def get_experiment(self, experiment_id: str) -> Optional[ExperimentRecord]:
        """Get experiment by ID."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT experiment_id, name, description, config, status, 
                       created_at, completed_at, results
                FROM experiments WHERE experiment_id = ?
            """, (experiment_id,))
            
            row = cursor.fetchone()
            if row:
                return ExperimentRecord(
                    experiment_id=row[0],
                    name=row[1],
                    description=row[2],
                    config=json.loads(row[3]),
                    status=row[4],
                    created_at=row[5],
                    completed_at=row[6],
                    results=json.loads(row[7]) if row[7] else None
                )
        return None
    
    def get_experiments(self, status: Optional[str] = None) -> List[ExperimentRecord]:
        """Get all experiments, optionally filtered by status."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            if status:
                cursor.execute("""
                    SELECT experiment_id, name, description, config, status, 
                           created_at, completed_at, results
                    FROM experiments WHERE status = ?
                    ORDER BY created_at DESC
                """, (status,))
            else:
                cursor.execute("""
                    SELECT experiment_id, name, description, config, status, 
                           created_at, completed_at, results
                    FROM experiments
                    ORDER BY created_at DESC
                """)
            
            rows = cursor.fetchall()
            experiments = []
            for row in rows:
                experiments.append(ExperimentRecord(
                    experiment_id=row[0],
                    name=row[1],
                    description=row[2],
                    config=json.loads(row[3]),
                    status=row[4],
                    created_at=row[5],
                    completed_at=row[6],
                    results=json.loads(row[7]) if row[7] else None
                ))
            
            return experiments
    
    def get_latest_checkpoint(self, experiment_id: str) -> Optional[ModelCheckpoint]:
        """Get the latest model checkpoint for an experiment."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT checkpoint_id, experiment_id, round_number, 
                       model_state, metrics, created_at
                FROM model_checkpoints 
                WHERE experiment_id = ?
                ORDER BY round_number DESC
                LIMIT 1
            """, (experiment_id,))
            
            row = cursor.fetchone()
            if row:
                return ModelCheckpoint(
                    checkpoint_id=row[0],
                    experiment_id=row[1],
                    round_number=row[2],
                    model_state=json.loads(row[3]),
                    metrics=json.loads(row[4]),
                    created_at=row[5]
                )
        return None
    
    def get_experiment_metrics(self, experiment_id: str) -> List[Dict[str, Any]]:
        """Get all metrics for an experiment."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT round_number, client_id, accuracy, loss, 
                       samples_trained, training_time, timestamp
                FROM training_metrics 
                WHERE experiment_id = ?
                ORDER BY round_number, client_id
            """, (experiment_id,))
            
            rows = cursor.fetchall()
            metrics = []
            for row in rows:
                metrics.append({
                    'round_number': row[0],
                    'client_id': row[1],
                    'accuracy': row[2],
                    'loss': row[3],
                    'samples_trained': row[4],
                    'training_time': row[5],
                    'timestamp': row[6]
                })
            
            return metrics
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Count experiments
            cursor.execute("SELECT COUNT(*) FROM experiments")
            total_experiments = cursor.fetchone()[0]
            
            # Count completed experiments
            cursor.execute("SELECT COUNT(*) FROM experiments WHERE status = 'completed'")
            completed_experiments = cursor.fetchone()[0]
            
            # Count checkpoints
            cursor.execute("SELECT COUNT(*) FROM model_checkpoints")
            total_checkpoints = cursor.fetchone()[0]
            
            # Count metrics
            cursor.execute("SELECT COUNT(*) FROM training_metrics")
            total_metrics = cursor.fetchone()[0]
            
            return {
                'total_experiments': total_experiments,
                'completed_experiments': completed_experiments,
                'total_checkpoints': total_checkpoints,
                'total_metrics': total_metrics,
                'database_size_mb': self.db_path.stat().st_size / (1024 * 1024)
            }
