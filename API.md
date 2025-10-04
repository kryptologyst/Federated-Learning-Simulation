# API Documentation

This document provides detailed API documentation for the Federated Learning Simulation project.

## Table of Contents

- [Models](#models)
- [Data Management](#data-management)
- [Federated Learning](#federated-learning)
- [Configuration](#configuration)
- [Utilities](#utilities)
- [Database](#database)
- [User Interface](#user-interface)
- [Advanced Features](#advanced-features)

## Models

### CNNModel

Convolutional Neural Network for MNIST classification.

```python
from src.models import CNNModel

model = CNNModel(input_channels=1, num_classes=10)
```

#### Parameters

- `input_channels` (int): Number of input channels (default: 1)
- `num_classes` (int): Number of output classes (default: 10)

#### Methods

- `forward(x: torch.Tensor) -> torch.Tensor`: Forward pass through the network
- `get_model_info() -> Dict[str, Any]`: Get model information and statistics

#### Example

```python
import torch
from src.models import CNNModel

model = CNNModel()
x = torch.randn(1, 1, 28, 28)
output = model(x)  # Shape: (1, 10)

info = model.get_model_info()
print(f"Total parameters: {info['total_parameters']}")
```

## Data Management

### DataManager

Manages data loading, partitioning, and distribution for federated learning.

```python
from src.data import DataManager

data_manager = DataManager(
    data_dir="./data",
    batch_size=32,
    num_clients=5,
    iid=True
)
```

#### Parameters

- `data_dir` (str): Directory for data storage (default: "./data")
- `batch_size` (int): Batch size for training (default: 32)
- `num_clients` (int): Number of federated clients (default: 5)
- `iid` (bool): Whether to use IID data distribution (default: True)

#### Methods

- `get_client_loaders() -> List[DataLoader]`: Get data loaders for all clients
- `get_test_loader() -> DataLoader`: Get test data loader
- `get_client_data_info() -> List[Dict[str, Any]]`: Get client data distribution info

#### Example

```python
from src.data import DataManager

data_manager = DataManager(num_clients=3, iid=False)
client_loaders = data_manager.get_client_loaders()
test_loader = data_manager.get_test_loader()

# Get client data information
client_info = data_manager.get_client_data_info()
for info in client_info:
    print(f"Client {info['client_id']}: {info['data_size']} samples")
```

## Federated Learning

### FederatedClient

Represents a client in the federated learning system.

```python
from src.federated import FederatedClient

client = FederatedClient(
    client_id=0,
    model=model,
    data_loader=data_loader,
    learning_rate=0.001,
    local_epochs=1
)
```

#### Parameters

- `client_id` (int): Unique client identifier
- `model` (nn.Module): Neural network model
- `data_loader` (DataLoader): Client's data loader
- `learning_rate` (float): Learning rate for local training (default: 0.001)
- `local_epochs` (int): Number of local training epochs (default: 1)

#### Methods

- `train_local() -> Dict[str, Any]`: Train model locally
- `update_model(global_state_dict: Dict[str, torch.Tensor])`: Update with global model
- `evaluate(test_loader: DataLoader) -> Dict[str, float]`: Evaluate on test data
- `get_model_info() -> Dict[str, Any]`: Get client information

#### Example

```python
from src.federated import FederatedClient

client = FederatedClient(0, model, data_loader)
update = client.train_local()
print(f"Local accuracy: {update['metrics']['accuracy']:.4f}")
```

### FederatedServer

Central server for federated learning coordination.

```python
from src.federated import FederatedServer

server = FederatedServer(
    global_model=model,
    aggregation_method="fedavg"
)
```

#### Parameters

- `global_model` (nn.Module): Global model instance
- `aggregation_method` (str): Aggregation method ("fedavg", "fedprox")

#### Methods

- `aggregate_models(client_updates: List[Dict], client_weights: List[float]) -> Dict[str, torch.Tensor]`: Aggregate client updates
- `update_global_model(aggregated_state: Dict[str, torch.Tensor])`: Update global model
- `evaluate_global_model(test_loader: DataLoader) -> Dict[str, float]`: Evaluate global model
- `start_new_round()`: Start new federated round
- `get_training_summary() -> Dict[str, Any]`: Get training progress summary

#### Example

```python
from src.federated import FederatedServer

server = FederatedServer(model)
aggregated_state = server.aggregate_models(client_updates)
server.update_global_model(aggregated_state)

eval_results = server.evaluate_global_model(test_loader)
print(f"Global accuracy: {eval_results['accuracy']:.4f}")
```

## Configuration

### FederatedLearningConfig

Main configuration class for federated learning simulation.

```python
from src.config import FederatedLearningConfig, get_default_config

config = get_default_config()
```

#### Configuration Sections

- **Model**: Model architecture and training parameters
- **Data**: Data loading and partitioning settings
- **Training**: Federated learning training parameters
- **Logging**: Logging and metrics configuration
- **UI**: Dashboard and visualization settings

#### Methods

- `from_dict(config_dict: Dict[str, Any]) -> FederatedLearningConfig`: Create from dictionary
- `from_file(config_path: str) -> FederatedLearningConfig`: Load from file
- `to_dict() -> Dict[str, Any]`: Convert to dictionary
- `save_to_file(config_path: str)`: Save to file
- `update_from_env()`: Update from environment variables

#### Example

```python
from src.config import load_config

# Load from file
config = load_config("config.yaml")

# Override with environment variables
config.update_from_env()

# Save configuration
config.save_to_file("updated_config.yaml")
```

## Utilities

### MetricsTracker

Tracks and stores training metrics.

```python
from src.utils import MetricsTracker, TrainingMetrics

tracker = MetricsTracker(log_dir="./logs")
```

#### Methods

- `log_client_metrics(metrics: TrainingMetrics)`: Log client metrics
- `log_global_metrics(metrics: TrainingMetrics)`: Log global metrics
- `get_client_metrics(client_id: int) -> List[TrainingMetrics]`: Get client metrics
- `get_global_metrics() -> List[TrainingMetrics]`: Get global metrics
- `get_summary_stats() -> Dict[str, Any]`: Get summary statistics

#### Example

```python
from src.utils import MetricsTracker, TrainingMetrics

tracker = MetricsTracker()

# Log metrics
metrics = TrainingMetrics(
    round_number=0,
    client_id=0,
    accuracy=0.85,
    loss=0.3,
    samples_trained=1000
)
tracker.log_client_metrics(metrics)

# Get summary
summary = tracker.get_summary_stats()
print(f"Best accuracy: {summary['best_accuracy']:.4f}")
```

### TrainingTimer

Context manager for timing training operations.

```python
from src.utils import TrainingTimer

with TrainingTimer("Training operation"):
    # Training code here
    pass
```

## Database

### MockDatabase

SQLite-based database for storing experiments and metrics.

```python
from src.database import MockDatabase

db = MockDatabase(db_path="./data/federated_learning.db")
```

#### Methods

- `create_experiment(name: str, description: str, config: Dict[str, Any]) -> str`: Create experiment
- `update_experiment_status(experiment_id: str, status: str, results: Dict[str, Any])`: Update experiment
- `save_model_checkpoint(experiment_id: str, round_number: int, model_state: Dict, metrics: Dict) -> str`: Save checkpoint
- `save_training_metrics(experiment_id: str, metrics: List[Dict[str, Any]])`: Save metrics
- `get_experiment(experiment_id: str) -> ExperimentRecord`: Get experiment
- `get_experiments(status: str) -> List[ExperimentRecord]`: Get experiments
- `get_latest_checkpoint(experiment_id: str) -> ModelCheckpoint`: Get latest checkpoint
- `get_experiment_metrics(experiment_id: str) -> List[Dict[str, Any]]`: Get experiment metrics

#### Example

```python
from src.database import MockDatabase

db = MockDatabase()

# Create experiment
experiment_id = db.create_experiment(
    name="Test Experiment",
    description="Testing the system",
    config={"learning_rate": 0.001}
)

# Save metrics
metrics = [{"round_number": 0, "accuracy": 0.85, "loss": 0.3}]
db.save_training_metrics(experiment_id, metrics)

# Retrieve experiment
experiment = db.get_experiment(experiment_id)
print(f"Experiment: {experiment.name}")
```

## User Interface

### FederatedLearningDashboard

Interactive dashboard for monitoring federated learning.

```python
from src.ui import FederatedLearningDashboard

dashboard = FederatedLearningDashboard(
    db=database,
    metrics_tracker=tracker,
    port=8050,
    update_interval=1000
)
```

#### Parameters

- `db` (MockDatabase): Database instance
- `metrics_tracker` (MetricsTracker): Metrics tracker instance
- `port` (int): Dashboard port (default: 8050)
- `update_interval` (int): Auto-refresh interval in milliseconds (default: 1000)

#### Methods

- `run(debug: bool = False)`: Start the dashboard server

#### Example

```python
from src.ui import FederatedLearningDashboard

dashboard = FederatedLearningDashboard(db, metrics_tracker)
dashboard.run(debug=True)  # Access at http://localhost:8050
```

## Advanced Features

### DifferentialPrivacy

Differential privacy implementation for federated learning.

```python
from src.advanced import DifferentialPrivacy, PrivacyConfig

config = PrivacyConfig(epsilon=1.0, delta=1e-5)
dp = DifferentialPrivacy(config)
```

#### Methods

- `add_noise(gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]`: Add calibrated noise
- `clip_gradients(gradients: Dict[str, torch.Tensor], clip_norm: float) -> Dict[str, torch.Tensor]`: Clip gradients

### SecureAggregation

Secure aggregation using secret sharing.

```python
from src.advanced import SecureAggregation

sa = SecureAggregation(num_clients=5, threshold=3)
```

#### Methods

- `generate_shares(secret: torch.Tensor, num_shares: int) -> List[torch.Tensor]`: Generate secret shares
- `reconstruct_secret(shares: List[torch.Tensor]) -> torch.Tensor`: Reconstruct secret
- `secure_aggregate(client_updates: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]`: Secure aggregation

### FedProxAggregator

FedProx aggregation with proximal term.

```python
from src.advanced import FedProxAggregator

aggregator = FedProxAggregator(mu=0.01)
```

#### Methods

- `aggregate_with_proximal_term(client_updates: List[Dict], global_model: Dict, client_weights: List[float]) -> Dict[str, torch.Tensor]`: FedProx aggregation

## Main Orchestrator

### FederatedLearningOrchestrator

Main orchestrator for federated learning simulation.

```python
from src.orchestrator import FederatedLearningOrchestrator

orchestrator = FederatedLearningOrchestrator(config)
```

#### Methods

- `start_experiment(name: str, description: str) -> str`: Start new experiment
- `run_federated_training(num_rounds: int) -> Dict[str, Any]`: Run federated training
- `evaluate_model(test_loader: DataLoader) -> Dict[str, float]`: Evaluate model
- `get_training_summary() -> Dict[str, Any]`: Get training summary
- `get_client_info() -> List[Dict[str, Any]]`: Get client information
- `get_experiment_history() -> List[Dict[str, Any]]`: Get experiment history

#### Example

```python
from src.orchestrator import FederatedLearningOrchestrator
from src.config import get_default_config

config = get_default_config()
orchestrator = FederatedLearningOrchestrator(config)

# Start experiment
experiment_id = orchestrator.start_experiment("My Experiment", "Testing FL")

# Run training
results = orchestrator.run_federated_training(num_rounds=10)
print(f"Final accuracy: {results['latest_accuracy']:.4f}")
```

---

## Error Handling

All components include comprehensive error handling:

- **Validation**: Input parameter validation
- **Device Management**: Automatic GPU/CPU handling
- **Resource Cleanup**: Proper cleanup of resources
- **Logging**: Detailed error logging and debugging information

## Performance Considerations

- **Memory Management**: Efficient memory usage for large models
- **GPU Acceleration**: Automatic GPU utilization when available
- **Batch Processing**: Optimized batch processing for training
- **Caching**: Intelligent caching for dashboard data

## Thread Safety

- **Database Operations**: Thread-safe database operations
- **Metrics Tracking**: Thread-safe metrics collection
- **Model Updates**: Safe model parameter updates

For more examples and advanced usage, see the test files in the `tests/` directory.
