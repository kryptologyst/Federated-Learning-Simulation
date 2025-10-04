# Federated Learning Simulation

A comprehensive, modern implementation of federated learning simulation with interactive dashboard, mock database, and advanced features.

## Features

- **Modular Architecture**: Clean, object-oriented design with separate modules for models, data, federated learning, UI, and utilities
- **Interactive Dashboard**: Real-time monitoring of training progress with Plotly visualizations
- **Mock Database**: SQLite-based persistence for experiments, checkpoints, and metrics
- **Configuration Management**: YAML/JSON configuration with environment variable support
- **Comprehensive Logging**: Structured logging with metrics tracking
- **Advanced FL Techniques**: Support for FedAvg, FedProx, and extensible aggregation methods
- **IID/Non-IID Data**: Configurable data distribution among clients
- **Model Checkpointing**: Automatic saving of model states and metrics

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Federated-Learning-Simulation.git
cd Federated-Learning-Simulation

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with interactive dashboard
python main.py --dashboard

# Run with custom configuration
python main.py --config config.yaml --rounds 10 --clients 8

# Run legacy version (original simple implementation)
python 0157.py
```

### Dashboard Only Mode

```bash
# Start dashboard without training
python main.py --dashboard-only
```

## 📁 Project Structure

```
├── src/                          # Source code
│   ├── models/                   # Model definitions
│   │   ├── __init__.py
│   │   └── cnn_model.py         # CNN model for MNIST
│   ├── data/                     # Data management
│   │   ├── __init__.py
│   │   └── data_manager.py      # Data loading and partitioning
│   ├── federated/                # Federated learning components
│   │   ├── __init__.py
│   │   ├── client.py            # Federated client implementation
│   │   └── server.py            # Federated server implementation
│   ├── config/                   # Configuration management
│   │   ├── __init__.py
│   │   └── config.py            # Configuration classes
│   ├── utils/                    # Utilities
│   │   ├── __init__.py
│   │   └── logging.py           # Logging and metrics
│   ├── database/                 # Mock database
│   │   ├── __init__.py
│   │   └── mock_db.py           # SQLite-based database
│   ├── ui/                       # User interface
│   │   ├── __init__.py
│   │   └── dashboard.py          # Interactive dashboard
│   ├── __init__.py
│   └── orchestrator.py          # Main orchestrator
├── main.py                       # Main entry point
├── 0157.py                      # Legacy implementation
├── requirements.txt              # Dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## Configuration

The system supports configuration via YAML/JSON files and environment variables:

### Example Configuration (config.yaml)

```yaml
model:
  input_channels: 1
  num_classes: 10
  learning_rate: 0.001
  local_epochs: 1
  batch_size: 32

data:
  data_dir: "./data"
  num_clients: 5
  iid: true

training:
  num_rounds: 10
  aggregation_method: "fedavg"
  save_model: true
  model_save_path: "./models"

logging:
  log_level: "INFO"
  log_file: "training.log"
  log_dir: "./logs"

ui:
  enable_dashboard: true
  dashboard_port: 8050
```

### Environment Variables

```bash
export FL_NUM_ROUNDS=15
export FL_NUM_CLIENTS=8
export FL_LEARNING_RATE=0.01
export FL_DASHBOARD_PORT=8080
```

## Usage Examples

### Basic Training

```python
from src.config import get_default_config
from src.orchestrator import FederatedLearningOrchestrator

# Load configuration
config = get_default_config()
config.training.num_rounds = 10
config.data.num_clients = 5

# Initialize orchestrator
orchestrator = FederatedLearningOrchestrator(config)

# Start experiment
experiment_id = orchestrator.start_experiment(
    name="MNIST FL Experiment",
    description="Basic federated learning on MNIST"
)

# Run training
results = orchestrator.run_federated_training()
print(f"Final accuracy: {results['latest_accuracy']:.4f}")
```

### Custom Model

```python
from src.models import CNNModel
from src.federated import FederatedClient

# Create custom model
model = CNNModel(input_channels=1, num_classes=10)

# Use in federated learning
client = FederatedClient(
    client_id=0,
    model=model,
    data_loader=data_loader,
    learning_rate=0.001
)
```

## Dashboard Features

The interactive dashboard provides:

- **Real-time Monitoring**: Live updates of training progress
- **Experiment Management**: View and compare different experiments
- **Metrics Visualization**: Accuracy, loss, and client performance charts
- **Configuration View**: Display experiment settings
- **Model Performance**: Analysis of model checkpoints

Access the dashboard at `http://localhost:8050` (default port).

## Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=src

# Run specific test
pytest tests/test_models.py
```

## 🔧 Development

### Code Style

```bash
# Format code
black src/

# Lint code
flake8 src/

# Type checking
mypy src/
```

### Adding New Features

1. **New Models**: Add to `src/models/`
2. **New Aggregation Methods**: Extend `FederatedServer` in `src/federated/server.py`
3. **New Data Sources**: Extend `DataManager` in `src/data/data_manager.py`
4. **Dashboard Components**: Add to `src/ui/dashboard.py`

## Performance Tips

- Use GPU acceleration when available
- Adjust batch size based on available memory
- Use fewer clients for faster experimentation
- Enable model checkpointing for long training runs

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- MNIST dataset creators
- Federated learning research community
- Dash and Plotly for the visualization tools

## References

- McMahan, B., et al. "Communication-efficient learning of deep networks from decentralized data." AISTATS 2017.
- Li, T., et al. "Federated optimization in heterogeneous networks." MLSys 2020.
- Kairouz, P., et al. "Advances and open problems in federated learning." Foundations and Trends in Machine Learning 2021.
# Federated-Learning-Simulation
