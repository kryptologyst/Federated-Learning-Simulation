"""
Configuration management for federated learning simulation.
"""

import os
import json
import yaml
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    input_channels: int = 1
    num_classes: int = 10
    learning_rate: float = 0.001
    local_epochs: int = 1
    batch_size: int = 32


@dataclass
class DataConfig:
    """Data configuration parameters."""
    data_dir: str = "./data"
    num_clients: int = 5
    iid: bool = True
    test_batch_size: int = 1000


@dataclass
class TrainingConfig:
    """Training configuration parameters."""
    num_rounds: int = 10
    aggregation_method: str = "fedavg"  # fedavg, fedprox
    save_model: bool = True
    model_save_path: str = "./models"
    log_interval: int = 1


@dataclass
class LoggingConfig:
    """Logging configuration parameters."""
    log_level: str = "INFO"
    log_file: Optional[str] = None
    log_dir: str = "./logs"
    enable_tensorboard: bool = True
    tensorboard_log_dir: str = "./runs"


@dataclass
class UIConfig:
    """UI configuration parameters."""
    enable_dashboard: bool = True
    dashboard_port: int = 8050
    update_interval: int = 1000  # milliseconds


@dataclass
class FederatedLearningConfig:
    """Main configuration class for federated learning simulation."""
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    logging: LoggingConfig
    ui: UIConfig
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'FederatedLearningConfig':
        """Create config from dictionary."""
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            data=DataConfig(**config_dict.get('data', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            ui=UIConfig(**config_dict.get('ui', {}))
        )
    
    @classmethod
    def from_file(cls, config_path: str) -> 'FederatedLearningConfig':
        """Load configuration from file (JSON or YAML)."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix.lower() == '.json':
                config_dict = json.load(f)
            elif config_path.suffix.lower() in ['.yml', '.yaml']:
                config_dict = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
        
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'model': asdict(self.model),
            'data': asdict(self.data),
            'training': asdict(self.training),
            'logging': asdict(self.logging),
            'ui': asdict(self.ui)
        }
    
    def save_to_file(self, config_path: str):
        """Save configuration to file."""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            if config_path.suffix.lower() == '.json':
                json.dump(self.to_dict(), f, indent=2)
            elif config_path.suffix.lower() in ['.yml', '.yaml']:
                yaml.dump(self.to_dict(), f, default_flow_style=False)
            else:
                raise ValueError(f"Unsupported configuration file format: {config_path.suffix}")
    
    def update_from_env(self):
        """Update configuration from environment variables."""
        # Model config
        if os.getenv('FL_LEARNING_RATE'):
            self.model.learning_rate = float(os.getenv('FL_LEARNING_RATE'))
        if os.getenv('FL_LOCAL_EPOCHS'):
            self.model.local_epochs = int(os.getenv('FL_LOCAL_EPOCHS'))
        if os.getenv('FL_BATCH_SIZE'):
            self.model.batch_size = int(os.getenv('FL_BATCH_SIZE'))
        
        # Data config
        if os.getenv('FL_NUM_CLIENTS'):
            self.data.num_clients = int(os.getenv('FL_NUM_CLIENTS'))
        if os.getenv('FL_IID'):
            self.data.iid = os.getenv('FL_IID').lower() == 'true'
        if os.getenv('FL_DATA_DIR'):
            self.data.data_dir = os.getenv('FL_DATA_DIR')
        
        # Training config
        if os.getenv('FL_NUM_ROUNDS'):
            self.training.num_rounds = int(os.getenv('FL_NUM_ROUNDS'))
        if os.getenv('FL_AGGREGATION_METHOD'):
            self.training.aggregation_method = os.getenv('FL_AGGREGATION_METHOD')
        
        # Logging config
        if os.getenv('FL_LOG_LEVEL'):
            self.logging.log_level = os.getenv('FL_LOG_LEVEL')
        if os.getenv('FL_LOG_FILE'):
            self.logging.log_file = os.getenv('FL_LOG_FILE')
        
        # UI config
        if os.getenv('FL_DASHBOARD_PORT'):
            self.ui.dashboard_port = int(os.getenv('FL_DASHBOARD_PORT'))
        if os.getenv('FL_ENABLE_DASHBOARD'):
            self.ui.enable_dashboard = os.getenv('FL_ENABLE_DASHBOARD').lower() == 'true'


def get_default_config() -> FederatedLearningConfig:
    """Get default configuration."""
    return FederatedLearningConfig(
        model=ModelConfig(),
        data=DataConfig(),
        training=TrainingConfig(),
        logging=LoggingConfig(),
        ui=UIConfig()
    )


def load_config(config_path: Optional[str] = None) -> FederatedLearningConfig:
    """Load configuration from file or use defaults."""
    if config_path and Path(config_path).exists():
        config = FederatedLearningConfig.from_file(config_path)
    else:
        config = get_default_config()
    
    # Update from environment variables
    config.update_from_env()
    
    return config
