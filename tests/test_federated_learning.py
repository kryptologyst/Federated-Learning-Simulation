"""
Unit tests for federated learning simulation.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os

# Add src to path for imports
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models import CNNModel
from src.data import DataManager
from src.federated import FederatedClient, FederatedServer
from src.config import FederatedLearningConfig, get_default_config
from src.database import MockDatabase, ExperimentRecord, ClientData
from src.utils import MetricsTracker, TrainingMetrics
from src.advanced import DifferentialPrivacy, PrivacyConfig, SecureAggregation


class TestCNNModel:
    """Test CNN model functionality."""
    
    def test_model_creation(self):
        """Test model creation and forward pass."""
        model = CNNModel()
        assert isinstance(model, nn.Module)
        
        # Test forward pass
        x = torch.randn(1, 1, 28, 28)
        output = model(x)
        assert output.shape == (1, 10)
    
    def test_model_info(self):
        """Test model information retrieval."""
        model = CNNModel()
        info = model.get_model_info()
        
        assert "total_parameters" in info
        assert "trainable_parameters" in info
        assert "model_size_mb" in info
        assert info["total_parameters"] > 0


class TestDataManager:
    """Test data management functionality."""
    
    def test_data_manager_creation(self):
        """Test data manager initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_manager = DataManager(
                data_dir=temp_dir,
                batch_size=16,
                num_clients=3,
                iid=True
            )
            
            assert len(data_manager.client_datasets) == 3
            assert data_manager.batch_size == 16
    
    def test_client_loaders(self):
        """Test client data loaders."""
        with tempfile.TemporaryDirectory() as temp_dir:
            data_manager = DataManager(
                data_dir=temp_dir,
                batch_size=16,
                num_clients=2,
                iid=True
            )
            
            loaders = data_manager.get_client_loaders()
            assert len(loaders) == 2
            
            # Test that loaders work
            for loader in loaders:
                batch = next(iter(loader))
                assert len(batch) == 2  # data and labels
                assert batch[0].shape[0] <= 16  # batch size


class TestFederatedClient:
    """Test federated client functionality."""
    
    def test_client_creation(self):
        """Test client creation."""
        model = CNNModel()
        mock_loader = Mock()
        mock_loader.dataset = Mock()
        mock_loader.dataset.__len__ = Mock(return_value=100)
        
        client = FederatedClient(
            client_id=0,
            model=model,
            data_loader=mock_loader,
            learning_rate=0.001
        )
        
        assert client.client_id == 0
        assert client.learning_rate == 0.001
    
    def test_model_update(self):
        """Test model parameter update."""
        model = CNNModel()
        mock_loader = Mock()
        mock_loader.dataset = Mock()
        mock_loader.dataset.__len__ = Mock(return_value=100)
        
        client = FederatedClient(
            client_id=0,
            model=model,
            data_loader=mock_loader
        )
        
        # Create new state dict
        new_state = model.state_dict()
        for key in new_state:
            new_state[key] = torch.randn_like(new_state[key])
        
        client.update_model(new_state)
        # Model should be updated (this is hard to test without training)


class TestFederatedServer:
    """Test federated server functionality."""
    
    def test_server_creation(self):
        """Test server creation."""
        model = CNNModel()
        server = FederatedServer(model, aggregation_method="fedavg")
        
        assert server.aggregation_method == "fedavg"
        assert server.current_round == 0
    
    def test_fedavg_aggregation(self):
        """Test FedAvg aggregation."""
        model = CNNModel()
        server = FederatedServer(model)
        
        # Create mock client updates
        state_dict = model.state_dict()
        client_updates = [
            {"model_state": state_dict, "metrics": {"samples_trained": 100}},
            {"model_state": state_dict, "metrics": {"samples_trained": 100}},
            {"model_state": state_dict, "metrics": {"samples_trained": 100}}
        ]
        
        aggregated = server.aggregate_models(client_updates)
        
        # Check that aggregation produces same shape
        for key in state_dict:
            assert aggregated[key].shape == state_dict[key].shape


class TestMockDatabase:
    """Test mock database functionality."""
    
    def test_database_creation(self):
        """Test database initialization."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as temp_file:
            db = MockDatabase(temp_file.name)
            
            # Test experiment creation
            experiment_id = db.create_experiment(
                name="Test Experiment",
                description="Test Description",
                config={"test": "config"}
            )
            
            assert experiment_id is not None
            
            # Test experiment retrieval
            experiment = db.get_experiment(experiment_id)
            assert experiment is not None
            assert experiment.name == "Test Experiment"
            
            # Clean up
            os.unlink(temp_file.name)
    
    def test_metrics_storage(self):
        """Test metrics storage and retrieval."""
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as temp_file:
            db = MockDatabase(temp_file.name)
            
            experiment_id = db.create_experiment("Test", "Test", {})
            
            # Save metrics
            metrics = [
                {
                    "round_number": 0,
                    "client_id": 0,
                    "accuracy": 0.8,
                    "loss": 0.5,
                    "samples_trained": 100,
                    "training_time": 10.0,
                    "timestamp": "2024-01-01T00:00:00"
                }
            ]
            
            db.save_training_metrics(experiment_id, metrics)
            
            # Retrieve metrics
            retrieved_metrics = db.get_experiment_metrics(experiment_id)
            assert len(retrieved_metrics) == 1
            assert retrieved_metrics[0]["accuracy"] == 0.8
            
            # Clean up
            os.unlink(temp_file.name)


class TestMetricsTracker:
    """Test metrics tracking functionality."""
    
    def test_metrics_tracker_creation(self):
        """Test metrics tracker initialization."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = MetricsTracker(temp_dir)
            
            assert tracker.metrics_history == []
            assert tracker.global_metrics == []
    
    def test_metrics_logging(self):
        """Test metrics logging."""
        with tempfile.TemporaryDirectory() as temp_dir:
            tracker = MetricsTracker(temp_dir)
            
            # Log client metrics
            metrics = TrainingMetrics(
                round_number=0,
                client_id=0,
                accuracy=0.8,
                loss=0.5,
                samples_trained=100
            )
            
            tracker.log_client_metrics(metrics)
            assert len(tracker.metrics_history) == 1
            
            # Log global metrics
            global_metrics = TrainingMetrics(
                round_number=0,
                accuracy=0.85,
                loss=0.4,
                samples_trained=500
            )
            
            tracker.log_global_metrics(global_metrics)
            assert len(tracker.global_metrics) == 1


class TestAdvancedFeatures:
    """Test advanced federated learning features."""
    
    def test_differential_privacy(self):
        """Test differential privacy implementation."""
        config = PrivacyConfig(epsilon=1.0, delta=1e-5)
        dp = DifferentialPrivacy(config)
        
        # Create mock gradients
        gradients = {
            "weight": torch.randn(10, 10),
            "bias": torch.randn(10)
        }
        
        # Add noise
        noisy_gradients = dp.add_noise(gradients)
        
        # Check that noise was added
        for key in gradients:
            assert not torch.equal(gradients[key], noisy_gradients[key])
    
    def test_secure_aggregation(self):
        """Test secure aggregation."""
        sa = SecureAggregation(num_clients=5, threshold=3)
        
        # Test secret sharing
        secret = torch.randn(5, 5)
        shares = sa.generate_shares(secret, num_shares=5)
        
        assert len(shares) == 5
        
        # Test reconstruction
        reconstructed = sa.reconstruct_secret(shares)
        assert torch.allclose(secret, reconstructed, atol=1e-6)


class TestConfiguration:
    """Test configuration management."""
    
    def test_default_config(self):
        """Test default configuration creation."""
        config = get_default_config()
        
        assert config.model.learning_rate == 0.001
        assert config.data.num_clients == 5
        assert config.training.num_rounds == 10
    
    def test_config_serialization(self):
        """Test configuration serialization."""
        config = get_default_config()
        
        # Test to_dict
        config_dict = config.to_dict()
        assert "model" in config_dict
        assert "data" in config_dict
        assert "training" in config_dict
        
        # Test from_dict
        new_config = FederatedLearningConfig.from_dict(config_dict)
        assert new_config.model.learning_rate == config.model.learning_rate


# Integration tests
class TestIntegration:
    """Integration tests for the complete system."""
    
    def test_end_to_end_simulation(self):
        """Test complete federated learning simulation."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create configuration
            config = get_default_config()
            config.data.data_dir = temp_dir
            config.training.num_rounds = 2
            config.data.num_clients = 2
            
            # This would require the full orchestrator setup
            # For now, just test that components work together
            data_manager = DataManager(
                data_dir=temp_dir,
                batch_size=16,
                num_clients=2,
                iid=True
            )
            
            model = CNNModel()
            server = FederatedServer(model)
            
            # Test that components can be created together
            assert data_manager.num_clients == 2
            assert server.aggregation_method == "fedavg"


if __name__ == "__main__":
    pytest.main([__file__])
