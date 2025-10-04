"""
Performance and benchmark tests.
"""

import pytest
import torch
import time
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.models import CNNModel
from src.federated import FederatedServer
from src.advanced import DifferentialPrivacy, PrivacyConfig


class TestPerformance:
    """Performance tests for federated learning components."""
    
    def test_model_forward_pass_speed(self):
        """Test model forward pass performance."""
        model = CNNModel()
        model.eval()
        
        # Warm up
        x = torch.randn(1, 1, 28, 28)
        with torch.no_grad():
            _ = model(x)
        
        # Time forward pass
        start_time = time.time()
        num_iterations = 100
        
        with torch.no_grad():
            for _ in range(num_iterations):
                _ = model(x)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / num_iterations
        
        # Should be fast (less than 1ms per forward pass)
        assert avg_time < 0.001, f"Forward pass too slow: {avg_time:.6f}s"
    
    def test_aggregation_speed(self):
        """Test aggregation performance with many clients."""
        model = CNNModel()
        server = FederatedServer(model)
        
        # Create many client updates
        state_dict = model.state_dict()
        num_clients = 100
        client_updates = []
        
        for _ in range(num_clients):
            client_updates.append({
                "model_state": state_dict,
                "metrics": {"samples_trained": 100}
            })
        
        # Time aggregation
        start_time = time.time()
        aggregated = server.aggregate_models(client_updates)
        end_time = time.time()
        
        aggregation_time = end_time - start_time
        
        # Should be fast even with many clients
        assert aggregation_time < 1.0, f"Aggregation too slow: {aggregation_time:.3f}s"
    
    def test_differential_privacy_overhead(self):
        """Test differential privacy computational overhead."""
        config = PrivacyConfig()
        dp = DifferentialPrivacy(config)
        
        # Create large gradients
        gradients = {
            "weight": torch.randn(1000, 1000),
            "bias": torch.randn(1000)
        }
        
        # Time without DP
        start_time = time.time()
        for _ in range(10):
            _ = gradients  # Simulate processing
        no_dp_time = time.time() - start_time
        
        # Time with DP
        start_time = time.time()
        for _ in range(10):
            _ = dp.add_noise(gradients)
        dp_time = time.time() - start_time
        
        # DP should add some overhead but not too much
        overhead_ratio = dp_time / no_dp_time
        assert overhead_ratio < 5.0, f"DP overhead too high: {overhead_ratio:.2f}x"
    
    def test_memory_usage(self):
        """Test memory usage of components."""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Create multiple models
        models = []
        for _ in range(10):
            model = CNNModel()
            models.append(model)
        
        peak_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = peak_memory - initial_memory
        
        # Memory increase should be reasonable
        assert memory_increase < 100, f"Memory usage too high: {memory_increase:.1f}MB"
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_gpu_performance(self):
        """Test GPU performance if available."""
        model = CNNModel().cuda()
        model.eval()
        
        x = torch.randn(1, 1, 28, 28).cuda()
        
        # Warm up GPU
        with torch.no_grad():
            for _ in range(10):
                _ = model(x)
        
        # Time GPU forward pass
        torch.cuda.synchronize()
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(100):
                _ = model(x)
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        avg_time = (end_time - start_time) / 100
        
        # GPU should be faster than CPU
        assert avg_time < 0.0001, f"GPU forward pass too slow: {avg_time:.6f}s"


class TestScalability:
    """Scalability tests for large-scale federated learning."""
    
    def test_large_client_count(self):
        """Test system with large number of clients."""
        model = CNNModel()
        server = FederatedServer(model)
        
        # Test with 1000 clients
        state_dict = model.state_dict()
        client_updates = []
        
        for i in range(1000):
            client_updates.append({
                "model_state": state_dict,
                "metrics": {"samples_trained": 100}
            })
        
        # Should handle large client count
        aggregated = server.aggregate_models(client_updates)
        assert aggregated is not None
    
    def test_large_model_size(self):
        """Test with larger model architecture."""
        # Create larger model
        class LargeCNN(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 64, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Conv2d(64, 128, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.MaxPool2d(2),
                    torch.nn.Flatten(),
                    torch.nn.Linear(128 * 7 * 7, 512),
                    torch.nn.ReLU(),
                    torch.nn.Linear(512, 10)
                )
            
            def forward(self, x):
                return self.layers(x)
        
        model = LargeCNN()
        server = FederatedServer(model)
        
        # Test aggregation with larger model
        state_dict = model.state_dict()
        client_updates = [
            {"model_state": state_dict, "metrics": {"samples_trained": 100}},
            {"model_state": state_dict, "metrics": {"samples_trained": 100}}
        ]
        
        aggregated = server.aggregate_models(client_updates)
        assert aggregated is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
