"""
Test configuration and utilities.
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Test fixtures and utilities
@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    import tempfile
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir

@pytest.fixture
def sample_config():
    """Create sample configuration for tests."""
    from src.config import get_default_config
    return get_default_config()

@pytest.fixture
def sample_model():
    """Create sample model for tests."""
    from src.models import CNNModel
    return CNNModel()

@pytest.fixture
def mock_data_loader():
    """Create mock data loader for tests."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    
    # Create dummy data
    data = torch.randn(100, 1, 28, 28)
    labels = torch.randint(0, 10, (100,))
    dataset = TensorDataset(data, labels)
    return DataLoader(dataset, batch_size=32, shuffle=True)
