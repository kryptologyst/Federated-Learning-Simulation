#!/usr/bin/env python3
"""
Simple example script for federated learning simulation.

This script demonstrates the basic usage of the federated learning system.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import get_default_config
from src.orchestrator import FederatedLearningOrchestrator
from src.utils import setup_logging


def main():
    """Run a simple federated learning experiment."""
    print("🌐 Federated Learning Simulation - Simple Example")
    print("=" * 50)
    
    # Set up logging
    logger = setup_logging(log_level="INFO")
    
    # Get default configuration
    config = get_default_config()
    
    # Modify configuration for quick demo
    config.training.num_rounds = 3
    config.data.num_clients = 3
    config.model.local_epochs = 1
    config.model.batch_size = 64
    
    print(f"Configuration:")
    print(f"  - Rounds: {config.training.num_rounds}")
    print(f"  - Clients: {config.data.num_clients}")
    print(f"  - Local epochs: {config.model.local_epochs}")
    print(f"  - Batch size: {config.model.batch_size}")
    print()
    
    try:
        # Initialize orchestrator
        print("🚀 Initializing federated learning orchestrator...")
        orchestrator = FederatedLearningOrchestrator(config)
        
        # Start experiment
        print("📝 Starting experiment...")
        experiment_id = orchestrator.start_experiment(
            name="Simple FL Demo",
            description="A simple demonstration of federated learning"
        )
        print(f"   Experiment ID: {experiment_id}")
        
        # Run federated training
        print("🎯 Starting federated training...")
        results = orchestrator.run_federated_training()
        
        # Display results
        print("\n✅ Training completed!")
        print("=" * 50)
        print(f"Final Results:")
        print(f"  - Total rounds: {results['total_rounds']}")
        print(f"  - Latest accuracy: {results['latest_accuracy']:.4f}")
        print(f"  - Latest loss: {results['latest_loss']:.4f}")
        print(f"  - Best accuracy: {results['best_accuracy']:.4f}")
        
        # Get client information
        client_info = orchestrator.get_client_info()
        print(f"\n👥 Client Information:")
        for info in client_info:
            print(f"  - Client {info['client_id']}: {info['data_size']} samples")
        
        print("\n🎉 Demo completed successfully!")
        print("💡 For interactive dashboard, run: python main.py --dashboard")
        
    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        print(f"❌ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
