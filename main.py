#!/usr/bin/env python3
"""
Federated Learning Simulation - Main Entry Point

A modern, comprehensive federated learning simulation with:
- Modular architecture
- Interactive dashboard
- Mock database for persistence
- Comprehensive logging and metrics
- Configuration management
- Advanced FL techniques
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import load_config, get_default_config
from src.utils import setup_logging
from src.orchestrator import FederatedLearningOrchestrator
from src.ui import FederatedLearningDashboard
from src.database import MockDatabase


def main():
    """Main entry point for the federated learning simulation."""
    parser = argparse.ArgumentParser(description="Federated Learning Simulation")
    parser.add_argument("--config", type=str, help="Path to configuration file")
    parser.add_argument("--experiment-name", type=str, default="FL Experiment", 
                       help="Name of the experiment")
    parser.add_argument("--description", type=str, default="", 
                       help="Description of the experiment")
    parser.add_argument("--rounds", type=int, help="Number of training rounds")
    parser.add_argument("--clients", type=int, help="Number of clients")
    parser.add_argument("--dashboard", action="store_true", 
                       help="Start interactive dashboard")
    parser.add_argument("--dashboard-only", action="store_true",
                       help="Start only the dashboard (no training)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.rounds:
        config.training.num_rounds = args.rounds
    if args.clients:
        config.data.num_clients = args.clients
    
    # Set up logging
    logger = setup_logging(
        log_level="DEBUG" if args.debug else config.logging.log_level,
        log_file=config.logging.log_file,
        log_dir=config.logging.log_dir
    )
    
    logger.info("🌐 Starting Federated Learning Simulation")
    logger.info(f"Configuration: {config.to_dict()}")
    
    try:
        if args.dashboard_only:
            # Start only dashboard
            logger.info("Starting dashboard only mode")
            from src.database import MockDatabase
            from src.utils import MetricsTracker
            db = MockDatabase()
            metrics_tracker = MetricsTracker(config.logging.log_dir)
            dashboard = FederatedLearningDashboard(
                db=db,
                metrics_tracker=metrics_tracker,
                port=config.ui.dashboard_port,
                update_interval=config.ui.update_interval
            )
            dashboard.run(debug=args.debug)
        else:
            # Initialize orchestrator
            orchestrator = FederatedLearningOrchestrator(config)
            
            # Start experiment
            experiment_id = orchestrator.start_experiment(
                name=args.experiment_name,
                description=args.description
            )
            
            # Run federated training
            results = orchestrator.run_federated_training()
            
            logger.info("✅ Training completed successfully!")
            logger.info(f"Final results: {results}")
            
            # Start dashboard if requested
            if args.dashboard or config.ui.enable_dashboard:
                logger.info("Starting interactive dashboard...")
                dashboard = FederatedLearningDashboard(
                    db=orchestrator.db,
                    metrics_tracker=orchestrator.metrics_tracker,
                    port=config.ui.dashboard_port,
                    update_interval=config.ui.update_interval
                )
                dashboard.run(debug=args.debug)
    
    except KeyboardInterrupt:
        logger.info("🛑 Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
