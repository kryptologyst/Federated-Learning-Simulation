"""
Main federated learning orchestrator.
"""

import torch
import copy
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path

from .models import CNNModel
from .data import DataManager
from .federated import FederatedClient, FederatedServer
from .config import FederatedLearningConfig
from .utils import MetricsTracker, TrainingTimer, TrainingMetrics
from .database import MockDatabase, ClientData


class FederatedLearningOrchestrator:
    """
    Main orchestrator for federated learning simulation.
    """
    
    def __init__(self, config: FederatedLearningConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize components
        self.logger = logging.getLogger("FederatedLearningOrchestrator")
        self.metrics_tracker = MetricsTracker(config.logging.log_dir)
        self.db = MockDatabase()
        
        # Initialize data manager
        self.data_manager = DataManager(
            data_dir=config.data.data_dir,
            batch_size=config.model.batch_size,
            num_clients=config.data.num_clients,
            iid=config.data.iid
        )
        
        # Initialize global model and server
        self.global_model = CNNModel(
            input_channels=config.model.input_channels,
            num_classes=config.model.num_classes
        ).to(self.device)
        
        self.server = FederatedServer(
            global_model=self.global_model,
            aggregation_method=config.training.aggregation_method
        )
        
        # Initialize clients
        self.clients = self._create_clients()
        
        # Current experiment
        self.current_experiment_id: Optional[str] = None
        
        self.logger.info("Federated Learning Orchestrator initialized")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Number of clients: {len(self.clients)}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.global_model.parameters())}")
    
    def _create_clients(self) -> List[FederatedClient]:
        """Create federated learning clients."""
        client_loaders = self.data_manager.get_client_loaders()
        clients = []
        
        for i, loader in enumerate(client_loaders):
            client_model = copy.deepcopy(self.global_model)
            client = FederatedClient(
                client_id=i,
                model=client_model,
                data_loader=loader,
                learning_rate=self.config.model.learning_rate,
                local_epochs=self.config.model.local_epochs
            )
            clients.append(client)
        
        return clients
    
    def start_experiment(self, experiment_name: str, description: str = "") -> str:
        """Start a new federated learning experiment."""
        # Create experiment record
        experiment_id = self.db.create_experiment(
            name=experiment_name,
            description=description,
            config=self.config.to_dict()
        )
        
        self.current_experiment_id = experiment_id
        
        # Save client data distribution
        client_data_info = self.data_manager.get_client_data_info()
        client_data = [
            ClientData(
                client_id=info["client_id"],
                experiment_id=experiment_id,
                data_size=info["data_size"],
                class_distribution=info["class_distribution"],
                iid=self.config.data.iid
            )
            for info in client_data_info
        ]
        self.db.save_client_data(experiment_id, client_data)
        
        self.logger.info(f"Started experiment: {experiment_name} (ID: {experiment_id})")
        return experiment_id
    
    def run_federated_training(self, num_rounds: Optional[int] = None) -> Dict[str, Any]:
        """
        Run federated learning training.
        
        Args:
            num_rounds: Number of training rounds (uses config if None)
            
        Returns:
            Training results summary
        """
        if not self.current_experiment_id:
            raise ValueError("No active experiment. Call start_experiment() first.")
        
        num_rounds = num_rounds or self.config.training.num_rounds
        test_loader = self.data_manager.get_test_loader()
        
        self.logger.info(f"Starting federated training for {num_rounds} rounds")
        
        with TrainingTimer("Federated Learning Training"):
            for round_num in range(num_rounds):
                self.server.start_new_round()
                
                # Client training phase
                client_updates = []
                round_metrics = []
                
                for client in self.clients:
                    # Update client with global model
                    client.update_model(self.global_model.state_dict())
                    
                    # Train client locally
                    with TrainingTimer(f"Client {client.client_id} training"):
                        update = client.train_local()
                        client_updates.append(update)
                    
                    # Log client metrics
                    client_metrics = TrainingMetrics(
                        round_number=round_num,
                        client_id=client.client_id,
                        accuracy=update["metrics"]["accuracy"],
                        loss=update["metrics"]["loss"],
                        samples_trained=update["metrics"]["samples_trained"],
                        training_time=update["metrics"].get("training_time", 0.0)
                    )
                    self.metrics_tracker.log_client_metrics(client_metrics)
                    round_metrics.append(client_metrics)
                
                # Server aggregation phase
                with TrainingTimer("Model aggregation"):
                    aggregated_state = self.server.aggregate_models(client_updates)
                    self.server.update_global_model(aggregated_state)
                
                # Global model evaluation
                global_eval = self.server.evaluate_global_model(test_loader)
                
                # Log global metrics
                global_metrics = TrainingMetrics(
                    round_number=round_num,
                    accuracy=global_eval["accuracy"],
                    loss=global_eval["loss"],
                    samples_trained=sum(update["metrics"]["samples_trained"] for update in client_updates)
                )
                self.metrics_tracker.log_global_metrics(global_metrics)
                
                # Save model checkpoint
                checkpoint_id = self.db.save_model_checkpoint(
                    experiment_id=self.current_experiment_id,
                    round_number=round_num,
                    model_state=self.global_model.state_dict(),
                    metrics=global_eval
                )
                
                # Save metrics to database
                all_metrics = [asdict(m) for m in round_metrics + [global_metrics]]
                self.db.save_training_metrics(self.current_experiment_id, all_metrics)
                
                # Log progress
                self.logger.info(f"Round {round_num + 1}/{num_rounds} completed")
                self.logger.info(f"Global accuracy: {global_eval['accuracy']:.4f}")
                self.logger.info(f"Global loss: {global_eval['loss']:.4f}")
                
                # Save model if configured
                if self.config.training.save_model and (round_num + 1) % self.config.training.log_interval == 0:
                    self._save_model_checkpoint(round_num)
        
        # Complete experiment
        final_results = self.server.get_training_summary()
        self.db.update_experiment_status(
            experiment_id=self.current_experiment_id,
            status="completed",
            results=final_results
        )
        
        self.logger.info("Federated training completed successfully")
        return final_results
    
    def _save_model_checkpoint(self, round_num: int):
        """Save model checkpoint to disk."""
        model_dir = Path(self.config.training.model_save_path)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint_path = model_dir / f"model_round_{round_num}.pth"
        torch.save({
            'model_state_dict': self.global_model.state_dict(),
            'round_number': round_num,
            'config': self.config.to_dict()
        }, checkpoint_path)
        
        self.logger.info(f"Model checkpoint saved: {checkpoint_path}")
    
    def evaluate_model(self, test_loader: Optional[torch.utils.data.DataLoader] = None) -> Dict[str, float]:
        """Evaluate the current global model."""
        if test_loader is None:
            test_loader = self.data_manager.get_test_loader()
        
        return self.server.evaluate_global_model(test_loader)
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of current training progress."""
        return self.server.get_training_summary()
    
    def get_client_info(self) -> List[Dict[str, Any]]:
        """Get information about all clients."""
        return [client.get_model_info() for client in self.clients]
    
    def get_experiment_history(self) -> List[Dict[str, Any]]:
        """Get history of all experiments."""
        experiments = self.db.get_experiments()
        return [asdict(exp) for exp in experiments]
