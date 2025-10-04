"""
Federated Learning Server implementation.
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional
import copy
import logging
import numpy as np
from collections import defaultdict


class FederatedServer:
    """
    Central server for federated learning coordination.
    """
    
    def __init__(self, global_model: nn.Module, aggregation_method: str = "fedavg"):
        self.global_model = global_model
        self.aggregation_method = aggregation_method
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Training history
        self.training_history = {
            "rounds": [],
            "global_accuracies": [],
            "global_losses": [],
            "client_metrics": defaultdict(list)
        }
        
        self.logger = logging.getLogger("FederatedServer")
        self.current_round = 0
    
    def aggregate_models(self, client_updates: List[Dict[str, Any]], 
                        client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """
        Aggregate client model updates using specified method.
        
        Args:
            client_updates: List of client updates containing model states and metrics
            client_weights: Optional weights for weighted averaging
            
        Returns:
            Aggregated model state dictionary
        """
        if self.aggregation_method == "fedavg":
            return self._fedavg_aggregation(client_updates, client_weights)
        elif self.aggregation_method == "fedprox":
            return self._fedprox_aggregation(client_updates, client_weights)
        else:
            raise ValueError(f"Unknown aggregation method: {self.aggregation_method}")
    
    def _fedavg_aggregation(self, client_updates: List[Dict[str, Any]], 
                           client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """Federated Averaging aggregation."""
        if not client_updates:
            return self.global_model.state_dict()
        
        # Use data size as weights if not provided
        if client_weights is None:
            client_weights = [update["metrics"]["samples_trained"] for update in client_updates]
        
        # Normalize weights
        total_weight = sum(client_weights)
        client_weights = [w / total_weight for w in client_weights]
        
        # Initialize aggregated state dict
        aggregated_state = copy.deepcopy(client_updates[0]["model_state"])
        
        # Weighted average of parameters
        for key in aggregated_state.keys():
            aggregated_state[key] = torch.zeros_like(aggregated_state[key])
            for i, update in enumerate(client_updates):
                aggregated_state[key] += client_weights[i] * update["model_state"][key]
        
        self.logger.info(f"Aggregated {len(client_updates)} client updates using FedAvg")
        return aggregated_state
    
    def _fedprox_aggregation(self, client_updates: List[Dict[str, Any]], 
                            client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """FedProx aggregation (simplified version)."""
        # For now, implement as FedAvg (can be extended with proximal term)
        return self._fedavg_aggregation(client_updates, client_weights)
    
    def update_global_model(self, aggregated_state: Dict[str, torch.Tensor]):
        """Update global model with aggregated parameters."""
        self.global_model.load_state_dict(aggregated_state)
        self.logger.info("Global model updated with aggregated parameters")
    
    def evaluate_global_model(self, test_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """
        Evaluate global model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.global_model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        accuracy = correct / total
        avg_loss = test_loss / len(test_loader)
        
        metrics = {
            "accuracy": accuracy,
            "loss": avg_loss,
            "correct": correct,
            "total": total
        }
        
        # Store in history
        self.training_history["rounds"].append(self.current_round)
        self.training_history["global_accuracies"].append(accuracy)
        self.training_history["global_losses"].append(avg_loss)
        
        self.logger.info(f"Global model evaluation - Accuracy: {accuracy:.4f}, Loss: {avg_loss:.4f}")
        return metrics
    
    def start_new_round(self):
        """Start a new federated learning round."""
        self.current_round += 1
        self.logger.info(f"Starting federated learning round {self.current_round}")
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training progress."""
        if not self.training_history["rounds"]:
            return {"message": "No training rounds completed yet"}
        
        latest_round = self.training_history["rounds"][-1]
        latest_accuracy = self.training_history["global_accuracies"][-1]
        latest_loss = self.training_history["global_losses"][-1]
        
        return {
            "current_round": latest_round,
            "total_rounds": len(self.training_history["rounds"]),
            "latest_accuracy": latest_accuracy,
            "latest_loss": latest_loss,
            "best_accuracy": max(self.training_history["global_accuracies"]) if self.training_history["global_accuracies"] else 0,
            "training_progress": {
                "rounds": self.training_history["rounds"],
                "accuracies": self.training_history["global_accuracies"],
                "losses": self.training_history["global_losses"]
            }
        }
