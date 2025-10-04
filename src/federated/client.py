"""
Federated Learning Client implementation.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, List
import copy
import logging


class FederatedClient:
    """
    Represents a client in the federated learning system.
    """
    
    def __init__(self, client_id: int, model: nn.Module, 
                 data_loader: torch.utils.data.DataLoader,
                 learning_rate: float = 0.001,
                 local_epochs: int = 1):
        self.client_id = client_id
        self.model = model
        self.data_loader = data_loader
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Training history
        self.training_history = {
            "rounds": [],
            "losses": [],
            "accuracies": []
        }
        
        self.logger = logging.getLogger(f"Client-{client_id}")
    
    def train_local(self) -> Dict[str, Any]:
        """
        Train the model locally on client data.
        
        Returns:
            Dict containing model state dict and training metrics
        """
        self.model.train()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        total_loss = 0.0
        correct = 0
        total_samples = 0
        
        for epoch in range(self.local_epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_samples = 0
            
            for batch_idx, (data, target) in enumerate(self.data_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                epoch_correct += pred.eq(target.view_as(pred)).sum().item()
                epoch_samples += len(data)
            
            total_loss += epoch_loss
            correct += epoch_correct
            total_samples += epoch_samples
        
        # Calculate metrics
        avg_loss = total_loss / (self.local_epochs * len(self.data_loader))
        accuracy = correct / total_samples
        
        # Store training metrics
        training_metrics = {
            "loss": avg_loss,
            "accuracy": accuracy,
            "samples_trained": total_samples,
            "epochs": self.local_epochs
        }
        
        self.logger.info(f"Local training completed - Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}")
        
        return {
            "model_state": copy.deepcopy(self.model.state_dict()),
            "metrics": training_metrics,
            "client_id": self.client_id
        }
    
    def update_model(self, global_state_dict: Dict[str, torch.Tensor]):
        """Update client model with global model parameters."""
        self.model.load_state_dict(global_state_dict)
        self.logger.info("Model updated with global parameters")
    
    def evaluate(self, test_loader: torch.utils.data.DataLoader) -> Dict[str, float]:
        """
        Evaluate the client model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        accuracy = correct / total
        avg_loss = test_loss / len(test_loader)
        
        return {
            "accuracy": accuracy,
            "loss": avg_loss,
            "correct": correct,
            "total": total
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the client's model."""
        return {
            "client_id": self.client_id,
            "model_parameters": sum(p.numel() for p in self.model.parameters()),
            "data_size": len(self.data_loader.dataset),
            "device": str(self.device)
        }
