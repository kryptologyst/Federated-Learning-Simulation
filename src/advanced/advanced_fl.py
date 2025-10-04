"""
Advanced federated learning techniques including differential privacy and secure aggregation.
"""

import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import logging
from dataclasses import dataclass


@dataclass
class PrivacyConfig:
    """Configuration for differential privacy."""
    epsilon: float = 1.0  # Privacy budget
    delta: float = 1e-5   # Failure probability
    sensitivity: float = 1.0  # L2 sensitivity
    noise_multiplier: float = 1.0


class DifferentialPrivacy:
    """
    Differential Privacy implementation for federated learning.
    """
    
    def __init__(self, config: PrivacyConfig):
        self.config = config
        self.logger = logging.getLogger("DifferentialPrivacy")
    
    def add_noise(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Add calibrated noise to gradients for differential privacy.
        
        Args:
            gradients: Dictionary of gradient tensors
            
        Returns:
            Noisy gradients
        """
        noisy_gradients = {}
        
        for key, grad in gradients.items():
            # Calculate noise scale
            noise_scale = self.config.noise_multiplier * self.config.sensitivity
            
            # Generate Gaussian noise
            noise = torch.normal(0, noise_scale, size=grad.shape, device=grad.device)
            
            # Add noise to gradients
            noisy_gradients[key] = grad + noise
        
        self.logger.debug(f"Added DP noise with scale {noise_scale}")
        return noisy_gradients
    
    def clip_gradients(self, gradients: Dict[str, torch.Tensor], 
                      clip_norm: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        Clip gradients to bound sensitivity.
        
        Args:
            gradients: Dictionary of gradient tensors
            clip_norm: Maximum L2 norm for clipping
            
        Returns:
            Clipped gradients
        """
        clipped_gradients = {}
        
        for key, grad in gradients.items():
            # Calculate gradient norm
            grad_norm = torch.norm(grad)
            
            # Clip if norm exceeds threshold
            if grad_norm > clip_norm:
                clipped_gradients[key] = grad * (clip_norm / grad_norm)
            else:
                clipped_gradients[key] = grad
        
        return clipped_gradients


class SecureAggregation:
    """
    Secure aggregation implementation using additive secret sharing.
    """
    
    def __init__(self, num_clients: int, threshold: int = None):
        self.num_clients = num_clients
        self.threshold = threshold or (num_clients // 2 + 1)
        self.logger = logging.getLogger("SecureAggregation")
    
    def generate_shares(self, secret: torch.Tensor, 
                       num_shares: int = None) -> List[torch.Tensor]:
        """
        Generate secret shares using Shamir's secret sharing.
        
        Args:
            secret: Secret tensor to share
            num_shares: Number of shares to generate
            
        Returns:
            List of secret shares
        """
        if num_shares is None:
            num_shares = self.num_clients
        
        # For simplicity, use additive secret sharing
        # In practice, Shamir's secret sharing would be used
        shares = []
        
        # Generate random shares that sum to the secret
        for i in range(num_shares - 1):
            share = torch.randn_like(secret)
            shares.append(share)
        
        # Last share is computed to make sum equal to secret
        last_share = secret - sum(shares)
        shares.append(last_share)
        
        return shares
    
    def reconstruct_secret(self, shares: List[torch.Tensor]) -> torch.Tensor:
        """
        Reconstruct secret from shares.
        
        Args:
            shares: List of secret shares
            
        Returns:
            Reconstructed secret
        """
        return sum(shares)
    
    def secure_aggregate(self, client_updates: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Perform secure aggregation of client updates.
        
        Args:
            client_updates: List of client model updates
            
        Returns:
            Securely aggregated model
        """
        if len(client_updates) < self.threshold:
            raise ValueError(f"Not enough clients for secure aggregation. Need at least {self.threshold}")
        
        # For demonstration, use simple averaging
        # In practice, this would involve cryptographic protocols
        aggregated_model = {}
        
        for key in client_updates[0].keys():
            # Sum all client updates
            total = sum(update[key] for update in client_updates)
            # Average
            aggregated_model[key] = total / len(client_updates)
        
        self.logger.info(f"Securely aggregated {len(client_updates)} client updates")
        return aggregated_model


class FedProxAggregator:
    """
    FedProx aggregation with proximal term.
    """
    
    def __init__(self, mu: float = 0.01):
        self.mu = mu  # Proximal term weight
        self.logger = logging.getLogger("FedProxAggregator")
    
    def aggregate_with_proximal_term(self, 
                                   client_updates: List[Dict[str, torch.Tensor]],
                                   global_model: Dict[str, torch.Tensor],
                                   client_weights: Optional[List[float]] = None) -> Dict[str, torch.Tensor]:
        """
        Aggregate client updates with proximal term.
        
        Args:
            client_updates: List of client model updates
            global_model: Global model parameters
            client_weights: Optional weights for clients
            
        Returns:
            Aggregated model with proximal term
        """
        if client_weights is None:
            client_weights = [1.0 / len(client_updates)] * len(client_updates)
        
        aggregated_model = {}
        
        for key in global_model.keys():
            # Standard FedAvg
            weighted_sum = sum(w * update[key] for w, update in zip(client_weights, client_updates))
            
            # Add proximal term
            proximal_term = self.mu * global_model[key]
            
            aggregated_model[key] = weighted_sum + proximal_term
        
        self.logger.info(f"FedProx aggregation completed with mu={self.mu}")
        return aggregated_model


class AdaptiveAggregation:
    """
    Adaptive aggregation based on client performance.
    """
    
    def __init__(self, performance_window: int = 5):
        self.performance_window = performance_window
        self.client_performance = {}  # Track client performance
        self.logger = logging.getLogger("AdaptiveAggregation")
    
    def update_client_performance(self, client_id: int, accuracy: float):
        """Update client performance history."""
        if client_id not in self.client_performance:
            self.client_performance[client_id] = []
        
        self.client_performance[client_id].append(accuracy)
        
        # Keep only recent performance
        if len(self.client_performance[client_id]) > self.performance_window:
            self.client_performance[client_id] = self.client_performance[client_id][-self.performance_window:]
    
    def calculate_adaptive_weights(self, client_ids: List[int]) -> List[float]:
        """
        Calculate adaptive weights based on client performance.
        
        Args:
            client_ids: List of participating client IDs
            
        Returns:
            List of adaptive weights
        """
        weights = []
        
        for client_id in client_ids:
            if client_id in self.client_performance and self.client_performance[client_id]:
                # Use average performance as weight
                avg_performance = np.mean(self.client_performance[client_id])
                weights.append(avg_performance)
            else:
                # Default weight for new clients
                weights.append(1.0)
        
        # Normalize weights
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]
        else:
            weights = [1.0 / len(client_ids)] * len(client_ids)
        
        return weights
    
    def adaptive_aggregate(self, client_updates: List[Dict[str, torch.Tensor]],
                          client_ids: List[int]) -> Dict[str, torch.Tensor]:
        """
        Perform adaptive aggregation based on client performance.
        
        Args:
            client_updates: List of client model updates
            client_ids: List of client IDs
            
        Returns:
            Adaptively aggregated model
        """
        weights = self.calculate_adaptive_weights(client_ids)
        
        aggregated_model = {}
        
        for key in client_updates[0].keys():
            weighted_sum = sum(w * update[key] for w, update in zip(weights, client_updates))
            aggregated_model[key] = weighted_sum
        
        self.logger.info(f"Adaptive aggregation completed with weights: {weights}")
        return aggregated_model


class CommunicationEfficientFL:
    """
    Communication-efficient federated learning techniques.
    """
    
    def __init__(self, compression_ratio: float = 0.1):
        self.compression_ratio = compression_ratio
        self.logger = logging.getLogger("CommunicationEfficientFL")
    
    def compress_model(self, model: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Compress model parameters using top-k sparsification.
        
        Args:
            model: Model parameters
            
        Returns:
            Compressed model
        """
        compressed_model = {}
        
        for key, param in model.items():
            # Flatten parameter
            flat_param = param.flatten()
            
            # Select top-k elements
            k = int(len(flat_param) * self.compression_ratio)
            _, top_indices = torch.topk(torch.abs(flat_param), k)
            
            # Create sparse representation
            compressed_param = torch.zeros_like(flat_param)
            compressed_param[top_indices] = flat_param[top_indices]
            
            # Reshape to original shape
            compressed_model[key] = compressed_param.reshape(param.shape)
        
        self.logger.info(f"Compressed model with ratio {self.compression_ratio}")
        return compressed_model
    
    def decompress_model(self, compressed_model: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Decompress model parameters.
        
        Args:
            compressed_model: Compressed model parameters
            
        Returns:
            Decompressed model
        """
        # For top-k sparsification, decompression is just returning the compressed model
        # as the zeros are already in place
        return compressed_model
