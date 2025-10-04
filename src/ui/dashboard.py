"""
Interactive dashboard for federated learning monitoring.
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import json
import threading
import time
from datetime import datetime
from typing import Dict, Any, List, Optional
import logging

from ..database import MockDatabase
from ..utils import MetricsTracker


class FederatedLearningDashboard:
    """Interactive dashboard for monitoring federated learning training."""
    
    def __init__(self, db: MockDatabase, metrics_tracker: MetricsTracker, 
                 port: int = 8050, update_interval: int = 1000):
        self.db = db
        self.metrics_tracker = metrics_tracker
        self.port = port
        self.update_interval = update_interval
        
        self.app = dash.Dash(__name__)
        self.logger = logging.getLogger("Dashboard")
        
        self._setup_layout()
        self._setup_callbacks()
        
        # Data cache for performance
        self._data_cache = {}
        self._cache_timestamp = 0
        self._cache_duration = 5  # seconds
    
    def _setup_layout(self):
        """Set up the dashboard layout."""
        self.app.layout = html.Div([
            html.H1("🌐 Federated Learning Dashboard", 
                   style={'textAlign': 'center', 'marginBottom': '30px'}),
            
            # Control panel
            html.Div([
                html.Div([
                    html.Label("Experiment:"),
                    dcc.Dropdown(
                        id='experiment-dropdown',
                        placeholder="Select experiment...",
                        style={'width': '300px'}
                    )
                ], style={'display': 'inline-block', 'marginRight': '20px'}),
                
                html.Div([
                    html.Button("🔄 Refresh", id='refresh-button', 
                              style={'marginRight': '10px'}),
                    html.Button("📊 Auto-refresh", id='auto-refresh-button')
                ], style={'display': 'inline-block'})
            ], style={'textAlign': 'center', 'marginBottom': '30px'}),
            
            # Status indicators
            html.Div([
                html.Div(id='status-cards', style={'display': 'flex', 'justifyContent': 'center'})
            ], style={'marginBottom': '30px'}),
            
            # Main content tabs
            dcc.Tabs(id='main-tabs', value='overview', children=[
                dcc.Tab(label='📈 Overview', value='overview'),
                dcc.Tab(label='🎯 Training Progress', value='training'),
                dcc.Tab(label='👥 Client Analysis', value='clients'),
                dcc.Tab(label='📊 Model Performance', value='performance'),
                dcc.Tab(label='⚙️ Configuration', value='config')
            ]),
            
            html.Div(id='tab-content'),
            
            # Auto-refresh interval
            dcc.Interval(
                id='interval-component',
                interval=self.update_interval,
                n_intervals=0
            ),
            
            # Store for caching
            dcc.Store(id='data-store')
        ])
    
    def _setup_callbacks(self):
        """Set up dashboard callbacks."""
        
        @self.app.callback(
            [Output('experiment-dropdown', 'options'),
             Output('experiment-dropdown', 'value')],
            [Input('refresh-button', 'n_clicks'),
             Input('interval-component', 'n_intervals')]
        )
        def update_experiment_dropdown(n_clicks, n_intervals):
            """Update experiment dropdown with available experiments."""
            experiments = self.db.get_experiments()
            options = [{'label': f"{exp.name} ({exp.status})", 'value': exp.experiment_id} 
                      for exp in experiments]
            
            # Keep current selection if still valid
            current_value = dash.callback_context.triggered[0]['prop_id'].split('.')[0]
            if current_value == 'interval-component':
                return options, dash.no_update
            
            return options, options[0]['value'] if options else None
        
        @self.app.callback(
            Output('status-cards', 'children'),
            [Input('experiment-dropdown', 'value'),
             Input('interval-component', 'n_intervals')]
        )
        def update_status_cards(experiment_id, n_intervals):
            """Update status cards with experiment information."""
            if not experiment_id:
                return []
            
            experiment = self.db.get_experiment(experiment_id)
            if not experiment:
                return []
            
            stats = self.db.get_database_stats()
            
            cards = [
                html.Div([
                    html.H3(experiment.status.title(), style={'margin': '0', 'color': 'green' if experiment.status == 'completed' else 'orange'}),
                    html.P("Status", style={'margin': '0', 'fontSize': '12px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'margin': '10px', 
                         'border': '1px solid #ddd', 'borderRadius': '5px', 'minWidth': '120px'}),
                
                html.Div([
                    html.H3(f"{len(self.metrics_tracker.global_metrics)}", style={'margin': '0', 'color': 'blue'}),
                    html.P("Rounds", style={'margin': '0', 'fontSize': '12px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'margin': '10px',
                         'border': '1px solid #ddd', 'borderRadius': '5px', 'minWidth': '120px'}),
                
                html.Div([
                    html.H3(f"{stats['total_clients']}", style={'margin': '0', 'color': 'purple'}),
                    html.P("Clients", style={'margin': '0', 'fontSize': '12px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'margin': '10px',
                         'border': '1px solid #ddd', 'borderRadius': '5px', 'minWidth': '120px'}),
                
                html.Div([
                    html.H3(f"{self.metrics_tracker.get_summary_stats().get('latest_accuracy', 0):.1%}", 
                           style={'margin': '0', 'color': 'green'}),
                    html.P("Latest Accuracy", style={'margin': '0', 'fontSize': '12px'})
                ], style={'textAlign': 'center', 'padding': '20px', 'margin': '10px',
                         'border': '1px solid #ddd', 'borderRadius': '5px', 'minWidth': '120px'})
            ]
            
            return cards
        
        @self.app.callback(
            Output('tab-content', 'children'),
            [Input('main-tabs', 'value'),
             Input('experiment-dropdown', 'value')]
        )
        def render_tab_content(active_tab, experiment_id):
            """Render content based on selected tab."""
            if not experiment_id:
                return html.Div("Please select an experiment to view details.")
            
            if active_tab == 'overview':
                return self._render_overview_tab(experiment_id)
            elif active_tab == 'training':
                return self._render_training_tab(experiment_id)
            elif active_tab == 'clients':
                return self._render_clients_tab(experiment_id)
            elif active_tab == 'performance':
                return self._render_performance_tab(experiment_id)
            elif active_tab == 'config':
                return self._render_config_tab(experiment_id)
            
            return html.Div("Tab content not implemented.")
    
    def _render_overview_tab(self, experiment_id: str) -> html.Div:
        """Render overview tab content."""
        experiment = self.db.get_experiment(experiment_id)
        if not experiment:
            return html.Div("Experiment not found.")
        
        # Create overview charts
        metrics = self.db.get_experiment_metrics(experiment_id)
        if not metrics:
            return html.Div("No metrics available for this experiment.")
        
        df = pd.DataFrame(metrics)
        
        # Global accuracy over rounds
        global_metrics = df[df['client_id'].isna()]
        accuracy_fig = px.line(global_metrics, x='round_number', y='accuracy',
                              title='Global Model Accuracy Over Rounds',
                              labels={'round_number': 'Round', 'accuracy': 'Accuracy'})
        
        # Loss over rounds
        loss_fig = px.line(global_metrics, x='round_number', y='loss',
                          title='Global Model Loss Over Rounds',
                          labels={'round_number': 'Round', 'loss': 'Loss'})
        
        return html.Div([
            html.H3("📊 Experiment Overview"),
            html.Div([
                html.Div([
                    dcc.Graph(figure=accuracy_fig)
                ], style={'width': '48%', 'display': 'inline-block'}),
                
                html.Div([
                    dcc.Graph(figure=loss_fig)
                ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '4%'})
            ]),
            
            html.Hr(),
            
            html.Div([
                html.H4("Experiment Details"),
                html.P(f"Name: {experiment.name}"),
                html.P(f"Description: {experiment.description}"),
                html.P(f"Status: {experiment.status}"),
                html.P(f"Created: {experiment.created_at}"),
                html.P(f"Completed: {experiment.completed_at or 'N/A'}")
            ])
        ])
    
    def _render_training_tab(self, experiment_id: str) -> html.Div:
        """Render training progress tab content."""
        metrics = self.db.get_experiment_metrics(experiment_id)
        if not metrics:
            return html.Div("No training metrics available.")
        
        df = pd.DataFrame(metrics)
        
        # Client accuracy comparison
        client_metrics = df[df['client_id'].notna()]
        if not client_metrics.empty:
            client_fig = px.line(client_metrics, x='round_number', y='accuracy',
                                color='client_id', title='Client Accuracy Comparison',
                                labels={'round_number': 'Round', 'accuracy': 'Accuracy'})
        else:
            client_fig = go.Figure()
            client_fig.add_annotation(text="No client metrics available", 
                                    xref="paper", yref="paper", x=0.5, y=0.5)
        
        return html.Div([
            html.H3("🎯 Training Progress"),
            dcc.Graph(figure=client_fig),
            
            html.Hr(),
            
            html.H4("Training Statistics"),
            html.Div(id='training-stats')
        ])
    
    def _render_clients_tab(self, experiment_id: str) -> html.Div:
        """Render client analysis tab content."""
        # This would show client data distribution, participation, etc.
        return html.Div([
            html.H3("👥 Client Analysis"),
            html.P("Client analysis features coming soon...")
        ])
    
    def _render_performance_tab(self, experiment_id: str) -> html.Div:
        """Render model performance tab content."""
        return html.Div([
            html.H3("📊 Model Performance"),
            html.P("Model performance analysis coming soon...")
        ])
    
    def _render_config_tab(self, experiment_id: str) -> html.Div:
        """Render configuration tab content."""
        experiment = self.db.get_experiment(experiment_id)
        if not experiment:
            return html.Div("Experiment not found.")
        
        config_json = json.dumps(experiment.config, indent=2)
        
        return html.Div([
            html.H3("⚙️ Configuration"),
            html.Pre(config_json, style={'backgroundColor': '#f5f5f5', 'padding': '10px'})
        ])
    
    def run(self, debug: bool = False):
        """Run the dashboard."""
        self.logger.info(f"Starting dashboard on port {self.port}")
        self.app.run_server(debug=debug, port=self.port, host='0.0.0.0')
