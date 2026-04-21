import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class GRUModel(nn.Module):
    """
    GRU-based model for regression tasks.
    
    GRU (Gated Recurrent Unit) is a type of recurrent neural network that can
    effectively capture sequential dependencies in data. It uses gating mechanisms
    to control information flow, similar to LSTM but with fewer parameters.
    """
    def __init__(self, input_dim, output_dim, hidden_dim=128, num_layers=3, 
                 dropout=0.2, bidirectional=True):
        """
        Initialize the GRU model.
        
        Args:
            input_dim: Number of input features
            output_dim: Number of output features
            hidden_dim: Hidden dimension of GRU layers
            num_layers: Number of GRU layers
            dropout: Dropout probability for regularization
            bidirectional: Whether to use bidirectional GRU
        """
        super(GRUModel, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # Calculate the actual hidden dimension considering bidirectionality
        self.gru_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Input projection to prepare data for GRU
        self.input_projection = nn.Linear(1, hidden_dim)
        
        # GRU layers - the core sequential processing component
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism for better feature selection
        self.attention = nn.Sequential(
            nn.Linear(self.gru_output_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Final regression layers
        self.regression_head = nn.Sequential(
            nn.Linear(self.gru_output_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim)
        )
        
        # Alternative: Direct mapping from input features
        self.direct_mapping = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim)
        )
        
        # Combination layer to merge GRU and direct features
        self.combination = nn.Sequential(
            nn.Linear(output_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, output_dim)
        )
        
        # Layer normalization for stable training
        self.layer_norm = nn.LayerNorm(self.gru_output_dim)
        
    def forward(self, x):
        """
        Forward pass through the GRU model.
        
        Args:
            x: Input tensor of shape [batch_size, input_dim]
            
        Returns:
            Output tensor of shape [batch_size, output_dim]
        """
        batch_size, input_dim = x.size()
        
        # Path 1: Sequential processing with GRU
        # Reshape input for sequence processing: [batch_size, seq_len, features]
        # We treat each feature as a time step in the sequence
        x_seq = x.unsqueeze(-1)  # [batch_size, input_dim, 1]
        
        # Project input features
        x_proj = self.input_projection(x_seq)  # [batch_size, input_dim, hidden_dim]
        
        # Pass through GRU layers
        gru_output, hidden = self.gru(x_proj)  # [batch_size, input_dim, gru_output_dim]
        
        # Apply layer normalization
        gru_output = self.layer_norm(gru_output)
        
        # Apply attention mechanism to focus on important time steps
        attention_weights = self.attention(gru_output)  # [batch_size, input_dim, 1]
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Weighted aggregation using attention
        context_vector = torch.sum(gru_output * attention_weights, dim=1)  # [batch_size, gru_output_dim]
        
        # Generate output from GRU path
        gru_output_final = self.regression_head(context_vector)
        
        # Path 2: Direct mapping from input features
        direct_output = self.direct_mapping(x)
        
        # Combine both paths
        combined_features = torch.cat([gru_output_final, direct_output], dim=1)
        final_output = self.combination(combined_features)
        
        return final_output


class RayPredictor:
    """
    GRU model wrapper for predicting realistic ray data from ideal data.
    
    This class provides a consistent interface similar to the original XGBoost version,
    making it easy to switch between different model architectures while maintaining
    the same training and evaluation pipeline.
    """
    def __init__(self, input_dim, output_dim, device='cpu'):
        """
        Initialize the GRU-based ray predictor.
        
        Args:
            input_dim: Number of input features
            output_dim: Number of output features
            device: Computing device ('cpu' or 'cuda')
        """
        self.device = device
        self.model = GRUModel(input_dim, output_dim).to(device)
        
        # Initialize optimizer and loss function
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        self.criterion = nn.MSELoss()
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
    def to(self, device):
        """Move model to specified device."""
        self.device = device
        self.model = self.model.to(device)
        return self
    
    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
        return self
    
    def train(self):
        """Set model to training mode."""
        self.model.train()
        return self
    
    def state_dict(self):
        """Return model state dictionary."""
        return self.model.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load model state dictionary."""
        self.model.load_state_dict(state_dict)
    
    def __call__(self, X):
        """
        Make predictions with the model.
        
        Args:
            X: Input features (numpy array or torch tensor)
            
        Returns:
            Predictions as numpy array
        """
        self.model.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                X = torch.FloatTensor(X).to(self.device)
            elif not isinstance(X, torch.Tensor):
                X = torch.FloatTensor(X).to(self.device)
            else:
                X = X.to(self.device)
            
            predictions = self.model(X)
            return predictions.cpu().numpy()


class RayDataProcessor:
    def __init__(self, ideal_dir, realistic_dir):
        """
        Initialize the processor with paths to ideal and realistic data folders.
        
        Args:
            ideal_dir: Path to directory containing ideal data files
            realistic_dir: Path to directory containing realistic data files
        """
        self.ideal_dir = ideal_dir
        self.realistic_dir = realistic_dir
        
        # Predefined test files - these will be excluded from training and validation
        self.test_files = [
            "2015-09-27T150500_z_stats.txt",
            "a2_2016-04-21T114700_z_stats.txt", 
            "2014-07-17T054500_z_stats.txt",
            "a3_2014-10-01T112000_z_stats.txt",
            "a1_2014-09-03T160908_z_stats.txt"
        ]
        
        # Get all file names from the ideal directory
        all_files = os.listdir(ideal_dir)
        
        # Extract only y-direction files (every 3rd file starting from index 1)
        all_y_files = [all_files[i] for i in range(2, len(all_files), 3)]
        
        # Separate training files from test files
        available_files = [f for f in all_y_files if f not in self.test_files]
        
        # Split available files into training (80%) and validation (20%) files
        train_files, val_files = train_test_split(
            available_files, 
            test_size=0.2, 
            random_state=42
        )
        
        self.train_files = train_files
        self.val_files = val_files
        
        print(f"Total y-direction files found: {len(all_y_files)}")
        print(f"Available files for training/validation: {len(available_files)}")
        print(f"Training files: {len(self.train_files)}")
        print(f"Validation files: {len(self.val_files)}")
        print(f"Test files: {len(self.test_files)}")
        print(f"Test files: {self.test_files}")
        
        # Initialize data containers
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        # Set device - use GPU if available for better performance
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
    
    def read_data_file(self, file_path):
        """
        Read data from a text file and organize it into alpha, beta, location, and state values.
        
        The file format alternates between these four types of measurements,
        creating a structured pattern that we parse systematically.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            Dictionary containing lists of alpha, beta, location, and state values
        """
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Initialize data containers
        data = {
            'alpha': [],
            'beta': [],
            'location': [],
            'state': []
        }
        
        # Process each line based on its position
        for i, line in enumerate(lines):
            mod = i % 4
            value = float(line.strip())
            
            if mod == 0:  # 1st line and every 4th line from 1st (1, 5, 9, 13, ...)
                data['alpha'].append(value)
            elif mod == 1:  # 2nd line and every 4th line from 2nd (2, 6, 10, 14, ...)
                data['beta'].append(value)
            elif mod == 2:  # 3rd line and every 4th line from 3rd (3, 7, 11, 15, ...)
                data['location'].append(value)
            elif mod == 3:  # 4th line and every 4th line from 4th (4, 8, 12, 16, ...)
                data['state'].append(value)
        
        return data
    
    def load_data(self):
        """
        Load data from ideal and realistic files and prepare training, validation, and test data.
        
        This method handles the complete data pipeline: loading files, organizing features,
        and preparing the data for training the GRU model.
        """
        # Load training data
        X_train_data = []
        y_train_data = []
        
        print("Loading training data...")
        for filename in self.train_files:
            ideal_file_path = os.path.join(self.ideal_dir, filename)
            realistic_file_path = os.path.join(self.realistic_dir, filename)
            
            # Check if both files exist
            if os.path.exists(ideal_file_path) and os.path.exists(realistic_file_path):
                # Read data from both files
                ideal_data = self.read_data_file(ideal_file_path)
                realistic_data = self.read_data_file(realistic_file_path)
                
                # Convert dictionary to flat array for each file
                ideal_features = []
                realistic_features = []
                
                for key in ['alpha', 'beta', 'location', 'state']:
                    ideal_features.extend(ideal_data[key])
                    realistic_features.extend(realistic_data[key])
                
                X_train_data.append(ideal_features)
                y_train_data.append(realistic_features)
        
        # Load validation data
        X_val_data = []
        y_val_data = []
        
        print("Loading validation data...")
        for filename in self.val_files:
            ideal_file_path = os.path.join(self.ideal_dir, filename)
            realistic_file_path = os.path.join(self.realistic_dir, filename)
            
            # Check if both files exist
            if os.path.exists(ideal_file_path) and os.path.exists(realistic_file_path):
                # Read data from both files
                ideal_data = self.read_data_file(ideal_file_path)
                realistic_data = self.read_data_file(realistic_file_path)
                
                # Convert dictionary to flat array for each file
                ideal_features = []
                realistic_features = []
                
                for key in ['alpha', 'beta', 'location', 'state']:
                    ideal_features.extend(ideal_data[key])
                    realistic_features.extend(realistic_data[key])
                
                X_val_data.append(ideal_features)
                y_val_data.append(realistic_features)
        
        # Convert to numpy arrays
        self.X_train = np.array(X_train_data)
        self.y_train = np.array(y_train_data)
        self.X_val = np.array(X_val_data)
        self.y_val = np.array(y_val_data)
        
        # Load test data
        print("Loading test data...")
        X_test_data = []
        y_test_data = []
        
        for filename in self.test_files:
            ideal_file_path = os.path.join(self.ideal_dir, filename)
            realistic_file_path = os.path.join(self.realistic_dir, filename)
            
            # Check if both files exist
            if os.path.exists(ideal_file_path) and os.path.exists(realistic_file_path):
                # Read data from both files
                ideal_data = self.read_data_file(ideal_file_path)
                realistic_data = self.read_data_file(realistic_file_path)
                
                # Convert dictionary to flat array for each file
                ideal_features = []
                realistic_features = []
                
                for key in ['alpha', 'beta', 'location', 'state']:
                    ideal_features.extend(ideal_data[key])
                    realistic_features.extend(realistic_data[key])
                
                X_test_data.append(ideal_features)
                y_test_data.append(realistic_features)
            else:
                print(f"Warning: Test file {filename} not found in both directories")
        
        # Convert test data to numpy arrays
        if X_test_data:
            self.X_test = np.array(X_test_data)
            self.y_test = np.array(y_test_data)
        else:
            raise ValueError("No test files found!")
        
        # Scale the data - important for neural network training
        print("Scaling data...")
        self.X_train = self.scaler_X.fit_transform(self.X_train)
        self.X_val = self.scaler_X.transform(self.X_val)
        self.X_test = self.scaler_X.transform(self.X_test)
        
        self.y_train = self.scaler_y.fit_transform(self.y_train)
        self.y_val = self.scaler_y.transform(self.y_val)
        self.y_test = self.scaler_y.transform(self.y_test)
        
        print(f"Data loaded:")
        print(f"  Training samples: {len(self.X_train)}")
        print(f"  Validation samples: {len(self.X_val)}")
        print(f"  Test samples: {len(self.X_test)}")
        print(f"  Feature dimensions: {self.X_train.shape[1]}")
        print(f"  Output dimensions: {self.y_train.shape[1]}")
    
    def build_model(self):
        """
        Build a GRU model for the prediction task.
        
        This creates the GRU architecture specifically tuned for our
        ray prediction regression problem.
        """
        # Get input and output dimensions
        input_dim = self.X_train.shape[1]
        output_dim = self.y_train.shape[1]
        
        # Create GRU model with optimized hyperparameters
        self.model = RayPredictor(input_dim, output_dim, device=self.device)
        
        print(f"GRU model built successfully with:")
        print(f"  Input dim: {input_dim}")
        print(f"  Output dim: {output_dim}")
        print(f"  Device: {self.device}")
        print(f"  Total parameters: {sum(p.numel() for p in self.model.model.parameters()):,}")
    
    def train_model(self, epochs=150, batch_size=32):
        """
        Train the GRU model with the prepared data.
        
        This method implements the full training loop with proper batch processing,
        validation monitoring, and learning rate scheduling.
        
        Args:
            epochs: Number of training epochs
            batch_size: Batch size for training
            
        Returns:
            Training history dictionary with loss and metrics
        """
        if self.model is None:
            self.build_model()
        
        # Convert data to PyTorch tensors
        X_train_tensor = torch.FloatTensor(self.X_train).to(self.device)
        y_train_tensor = torch.FloatTensor(self.y_train).to(self.device)
        X_val_tensor = torch.FloatTensor(self.X_val).to(self.device)
        y_val_tensor = torch.FloatTensor(self.y_val).to(self.device)
        
        # Create data loaders for efficient batch processing
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Initialize training history
        history = {
            'loss': [],
            'val_loss': [],
            'mae': [],
            'val_mae': []
        }
        
        print(f"Starting GRU training for {epochs} epochs...")
        
        best_val_loss = float('inf')
        patience_counter = 0
        patience = 20
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            train_mae = 0
            num_train_batches = 0
            
            for batch_X, batch_y in train_loader:
                # Zero gradients
                self.model.optimizer.zero_grad()
                
                # Forward pass
                predictions = self.model.model(batch_X)
                
                # Calculate loss
                loss = self.model.criterion(predictions, batch_y)
                
                # Backward pass and optimization
                loss.backward()
                
                # Gradient clipping for stable training
                torch.nn.utils.clip_grad_norm_(self.model.model.parameters(), max_norm=1.0)
                
                self.model.optimizer.step()
                
                # Accumulate metrics
                train_loss += loss.item()
                train_mae += F.l1_loss(predictions, batch_y).item()
                num_train_batches += 1
            
            # Validation phase
            self.model.eval()
            val_loss = 0
            val_mae = 0
            num_val_batches = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    predictions = self.model.model(batch_X)
                    loss = self.model.criterion(predictions, batch_y)
                    
                    val_loss += loss.item()
                    val_mae += F.l1_loss(predictions, batch_y).item()
                    num_val_batches += 1
            
            # Calculate average metrics
            avg_train_loss = train_loss / num_train_batches
            avg_val_loss = val_loss / num_val_batches
            avg_train_mae = train_mae / num_train_batches
            avg_val_mae = val_mae / num_val_batches
            
            # Store metrics
            history['loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['mae'].append(avg_train_mae)
            history['val_mae'].append(avg_val_mae)
            
            # Learning rate scheduling
            self.model.scheduler.step(avg_val_loss)
            
            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                # Save best model
                best_model_state = self.model.state_dict().copy()
            else:
                patience_counter += 1
            
            # Print progress every 10 epochs
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - "
                      f"Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, "
                      f"Train MAE: {avg_train_mae:.6f}, Val MAE: {avg_val_mae:.6f}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1} (patience: {patience})")
                break
        
        # Load best model
        self.model.load_state_dict(best_model_state)
        
        print(f"Training complete! Best validation loss: {best_val_loss:.6f}")
        
        return history
    
    def evaluate_model(self):
        """
        Evaluate the model on test data.
        
        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        # Make predictions on test data
        y_pred = self.model(self.X_test)
        
        # Calculate MSE and MAE on scaled data
        mse = np.mean((y_pred - self.y_test) ** 2)
        mae = np.mean(np.abs(y_pred - self.y_test))
        
        # Inverse transform predictions and actual values for other metrics
        y_pred_orig = self.scaler_y.inverse_transform(y_pred)
        y_test_orig = self.scaler_y.inverse_transform(self.y_test)
        
        # Calculate R-squared
        ss_res = np.sum((y_test_orig - y_pred_orig) ** 2)
        ss_tot = np.sum((y_test_orig - np.mean(y_test_orig, axis=0)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Calculate mean absolute percentage error
        mape = np.mean(np.abs((y_test_orig - y_pred_orig) / (y_test_orig + 1e-10))) * 100
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'mape': mape
        }
    
    def predict_realistic_from_ideal(self, ideal_file_path):
        """
        Predict realistic values from an ideal file using the trained GRU model.
        
        Args:
            ideal_file_path: Path to the ideal file
            
        Returns:
            Dictionary containing predicted alpha, beta, location, and state values
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        # Read data from the ideal file
        ideal_data = self.read_data_file(ideal_file_path)
        
        # Convert dictionary to flat array
        ideal_features = []
        for key in ['alpha', 'beta', 'location', 'state']:
            ideal_features.extend(ideal_data[key])
        
        # Reshape for single sample prediction
        ideal_features = np.array([ideal_features])
        
        # Scale features
        ideal_features_scaled = self.scaler_X.transform(ideal_features)
        
        # Make prediction
        prediction_scaled = self.model(ideal_features_scaled)
        
        # Inverse transform prediction
        prediction = self.scaler_y.inverse_transform(prediction_scaled)[0]
        
        # Reshape prediction back to dictionary format
        num_values = len(ideal_data['alpha'])
        predicted_data = {
            'alpha': prediction[:num_values],
            'beta': prediction[num_values:2*num_values],
            'location': prediction[2*num_values:3*num_values],
            'state': prediction[3*num_values:]
        }
        
        return predicted_data
    
    def concordance_correlation_coefficient(self, y_true, y_pred):
        """
        Calculate concordance correlation coefficient.
        
        This metric measures both correlation and agreement between predicted and actual values,
        making it particularly useful for regression evaluation.
        
        Args:
            y_true: Array of actual values
            y_pred: Array of predicted values
            
        Returns:
            float: Concordance correlation coefficient
        """
        # Calculate means
        mean_y_true = np.mean(y_true)
        mean_y_pred = np.mean(y_pred)
        
        # Calculate variances
        var_y_true = np.var(y_true)
        var_y_pred = np.var(y_pred)
        
        # Calculate covariance
        covariance = np.mean((y_true - mean_y_true) * (y_pred - mean_y_pred))
        
        # Calculate concordance correlation coefficient
        numerator = 2 * covariance
        denominator = var_y_true + var_y_pred + (mean_y_true - mean_y_pred) ** 2
        
        return numerator / denominator if denominator != 0 else 0
    
    def save_predictions_to_file(self, ideal_file_path, output_file_path):
        """
        Predict realistic values from an ideal file and save to output file.
        
        Args:
            ideal_file_path: Path to the ideal file
            output_file_path: Path where to save the predictions
        """
        predicted_data = self.predict_realistic_from_ideal(ideal_file_path)
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
        
        # Write predictions to file in the same format as input files
        with open(output_file_path, 'w') as f:
            for i in range(len(predicted_data['alpha'])):
                f.write(f"{predicted_data['alpha'][i]}\n")
                f.write(f"{predicted_data['beta'][i]}\n")
                f.write(f"{predicted_data['location'][i]}\n")
                f.write(f"{predicted_data['state'][i]}\n")
    
    def visualize_validation_files(self):
        """
        Visualize predictions for the validation files with metrics.
        
        This method provides detailed visualization of model performance on validation data,
        helping you understand how well the GRU model generalizes.
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        # Initialize storage for metrics
        categories = ['Alpha', 'Beta', 'Location', 'State']
        all_metrics = {
            category: {
                'pearson_corr': [],
                'concord_corr': [],
                'mae': [],
                'mse': [],
                'r2': []
            } for category in categories
        }
        
        # Process each validation file
        for i, filename in enumerate(self.val_files[:5]):  # Limit to first 5 for display
            print(f"Processing validation file {i+1}/5: {filename}")
            
            ideal_file_path = os.path.join(self.ideal_dir, filename)
            realistic_file_path = os.path.join(self.realistic_dir, filename)
            
            # Check if both files exist
            if not os.path.exists(ideal_file_path) or not os.path.exists(realistic_file_path):
                print(f"Skipping file {filename}: ideal or realistic file not found")
                continue
            
            # Read data from both files
            ideal_data = self.read_data_file(ideal_file_path)
            realistic_data = self.read_data_file(realistic_file_path)
            
            # Convert dictionary to flat array for prediction
            ideal_features = []
            for key in ['alpha', 'beta', 'location', 'state']:
                ideal_features.extend(ideal_data[key])
            
            # Reshape for prediction
            ideal_features = np.array([ideal_features])
            
            # Scale features
            ideal_features_scaled = self.scaler_X.transform(ideal_features)
            
            # Make prediction
            prediction_scaled = self.model(ideal_features_scaled)
            
            # Inverse transform prediction
            prediction = self.scaler_y.inverse_transform(prediction_scaled)[0]
            
            # Determine length of each category
            num_values = len(ideal_data['alpha'])
            
            # Create a figure for this validation file
            plt.figure(figsize=(15, 12))
            plt.suptitle(f'Validation File: {filename}', fontsize=16)
            
            for j, category in enumerate(categories):
                plt.subplot(2, 2, j+1)
                start_idx = j * num_values
                end_idx = (j + 1) * num_values
                
                # Extract the actual and predicted values for this category
                actual = np.array(realistic_data[category.lower()])
                predicted = prediction[start_idx:end_idx]
                
                # Calculate metrics
                pearson_corr = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 and np.std(predicted) > 0 else 0
                concord_corr = self.concordance_correlation_coefficient(actual, predicted)
                mae = mean_absolute_error(actual, predicted)
                mse = mean_squared_error(actual, predicted)
                r2 = r2_score(actual, predicted)
                
                # Store metrics for averaging
                all_metrics[category]['pearson_corr'].append(pearson_corr)
                all_metrics[category]['concord_corr'].append(concord_corr)
                all_metrics[category]['mae'].append(mae)
                all_metrics[category]['mse'].append(mse)
                all_metrics[category]['r2'].append(r2)
                
                # Plot data
                plt.plot(actual, label='Actual', linewidth=2)
                plt.plot(predicted, label='Predicted', linewidth=2, alpha=0.8)
                
                # Add metrics to the plot
                metrics_text = (
                    f"Pearson corr: {pearson_corr:.4f}\n"
                    f"Concord corr: {concord_corr:.4f}\n"
                    f"MAE: {mae:.4f}\n"
                    f"MSE: {mse:.4f}\n"
                    f"R²: {r2:.4f}"
                )
                
                # Position the text box in the upper left corner
                plt.text(0.02, 0.95, metrics_text, transform=plt.gca().transAxes,
                        fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plt.title(f'{category} Comparison')
                plt.xlabel('Index')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
        
        # Calculate and display average validation metrics
        if any(all_metrics['Alpha']['pearson_corr']):  # Check if we have data
            self._plot_average_validation_metrics(all_metrics, categories)
        
        return all_metrics
    
    def _plot_average_validation_metrics(self, all_metrics, categories):
        """
        Plot average validation metrics across validation files.
        """
        print("\n" + "="*70)
        print("AVERAGE VALIDATION METRICS")
        print("="*70)
        
        # Create plots for average validation metrics
        plt.figure(figsize=(15, 10))
        plt.suptitle('Average Validation Performance Metrics', fontsize=16)
        
        # Pearson correlation plot
        plt.subplot(2, 3, 1)
        pearson_values = [np.mean(all_metrics[cat]['pearson_corr']) for cat in categories]
        bars = plt.bar(categories, pearson_values, color=['blue', 'green', 'red', 'purple'])
        plt.axhline(y=np.mean([val for vals in [all_metrics[cat]['pearson_corr'] for cat in categories] for val in vals]), 
                   color='orange', linestyle='--', label='Overall Average')
        plt.title('Average Pearson Correlation')
        plt.ylabel('Correlation Coefficient')
        plt.ylim(0, 1)
        for bar, val in zip(bars, pearson_values):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Concordance correlation plot
        plt.subplot(2, 3, 2)
        concord_values = [np.mean(all_metrics[cat]['concord_corr']) for cat in categories]
        bars = plt.bar(categories, concord_values, color=['blue', 'green', 'red', 'purple'])
        plt.axhline(y=np.mean([val for vals in [all_metrics[cat]['concord_corr'] for cat in categories] for val in vals]), 
                   color='orange', linestyle='--', label='Overall Average')
        plt.title('Average Concordance Correlation')
        plt.ylabel('Correlation Coefficient')
        plt.ylim(0, 1)
        for bar, val in zip(bars, concord_values):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # MAE plot
        plt.subplot(2, 3, 3)
        mae_values = [np.mean(all_metrics[cat]['mae']) for cat in categories]
        bars = plt.bar(categories, mae_values, color=['blue', 'green', 'red', 'purple'])
        plt.axhline(y=np.mean([val for vals in [all_metrics[cat]['mae'] for cat in categories] for val in vals]), 
                   color='orange', linestyle='--', label='Overall Average')
        plt.title('Average Mean Absolute Error (MAE)')
        plt.ylabel('MAE')
        for bar, val in zip(bars, mae_values):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # MSE plot
        plt.subplot(2, 3, 4)
        mse_values = [np.mean(all_metrics[cat]['mse']) for cat in categories]
        bars = plt.bar(categories, mse_values, color=['blue', 'green', 'red', 'purple'])
        plt.axhline(y=np.mean([val for vals in [all_metrics[cat]['mse'] for cat in categories] for val in vals]), 
                   color='orange', linestyle='--', label='Overall Average')
        plt.title('Average Mean Squared Error (MSE)')
        plt.ylabel('MSE')
        for bar, val in zip(bars, mse_values):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # R² plot
        plt.subplot(2, 3, 5)
        r2_values = [np.mean(all_metrics[cat]['r2']) for cat in categories]
        bars = plt.bar(categories, r2_values, color=['blue', 'green', 'red', 'purple'])
        plt.axhline(y=np.mean([val for vals in [all_metrics[cat]['r2'] for cat in categories] for val in vals]), 
                   color='orange', linestyle='--', label='Overall Average')
        plt.title('Average R² Score')
        plt.ylabel('R² Score')
        for bar, val in zip(bars, r2_values):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Dataset summary plot
        plt.subplot(2, 3, 6)
        summary_data = [
            len(self.train_files),
            len(self.val_files),
            len(self.test_files),
            self.X_train.shape[1]
        ]
        summary_labels = ['Train Files', 'Val Files', 'Test Files', 'Features']
        bars = plt.bar(summary_labels, summary_data, color=['blue', 'orange', 'green', 'red'])
        plt.title('Dataset Summary')
        plt.ylabel('Count')
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{int(height)}', ha='center', va='bottom')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.show()
        
        # Print validation metrics table
        print(f"{'Category':<10} {'Pearson':<10} {'Concord':<10} {'MAE':<10} {'MSE':<10} {'R²':<10}")
        print("-" * 70)
        
        for i, category in enumerate(categories):
            print(f"{category:<10} {pearson_values[i]:<10.4f} {concord_values[i]:<10.4f} "
                  f"{mae_values[i]:<10.4f} {mse_values[i]:<10.4f} {r2_values[i]:<10.4f}")
    
    def visualize_results(self, history=None):
        """
        Visualize training history and prediction results with additional metrics.
        
        Args:
            history: Training history dictionary
        """
        if history:
            # Plot training history
            plt.figure(figsize=(12, 5))
            
            plt.subplot(1, 2, 1)
            plt.plot(history['loss'], label='Train Loss')
            plt.plot(history['val_loss'], label='Validation Loss')
            plt.title('GRU Model Loss')
            plt.ylabel('Loss')
            plt.xlabel('Epoch')
            plt.legend()
            plt.grid(True)
            
            plt.subplot(1, 2, 2)
            plt.plot(history['mae'], label='Train MAE')
            plt.plot(history['val_mae'], label='Validation MAE')
            plt.title('GRU Model MAE')
            plt.ylabel('MAE')
            plt.xlabel('Epoch')
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            plt.show()
        
        # Compare actual vs predicted values for a sample
        if self.model is not None and len(self.X_test) > 0:
            # Get predictions for test data
            y_pred = self.model(self.X_test)
            
            # Inverse transform
            y_pred_orig = self.scaler_y.inverse_transform(y_pred)
            y_test_orig = self.scaler_y.inverse_transform(self.y_test)
            
            # Select a random sample
            sample_idx = np.random.randint(0, len(self.X_test))
            
            # Get sample predictions and actual values
            sample_pred = y_pred_orig[sample_idx]
            sample_actual = y_test_orig[sample_idx]
            
            # Determine length of each category (alpha, beta, location, state)
            num_values = len(sample_pred) // 4
            
            # Plot comparison
            categories = ['Alpha', 'Beta', 'Location', 'State']
            plt.figure(figsize=(15, 12))
            
            for i, category in enumerate(categories):
                plt.subplot(2, 2, i+1)
                start_idx = i * num_values
                end_idx = (i + 1) * num_values
                
                # Extract the actual and predicted values for this category
                actual = sample_actual[start_idx:end_idx]
                predicted = sample_pred[start_idx:end_idx]
                
                # Calculate metrics
                pearson_corr = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 and np.std(predicted) > 0 else 0
                concord_corr = self.concordance_correlation_coefficient(actual, predicted)
                mae = mean_absolute_error(actual, predicted)
                mse = mean_squared_error(actual, predicted)
                r2 = r2_score(actual, predicted)
                
                # Plot data
                plt.plot(actual, label='Actual', linewidth=2)
                plt.plot(predicted, label='Predicted', linewidth=2, alpha=0.8)
                
                # Add metrics to the plot
                metrics_text = (
                    f"Pearson corr: {pearson_corr:.4f}\n"
                    f"Concord corr: {concord_corr:.4f}\n"
                    f"MAE: {mae:.4f}\n"
                    f"MSE: {mse:.4f}\n"
                    f"R²: {r2:.4f}"
                )
                
                # Position the text box in the upper left corner
                plt.text(0.02, 0.95, metrics_text, transform=plt.gca().transAxes,
                        fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plt.title(f'{category} Comparison')
                plt.xlabel('Index')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.show()
    
    def visualize_test_files(self):
        """
        Visualize predictions for the predefined test files with metrics.
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        # Initialize storage for metrics
        categories = ['Alpha', 'Beta', 'Location', 'State']
        all_metrics = {
            category: {
                'pearson_corr': [],
                'concord_corr': [],
                'mae': [],
                'mse': [],
                'r2': []
            } for category in categories
        }
        
        # Process each test file
        for i, filename in enumerate(self.test_files):
            print(f"Processing test file {i+1}/{len(self.test_files)}: {filename}")
            
            ideal_file_path = os.path.join(self.ideal_dir, filename)
            realistic_file_path = os.path.join(self.realistic_dir, filename)
            
            # Check if both files exist
            if not os.path.exists(ideal_file_path) or not os.path.exists(realistic_file_path):
                print(f"Skipping file {filename}: ideal or realistic file not found")
                continue
            
            # Read data from both files
            ideal_data = self.read_data_file(ideal_file_path)
            realistic_data = self.read_data_file(realistic_file_path)
            
            # Convert dictionary to flat array for prediction
            ideal_features = []
            for key in ['alpha', 'beta', 'location', 'state']:
                ideal_features.extend(ideal_data[key])
            
            # Reshape for prediction
            ideal_features = np.array([ideal_features])
            
            # Scale features
            ideal_features_scaled = self.scaler_X.transform(ideal_features)
            
            # Make prediction
            prediction_scaled = self.model(ideal_features_scaled)
            
            # Inverse transform prediction
            prediction = self.scaler_y.inverse_transform(prediction_scaled)[0]
            
            # Determine length of each category
            num_values = len(ideal_data['alpha'])
            
            # Create a figure for this test file
            plt.figure(figsize=(15, 12))
            plt.suptitle(f'Test File: {filename}', fontsize=16)
            
            for j, category in enumerate(categories):
                plt.subplot(2, 2, j+1)
                start_idx = j * num_values
                end_idx = (j + 1) * num_values
                
                # Extract the actual and predicted values for this category
                actual = np.array(realistic_data[category.lower()])
                predicted = prediction[start_idx:end_idx]
                
                # Calculate metrics
                pearson_corr = np.corrcoef(actual, predicted)[0, 1] if np.std(actual) > 0 and np.std(predicted) > 0 else 0
                concord_corr = self.concordance_correlation_coefficient(actual, predicted)
                mae = mean_absolute_error(actual, predicted)
                mse = mean_squared_error(actual, predicted)
                r2 = r2_score(actual, predicted)
                
                # Store metrics for averaging
                all_metrics[category]['pearson_corr'].append(pearson_corr)
                all_metrics[category]['concord_corr'].append(concord_corr)
                all_metrics[category]['mae'].append(mae)
                all_metrics[category]['mse'].append(mse)
                all_metrics[category]['r2'].append(r2)
                
                # Plot data
                plt.plot(actual, label='Actual', linewidth=2)
                plt.plot(predicted, label='Predicted', linewidth=2, alpha=0.8)
                
                # Add metrics to the plot
                metrics_text = (
                    f"Pearson corr: {pearson_corr:.4f}\n"
                    f"Concord corr: {concord_corr:.4f}\n"
                    f"MAE: {mae:.4f}\n"
                    f"MSE: {mse:.4f}\n"
                    f"R²: {r2:.4f}"
                )
                
                # Position the text box in the upper left corner
                plt.text(0.02, 0.95, metrics_text, transform=plt.gca().transAxes,
                        fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                
                plt.title(f'{category} Comparison')
                plt.xlabel('Index')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
        
        # Calculate and display average metrics
        print("\n" + "="*70)
        print("AVERAGE TEST METRICS ACROSS ALL TEST FILES")
        print("="*70)
        
        # Create a formatted table
        print(f"{'Category':<10} {'Pearson':<10} {'Concord':<10} {'MAE':<10} {'MSE':<10} {'R²':<10}")
        print("-" * 70)
        
        # Calculate and display averages for each category
        for category in categories:
            if all_metrics[category]['pearson_corr']:  # Check if we have data
                avg_pearson = np.mean(all_metrics[category]['pearson_corr'])
                avg_concord = np.mean(all_metrics[category]['concord_corr'])
                avg_mae = np.mean(all_metrics[category]['mae'])
                avg_mse = np.mean(all_metrics[category]['mse'])
                avg_r2 = np.mean(all_metrics[category]['r2'])
                
                print(f"{category:<10} {avg_pearson:<10.4f} {avg_concord:<10.4f} {avg_mae:<10.4f} {avg_mse:<10.4f} {avg_r2:<10.4f}")
        
        # Calculate overall averages across all categories
        all_pearson = []
        all_concord = []
        all_mae = []
        all_mse = []
        all_r2 = []
        
        for category in categories:
            if all_metrics[category]['pearson_corr']:  # Check if we have data
                all_pearson.extend(all_metrics[category]['pearson_corr'])
                all_concord.extend(all_metrics[category]['concord_corr'])
                all_mae.extend(all_metrics[category]['mae'])
                all_mse.extend(all_metrics[category]['mse'])
                all_r2.extend(all_metrics[category]['r2'])
        
        # Print overall averages
        if all_pearson:  # Check if we have data
            print("-" * 70)
            print(f"{'OVERALL':<10} {np.mean(all_pearson):<10.4f} {np.mean(all_concord):<10.4f} "
                  f"{np.mean(all_mae):<10.4f} {np.mean(all_mse):<10.4f} {np.mean(all_r2):<10.4f}")
        
        # Create plots for average metrics
        if all_pearson:  # Check if we have data
            plt.figure(figsize=(15, 10))
            plt.suptitle('Average Test Performance Metrics Across Test Files', fontsize=16)
            
            # Pearson correlation plot
            plt.subplot(2, 3, 1)
            bars = plt.bar(categories, [np.mean(all_metrics[cat]['pearson_corr']) for cat in categories])
            plt.axhline(y=np.mean(all_pearson), color='r', linestyle='--', label='Overall Average')
            plt.title('Average Pearson Correlation')
            plt.ylabel('Correlation Coefficient')
            plt.ylim(0, 1)
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Concordance correlation plot
            plt.subplot(2, 3, 2)
            bars = plt.bar(categories, [np.mean(all_metrics[cat]['concord_corr']) for cat in categories])
            plt.axhline(y=np.mean(all_concord), color='r', linestyle='--', label='Overall Average')
            plt.title('Average Concordance Correlation')
            plt.ylabel('Correlation Coefficient')
            plt.ylim(0, 1)
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # MAE plot
            plt.subplot(2, 3, 3)
            bars = plt.bar(categories, [np.mean(all_metrics[cat]['mae']) for cat in categories])
            plt.axhline(y=np.mean(all_mae), color='r', linestyle='--', label='Overall Average')
            plt.title('Average Mean Absolute Error (MAE)')
            plt.ylabel('MAE')
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.4f}', ha='center', va='bottom')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # MSE plot
            plt.subplot(2, 3, 4)
            bars = plt.bar(categories, [np.mean(all_metrics[cat]['mse']) for cat in categories])
            plt.axhline(y=np.mean(all_mse), color='r', linestyle='--', label='Overall Average')
            plt.title('Average Mean Squared Error (MSE)')
            plt.ylabel('MSE')
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.4f}', ha='center', va='bottom')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # R² plot
            plt.subplot(2, 3, 5)
            bars = plt.bar(categories, [np.mean(all_metrics[cat]['r2']) for cat in categories])
            plt.axhline(y=np.mean(all_r2), color='r', linestyle='--', label='Overall Average')
            plt.title('Average R² Score')
            plt.ylabel('R² Score')
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # Training summary plot
            plt.subplot(2, 3, 6)
            summary_data = [
                len(self.train_files),
                len(self.test_files),
                self.X_train.shape[1],
                self.y_train.shape[1]
            ]
            summary_labels = ['Train Files', 'Test Files', 'Input Dim', 'Output Dim']
            bars = plt.bar(summary_labels, summary_data)
            plt.title('Training Summary')
            plt.ylabel('Count/Dimension')
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{int(height)}', ha='center', va='bottom')
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.show()
        
        return all_metrics

    def save_model(self, model_path):
        """
        Save the trained GRU model and scalers.
        
        Args:
            model_path: Path where to save the model
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save the complete model state
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.model.model.input_dim,
            'output_dim': self.model.model.output_dim,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y
        }
        
        torch.save(save_dict, model_path)
        print(f"GRU model saved to {model_path}")
    
    @classmethod
    def load_model(cls, model_path, ideal_dir, realistic_dir):
        """
        Load a saved GRU model and scalers.
        
        Args:
            model_path: Path to the saved model
            ideal_dir: Path to directory containing ideal data files
            realistic_dir: Path to directory containing realistic data files
            
        Returns:
            RayDataProcessor instance with loaded model
        """
        # Create a new instance
        processor = cls(ideal_dir, realistic_dir)
        
        # Load the saved model
        checkpoint = torch.load(model_path, map_location=processor.device)
        
        # Create model with saved dimensions
        input_dim = checkpoint['input_dim']
        output_dim = checkpoint['output_dim']
        
        processor.model = RayPredictor(input_dim, output_dim, device=processor.device)
        processor.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load scalers
        processor.scaler_X = checkpoint['scaler_X']
        processor.scaler_y = checkpoint['scaler_y']
        
        print(f"GRU model loaded from {model_path}")
        
        return processor


# Main execution
if __name__ == "__main__":
    # Define paths
    ideal_dir = r"D:\allen\DLR\Original_data\ray_dataset_txt\smoothened data\15\ideal_method_15_training"
    realistic_dir = r"D:\allen\DLR\Original_data\ray_dataset_txt\smoothened data\15\realistic_method_15_training"
    model_save_path = r"D:\allen\DLR\models\ray_predictor_z_axis_gru.pth"
    
    # Create processor instance
    processor = RayDataProcessor(ideal_dir, realistic_dir)
    
    # Load and prepare data
    processor.load_data()
    
    # Build model
    processor.build_model()
    
    # Train model
    print("\nStarting GRU model training...")
    history = processor.train_model(epochs=150, batch_size=32)
    
    # Evaluate model
    print("\nEvaluating model...")
    metrics = processor.evaluate_model()
    print("Model Evaluation:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Visualize training results
    print("\nVisualizing training history...")
    processor.visualize_results(history)
    
    # NEW: Visualize validation files performance
    print("\n" + "="*70)
    print("VALIDATION SET PERFORMANCE")
    print("="*70)
    validation_metrics = processor.visualize_validation_files()
    
    # Save model
    print("\nSaving model...")
    processor.save_model(model_save_path)
    
    # Test on predefined test files
    print("\n" + "="*70)
    print("TESTING ON PREDEFINED TEST FILES")
    print("="*70)
    test_metrics = processor.visualize_test_files()
    
    # Example: Make prediction for a sample file
    if processor.train_files:
        sample_file = os.path.join(ideal_dir, processor.train_files[0])
        print(f"\nMaking prediction for sample file: {sample_file}")
        
        predictions = processor.predict_realistic_from_ideal(sample_file)
        print("Prediction sample (first few values):")
        for key in predictions:
            print(f"  {key}: {predictions[key][:3]}...")
        
        # Save prediction to file
        output_file = r"C:\Users\char_a0\Desktop\01_Input_Allen\predictions\sample_prediction_z_axis_gru.txt"
        processor.save_predictions_to_file(sample_file, output_file)
        print(f"\nPrediction saved to: {output_file}")
    
    print("\nGRU ray prediction with validation complete!")