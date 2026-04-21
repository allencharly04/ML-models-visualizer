import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch.nn.functional as F
import math
import joblib
import pickle
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# POSITIONAL ENCODING
# ============================================================================
class PositionalEncoding(nn.Module):
    """Adds sinusoidal positional information to input embeddings."""
    def __init__(self, d_model, max_len=200, dropout=0.1):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ============================================================================
# STANDARD TRANSFORMER MODEL
# ============================================================================
class TransformerRayPredictor(nn.Module):
    """Standard Transformer model for ray prediction."""
    def __init__(self, input_dim=676, output_dim=676, d_model=128, nhead=8, 
                 num_encoder_layers=4, dim_feedforward=512, dropout=0.1):
        super(TransformerRayPredictor, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.num_positions = 169
        self.features_per_position = 4
        
        # Input embedding with normalization
        self.input_embedding = nn.Sequential(
            nn.Linear(self.features_per_position, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        self.pos_encoder = PositionalEncoding(d_model, max_len=self.num_positions, dropout=dropout)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'  # GELU works better than ReLU
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Enhanced output projection
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 4, self.features_per_position)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier/Glorot initialization for better convergence."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, x):
        batch_size = x.size(0)
        x = x.reshape(batch_size, self.num_positions, self.features_per_position)
        
        # Embedding and positional encoding
        x_embedded = self.input_embedding(x)
        x = self.pos_encoder(x_embedded)
        
        # Transformer encoding with residual
        x_transformed = self.transformer_encoder(x)
        
        # Output projection with skip connection
        output = self.output_projection(x_transformed + x_embedded)
        return output.reshape(batch_size, -1)


# ============================================================================
# ENHANCED TRANSFORMER MODEL (RECOMMENDED)
# ============================================================================
class EnhancedTransformerRayPredictor(nn.Module):
    """Enhanced transformer with modern architecture improvements and residual connections."""
    def __init__(self, input_dim=676, output_dim=676, d_model=256, nhead=8, 
                 num_encoder_layers=6, dim_feedforward=1024, dropout=0.15):
        super(EnhancedTransformerRayPredictor, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.num_positions = 169
        self.features_per_position = 4
        
        # Enhanced input embedding with multi-layer processing
        self.input_embedding = nn.Sequential(
            nn.Linear(self.features_per_position, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        # Learnable positional embeddings (more flexible than sinusoidal)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_positions, d_model) * 0.02)
        
        # Pre-layer normalization transformer (more stable training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN architecture
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Multi-layer output projection with residual
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(dim_feedforward // 4, self.features_per_position)
        )
        
        # Additional projection for skip connection
        self.skip_projection = nn.Linear(self.features_per_position, self.features_per_position)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Careful initialization for deep networks."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.8)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, x):
        batch_size = x.size(0)
        x_orig = x.reshape(batch_size, self.num_positions, self.features_per_position)
        
        # Input embedding
        x_embedded = self.input_embedding(x_orig)
        
        # Add learnable positional embeddings
        x = x_embedded + self.pos_embedding
        
        # Transformer encoding
        x_transformed = self.transformer_encoder(x)
        
        # Output projection
        output = self.output_projection(x_transformed)
        
        # Skip connection from input
        skip = self.skip_projection(x_orig)
        output = output + skip * 0.1  # Scaled residual
        
        return output.reshape(batch_size, -1)


# ============================================================================
# ULTRA TRANSFORMER MODEL (FOR MAXIMUM PERFORMANCE)
# ============================================================================
class UltraTransformerRayPredictor(nn.Module):
    """Ultra-enhanced transformer with maximum capacity for best results."""
    def __init__(self, input_dim=676, output_dim=676, d_model=512, nhead=16, 
                 num_encoder_layers=8, dim_feedforward=2048, dropout=0.15):
        super(UltraTransformerRayPredictor, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.num_positions = 169
        self.features_per_position = 4
        
        # Deep input embedding
        self.input_embedding = nn.Sequential(
            nn.Linear(self.features_per_position, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.3),
            nn.Linear(d_model // 4, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_positions, d_model) * 0.02)
        
        # Deep transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        
        # Deep output projection
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(dim_feedforward // 4, dim_feedforward // 8),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(dim_feedforward // 8, self.features_per_position)
        )
        
        # Multi-scale skip connections
        self.skip_projection = nn.Sequential(
            nn.Linear(self.features_per_position, d_model // 8),
            nn.GELU(),
            nn.Linear(d_model // 8, self.features_per_position)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.7)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)
    
    def forward(self, x):
        batch_size = x.size(0)
        x_orig = x.reshape(batch_size, self.num_positions, self.features_per_position)
        
        x_embedded = self.input_embedding(x_orig)
        x = x_embedded + self.pos_embedding
        x_transformed = self.transformer_encoder(x)
        output = self.output_projection(x_transformed)
        
        skip = self.skip_projection(x_orig)
        output = output + skip * 0.15
        
        return output.reshape(batch_size, -1)


# ============================================================================
# OPTIMIZED DATA PROCESSOR
# ============================================================================

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM COMBINED LOSS — Added per supervisor request
# Loss = 0.5 × MSE + 0.5 × (1 - correlation)
# X-axis: Pearson penalty | Y-axis: Spearman | Z-axis: Spearman
# ══════════════════════════════════════════════════════════════════════════════
class CombinedCorrelationLoss(nn.Module):
    def __init__(self, axis="x", alpha=0.5):
        super().__init__()
        self.axis  = axis.lower()
        self.alpha = alpha
        self.mse   = nn.MSELoss()

    def pearson_loss(self, pred, target):
        p = pred.reshape(-1);   t = target.reshape(-1)
        pm = p - p.mean();      tm = t - t.mean()
        r  = (pm * tm).sum() / (
            torch.sqrt((pm**2).sum() + 1e-8) *
            torch.sqrt((tm**2).sum() + 1e-8))
        return 1.0 - r

    def spearman_loss(self, pred, target):
        def soft_rank(x):
            idx = torch.argsort(x)
            r   = torch.zeros_like(x)
            r[idx] = torch.arange(len(x), dtype=x.dtype, device=x.device)
            return r
        p = pred.reshape(-1);   t = target.reshape(-1)
        rp = soft_rank(p);      rt = soft_rank(t).detach()
        pm = rp - rp.mean();    tm = rt - rt.mean()
        r  = (pm * tm).sum() / (
            torch.sqrt((pm**2).sum() + 1e-8) *
            torch.sqrt((tm**2).sum() + 1e-8))
        return 1.0 - r

    def forward(self, pred, target):
        mse_l  = self.mse(pred, target)
        corr_l = (self.pearson_loss(pred, target)
                  if self.axis == "x"
                  else self.spearman_loss(pred, target))
        return self.alpha * mse_l + (1.0 - self.alpha) * corr_l

class OptimizedTransformerProcessor:
    """Enhanced data processor with all optimization features."""
    def __init__(self, ideal_dir, realistic_dir):
        self.ideal_dir = ideal_dir
        self.realistic_dir = realistic_dir
        
        self.test_files = [
            "2015-09-27T150500_z_stats.txt",
            "a2_2016-04-21T114700_z_stats.txt", 
            "2014-07-17T054500_z_stats.txt",
            "a3_2014-10-01T112000_z_stats.txt",
            "a1_2014-09-03T160908_z_stats.txt"
        ]
        
        all_files = os.listdir(ideal_dir)
        # Extract axis-specific files based on CURRENT_AXIS
        # Files are ordered as x(0), y(1), z(2), x(0), y(1), z(2)...
        axis_start = {"x": 0, "y": 1, "z": 2}[CURRENT_AXIS]
        all_axis_files = [all_files[i] for i in range(axis_start, len(all_files), 3)]
        available_files = [f for f in all_axis_files if f not in self.test_files]
        
        train_files, val_files = train_test_split(
            available_files, test_size=0.2, random_state=42
        )
        
        self.train_files = train_files
        self.val_files = val_files
        self.model_type = None
        
        print(f"\n{'='*70}")
        print("DATA SPLIT SUMMARY")
        print(f"{'='*70}")
        print(f"Total {CURRENT_AXIS}-direction files: {len(all_axis_files)}")
        print(f"Training files: {len(self.train_files)}")
        print(f"Validation files: {len(self.val_files)}")
        print(f"Test files: {len(self.test_files)}")
        print(f"{'='*70}\n")
        
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    
    def read_data_file(self, file_path):
        """Read data file and parse into dictionary."""
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        data = {'alpha': [], 'beta': [], 'location': [], 'scale': []}
        
        for i, line in enumerate(lines):
            mod = i % 4
            value = float(line.strip())
            
            if mod == 0:
                data['alpha'].append(value)
            elif mod == 1:
                data['beta'].append(value)
            elif mod == 2:
                data['location'].append(value)
            elif mod == 3:
                data['scale'].append(value)
        
        return data
    
    def prepare_spatial_data(self, data_dict):
        """Prepare spatial features."""
        features = []
        for key in ['alpha', 'beta', 'location', 'scale']:
            features.extend(data_dict[key])
        return np.array(features, dtype=np.float32)
    
    def augment_data(self, X, y, noise_level=0.015, num_augmentations=2):
        """
        Data augmentation with Gaussian noise.
        
        Args:
            X: Input features
            y: Target values
            noise_level: Standard deviation of Gaussian noise
            num_augmentations: Number of augmented copies to create
        """
        X_aug_list = [X]
        y_aug_list = [y]
        
        for i in range(num_augmentations):
            # Scale noise for each augmentation
            scale = noise_level * (1 - i * 0.3)
            X_noisy = X + np.random.normal(0, scale, X.shape)
            y_noisy = y + np.random.normal(0, scale * 0.5, y.shape)
            
            X_aug_list.append(X_noisy)
            y_aug_list.append(y_noisy)
        
        X_augmented = np.vstack(X_aug_list)
        y_augmented = np.vstack(y_aug_list)
        
        # Shuffle augmented data
        indices = np.random.permutation(len(X_augmented))
        return X_augmented[indices], y_augmented[indices]
    
    def load_data(self, augment_training=True):
        """Load and prepare all data with optional augmentation."""
        print("📂 Loading data...")
        
        def load_file_pairs(file_list, desc):
            X_list, y_list = [], []
            for filename in file_list:
                ideal_path = os.path.join(self.ideal_dir, filename)
                realistic_path = os.path.join(self.realistic_dir, filename)
                
                if os.path.exists(ideal_path) and os.path.exists(realistic_path):
                    ideal_data = self.read_data_file(ideal_path)
                    realistic_data = self.read_data_file(realistic_path)
                    
                    X_list.append(self.prepare_spatial_data(ideal_data))
                    y_list.append(self.prepare_spatial_data(realistic_data))
            
            print(f"   Loaded {len(X_list)} {desc} samples")
            return np.array(X_list), np.array(y_list)
        
        self.X_train, self.y_train = load_file_pairs(self.train_files, "training")
        self.X_val, self.y_val = load_file_pairs(self.val_files, "validation")
        self.X_test, self.y_test = load_file_pairs(self.test_files, "test")
        
        # Data augmentation for training set
        if augment_training and len(self.X_train) > 0:
            print("\n🔄 Applying data augmentation...")
            original_size = len(self.X_train)
            self.X_train, self.y_train = self.augment_data(
                self.X_train, self.y_train, 
                noise_level=0.015, 
                num_augmentations=2
            )
            print(f"   Training samples: {original_size} → {len(self.X_train)} (3x augmentation)")
        
        # Normalize data
        print("\n📊 Normalizing data...")
        self.X_train = self.scaler_X.fit_transform(self.X_train)
        self.X_val = self.scaler_X.transform(self.X_val)
        self.X_test = self.scaler_X.transform(self.X_test)
        
        self.y_train = self.scaler_y.fit_transform(self.y_train)
        self.y_val = self.scaler_y.transform(self.y_val)
        self.y_test = self.scaler_y.transform(self.y_test)
        

        print(f"\n✅ Data loading complete!")
        print(f"   Training shape: X={self.X_train.shape}, y={self.y_train.shape}")
        print(f"   Validation shape: X={self.X_val.shape}, y={self.y_val.shape}")
        print(f"   Test shape: X={self.X_test.shape}, y={self.y_test.shape}\n")

    def build_model(self, model_type='enhanced_transformer', **kwargs):
        """
        Build transformer model.
        
        Args:
            model_type: 'transformer', 'enhanced_transformer', or 'ultra_transformer'
            **kwargs: Model hyperparameters
        """
        self.model_type = model_type
        
        print(f"\n{'='*70}")
        print(f"BUILDING {model_type.upper().replace('_', ' ')} MODEL")
        print(f"{'='*70}")
        
        if model_type == 'transformer':
            self.model = TransformerRayPredictor(
                input_dim=676,
                output_dim=676,
                d_model=kwargs.get('d_model', 128),
                nhead=kwargs.get('nhead', 8),
                num_encoder_layers=kwargs.get('num_encoder_layers', 4),
                dim_feedforward=kwargs.get('dim_feedforward', 512),
                dropout=kwargs.get('dropout', 0.1)
            )
        elif model_type == 'enhanced_transformer':
            self.model = EnhancedTransformerRayPredictor(
                input_dim=676,
                output_dim=676,
                d_model=kwargs.get('d_model', 256),
                nhead=kwargs.get('nhead', 8),
                num_encoder_layers=kwargs.get('num_encoder_layers', 6),
                dim_feedforward=kwargs.get('dim_feedforward', 1024),
                dropout=kwargs.get('dropout', 0.15)
            )
        elif model_type == 'ultra_transformer':
            self.model = UltraTransformerRayPredictor(
                input_dim=676,
                output_dim=676,
                d_model=kwargs.get('d_model', 512),
                nhead=kwargs.get('nhead', 16),
                num_encoder_layers=kwargs.get('num_encoder_layers', 8),
                dim_feedforward=kwargs.get('dim_feedforward', 2048),
                dropout=kwargs.get('dropout', 0.15)
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        self.model = self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\n📊 Model Architecture:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Model size: {total_params * 4 / 1e6:.2f} MB (float32)")
        print(f"{'='*70}\n")
        
        return self.model
    
    def train_model(self, epochs=300, batch_size=64, learning_rate=0.0005, 
                   patience=40, use_mixed_precision=True, scheduler_type='plateau'):
        """
        Optimized training loop with all enhancements.
        
        Args:
            epochs: Maximum number of training epochs
            batch_size: Batch size for training
            learning_rate: Initial learning rate
            patience: Early stopping patience
            use_mixed_precision: Use automatic mixed precision (faster on modern GPUs)
            scheduler_type: 'plateau' or 'cosine' scheduler
        """
        if self.model is None:
            raise ValueError("Model hasn't been built yet!")
        
        print(f"\n{'='*70}")
        print("TRAINING CONFIGURATION")
        print(f"{'='*70}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch_size}")
        print(f"Initial learning rate: {learning_rate}")
        print(f"Early stopping patience: {patience}")
        print(f"Mixed precision: {use_mixed_precision}")
        print(f"LR Scheduler: {scheduler_type}")
        print(f"{'='*70}\n")
        
        # Prepare data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(self.X_train),
            torch.FloatTensor(self.y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(self.X_val),
            torch.FloatTensor(self.y_val)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Optimizer with weight decay (L2 regularization)
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Learning rate scheduler
        if scheduler_type == 'plateau':
            scheduler = ReduceLROnPlateau(
                optimizer, 
                mode='min', 
                factor=0.5, 
                patience=15, 
                # verbose=True,
                min_lr=1e-7
            )
        else:  # cosine
            scheduler = CosineAnnealingWarmRestarts(
                optimizer,
                T_0=20,
                T_mult=2,
                eta_min=1e-7
            )
        
        # Warmup scheduler
        def warmup_lambda(epoch):
            warmup_epochs = 10
            if epoch < warmup_epochs:
                return float(epoch) / float(max(1, warmup_epochs))
            return 1.0
        
        warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_lambda)
        
        # Loss function
        criterion = CombinedCorrelationLoss(axis=CURRENT_AXIS, alpha=0.5)
        
        # Mixed precision scaler
        scaler = GradScaler() if use_mixed_precision else None
        
        # Training history
        history = {
            'loss': [], 'val_loss': [],
            'mae': [], 'val_mae': [],
            'lr': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        min_delta = 1e-6
        
        print("🚀 Starting training...\n")
        
        for epoch in range(epochs):
            # ============ TRAINING ============
            self.model.train()
            train_losses = []
            train_maes = []
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                
                if use_mixed_precision and scaler is not None:
                    with autocast():
                        predictions = self.model(batch_X)
                        loss = criterion(predictions, batch_y)
                    
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    predictions = self.model(batch_X)
                    loss = criterion(predictions, batch_y)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                train_losses.append(loss.item())
                mae = torch.mean(torch.abs(predictions - batch_y)).item()
                train_maes.append(mae)
            
            avg_train_loss = np.mean(train_losses)
            avg_train_mae = np.mean(train_maes)
            
            # ============ VALIDATION ============
            self.model.eval()
            val_losses = []
            val_maes = []
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    if use_mixed_precision:
                        with autocast():
                            predictions = self.model(batch_X)
                            loss = criterion(predictions, batch_y)
                    else:
                        predictions = self.model(batch_X)
                        loss = criterion(predictions, batch_y)
                    
                    val_losses.append(loss.item())
                    mae = torch.mean(torch.abs(predictions - batch_y)).item()
                    val_maes.append(mae)
            
            avg_val_loss = np.mean(val_losses)
            avg_val_mae = np.mean(val_maes)
            
            # Update learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            if epoch < 10:
                warmup_scheduler.step()
            else:
                if scheduler_type == 'plateau':
                    scheduler.step(avg_val_loss)
                else:
                    scheduler.step()
            
            # Record history
            history['loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['mae'].append(avg_train_mae)
            history['val_mae'].append(avg_val_mae)
            history['lr'].append(current_lr)
            
            # Early stopping check
            if avg_val_loss < (best_val_loss - min_delta):
                best_val_loss = avg_val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_model_temp.pth')
                improvement = "✓"
            else:
                patience_counter += 1
                improvement = ""
            
            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1:3d}/{epochs}] {improvement:1s} | "
                      f"Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | "
                      f"Train MAE: {avg_train_mae:.6f} | Val MAE: {avg_val_mae:.6f} | "
                      f"LR: {current_lr:.2e} | Patience: {patience_counter}/{patience}")
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping triggered at epoch {epoch+1}")
                print(f"   Best validation loss: {best_val_loss:.6f}")
                break
        
        # Load best model
        if os.path.exists('best_model_temp.pth'):
            self.model.load_state_dict(torch.load('best_model_temp.pth'))
            os.remove('best_model_temp.pth')
            print(f"\n✅ Loaded best model from validation")
        
        print(f"\n{'='*70}")
        print("TRAINING COMPLETE!")
        print(f"{'='*70}")
        print(f"Best validation loss: {best_val_loss:.6f}")
        print(f"Total epochs trained: {epoch+1}")
        print(f"{'='*70}\n")
        
        return history
    
    def evaluate_model(self, detailed=True):
        """Comprehensive model evaluation."""
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        print(f"\n{'='*70}")
        print("MODEL EVALUATION")
        print(f"{'='*70}")
        
        self.model.eval()
        X_test_tensor = torch.FloatTensor(self.X_test).to(self.device)
        
        with torch.no_grad():
            if torch.cuda.is_available():
                with autocast():
                    y_pred_tensor = self.model(X_test_tensor)
            else:
                y_pred_tensor = self.model(X_test_tensor)
            y_pred = y_pred_tensor.cpu().numpy()
        
        # Normalized metrics
        mse = np.mean((y_pred - self.y_test) ** 2)
        mae = np.mean(np.abs(y_pred - self.y_test))
        rmse = np.sqrt(mse)
        
        # Original scale metrics
        y_pred_orig = self.scaler_y.inverse_transform(y_pred)
        y_test_orig = self.scaler_y.inverse_transform(self.y_test)
        
        mse_orig = np.mean((y_pred_orig - y_test_orig) ** 2)
        mae_orig = np.mean(np.abs(y_pred_orig - y_test_orig))
        rmse_orig = np.sqrt(mse_orig)
        
        # R² score
        ss_res = np.sum((y_test_orig - y_pred_orig) ** 2)
        ss_tot = np.sum((y_test_orig - np.mean(y_test_orig, axis=0)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # MAPE
        mape = np.mean(np.abs((y_test_orig - y_pred_orig) / (np.abs(y_test_orig) + 1e-10))) * 100
        
        metrics = {
            'mse': mse, 'mae': mae, 'rmse': rmse,
            'mse_orig': mse_orig, 'mae_orig': mae_orig, 'rmse_orig': rmse_orig,
            'r2': r2, 'mape': mape
        }
        
        print("\n📊 Normalized Metrics (scaled data):")
        print(f"   MSE:  {mse:.8f}")
        print(f"   RMSE: {rmse:.8f}")
        print(f"   MAE:  {mae:.8f}")
        
        print("\n📊 Original Scale Metrics:")
        print(f"   MSE:  {mse_orig:.8f}")
        print(f"   RMSE: {rmse_orig:.8f}")
        print(f"   MAE:  {mae_orig:.8f}")
        print(f"   R²:   {r2:.6f}")
        print(f"   MAPE: {mape:.4f}%")
        
        if detailed:
            # Per-feature analysis
            feature_names = ['alpha', 'beta', 'location', 'scale']
            print("\n📊 Per-Feature MAE (Original Scale):")
            for i in range(4):
                feature_indices = list(range(i, 676, 4))
                feature_mae = np.mean(np.abs(y_pred_orig[:, feature_indices] - y_test_orig[:, feature_indices]))
                print(f"   {feature_names[i]:10s}: {feature_mae:.8f}")
        
        print(f"{'='*70}\n")
        
        return metrics
    
    def save_model(self, model_path):
        """Save model with all components."""
        if self.model is None:
            raise ValueError("Model hasn't been trained yet")
        
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        print(f"\n{'='*70}")
        print("SAVING MODEL")
        print(f"{'='*70}")
        
        # Save model weights
        torch.save(self.model.state_dict(), model_path)
        print(f"✅ Model weights: {model_path}")
        
        # Save scalers
        scaler_X_path = model_path.replace('.pth', '_scaler_X.joblib')
        scaler_y_path = model_path.replace('.pth', '_scaler_y.joblib')
        joblib.dump(self.scaler_X, scaler_X_path)
        joblib.dump(self.scaler_y, scaler_y_path)
        print(f"✅ Input scaler: {scaler_X_path}")
        print(f"✅ Output scaler: {scaler_y_path}")
        
        # Save metadata
        model_meta = {
            'model_type': self.model_type,
            'model_class': type(self.model).__name__,
            'input_dim': self.model.input_dim,
            'output_dim': self.model.output_dim,
            'num_positions': self.model.num_positions,
            'features_per_position': self.model.features_per_position,
            'd_model': self.model.d_model if hasattr(self.model, 'd_model') else None,
            'total_parameters': sum(p.numel() for p in self.model.parameters())
        }
        
        meta_path = model_path.replace('.pth', '_meta.pkl')
        with open(meta_path, 'wb') as f:
            pickle.dump(model_meta, f)
        print(f"✅ Metadata: {meta_path}")
        
        print(f"\n{'='*70}")
        print("✅ MODEL SAVED SUCCESSFULLY!")
        print(f"{'='*70}\n")
    
    def visualize_results(self, history=None):
        """Enhanced visualization with more insights."""
        if history:
            fig = plt.figure(figsize=(22, 15))
            
            # Loss curves
            ax1 = plt.subplot(3, 3, 1)
            ax1.plot(history['loss'], label='Train Loss', linewidth=2, alpha=0.8)
            ax1.plot(history['val_loss'], label='Val Loss', linewidth=2, alpha=0.8)
            ax1.set_title('Training & Validation Loss', fontsize=16, fontweight='bold')
            ax1.set_ylabel('Loss')
            ax1.set_xlabel('Epoch')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # MAE curves
            ax2 = plt.subplot(3, 3, 2)
            ax2.plot(history['mae'], label='Train MAE', linewidth=2, alpha=0.8)
            ax2.plot(history['val_mae'], label='Val MAE', linewidth=2, alpha=0.8)
            ax2.set_title('Training & Validation MAE', fontsize=16, fontweight='bold')
            ax2.set_ylabel('MAE')
            ax2.set_xlabel('Epoch')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Learning rate
            ax3 = plt.subplot(3, 3, 3)
            ax3.plot(history['lr'], linewidth=2, color='red', alpha=0.8)
            ax3.set_title('Learning Rate Schedule', fontsize=16, fontweight='bold')
            ax3.set_ylabel('Learning Rate')
            ax3.set_xlabel('Epoch')
            ax3.set_yscale('log')
            ax3.grid(True, alpha=0.3)
            
            # Log scale loss
            ax4 = plt.subplot(3, 3, 4)
            ax4.plot(history['loss'], label='Train', linewidth=2, alpha=0.7)
            ax4.plot(history['val_loss'], label='Val', linewidth=2, alpha=0.7)
            ax4.set_yscale('log')
            ax4.set_title('Loss (Log Scale)', fontsize=16, fontweight='bold')
            ax4.set_ylabel('Loss (log)')
            ax4.set_xlabel('Epoch')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # Loss difference
            ax5 = plt.subplot(3, 3, 5)
            loss_diff = [abs(t - v) for t, v in zip(history['loss'], history['val_loss'])]
            ax5.plot(loss_diff, linewidth=2, color='purple', alpha=0.8)
            ax5.set_title('Train-Val Loss Gap', fontsize=16, fontweight='bold')
            ax5.set_ylabel('|Train - Val| Loss')
            ax5.set_xlabel('Epoch')
            ax5.grid(True, alpha=0.3)
            
            # Generalization gap
            ax6 = plt.subplot(3, 3, 6)
            gen_gap = [(v - t) / t * 100 for t, v in zip(history['loss'], history['val_loss'])]
            ax6.plot(gen_gap, linewidth=2, color='orange', alpha=0.8)
            ax6.set_title('Generalization Gap (%)', fontsize=16, fontweight='bold')
            ax6.set_ylabel('(Val-Train)/Train × 100')
            ax6.set_xlabel('Epoch')
            ax6.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            ax6.grid(True, alpha=0.3)
            
            # Moving average loss
            ax7 = plt.subplot(3, 3, 7)
            window = 10
            if len(history['loss']) >= window:
                train_ma = np.convolve(history['loss'], np.ones(window)/window, mode='valid')
                val_ma = np.convolve(history['val_loss'], np.ones(window)/window, mode='valid')
                ax7.plot(train_ma, label='Train MA', linewidth=2, alpha=0.8)
                ax7.plot(val_ma, label='Val MA', linewidth=2, alpha=0.8)
            ax7.set_title(f'Loss Moving Average (window={window})', fontsize=16, fontweight='bold')
            ax7.set_ylabel('Loss')
            ax7.set_xlabel('Epoch')
            ax7.legend()
            ax7.grid(True, alpha=0.3)
            
            # Final epoch comparison
            ax8 = plt.subplot(3, 3, 8)
            final_metrics = ['Train\nLoss', 'Val\nLoss', 'Train\nMAE', 'Val\nMAE']
            final_values = [
                history['loss'][-1],
                history['val_loss'][-1],
                history['mae'][-1],
                history['val_mae'][-1]
            ]
            bars = ax8.bar(final_metrics, final_values, color=['#2ecc71', '#e74c3c', '#3498db', '#f39c12'])
            ax8.set_title('Final Metrics', fontsize=16, fontweight='bold')
            ax8.set_ylabel('Value')
            for bar, val in zip(bars, final_values):
                height = bar.get_height()
                ax8.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.5f}', ha='center', va='bottom', fontsize=14)
            ax8.grid(True, alpha=0.3, axis='y')
            
            # Best metrics
            ax9 = plt.subplot(3, 3, 9)
            best_train_loss = min(history['loss'])
            best_val_loss = min(history['val_loss'])
            best_epoch = np.argmin(history['val_loss']) + 1
            
            info_text = f"Best Results:\n\n"
            info_text += f"Best Val Loss: {best_val_loss:.6f}\n"
            info_text += f"at Epoch: {best_epoch}\n\n"
            info_text += f"Best Train Loss: {best_train_loss:.6f}\n"
            info_text += f"Final LR: {history['lr'][-1]:.2e}\n\n"
            info_text += f"Total Epochs: {len(history['loss'])}"
            
            ax9.text(0.5, 0.5, info_text, transform=ax9.transAxes,
                    fontsize=16, verticalalignment='center', horizontalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            ax9.axis('off')
            ax9.set_title('Training Summary', fontsize=16, fontweight='bold')
            
            plt.tight_layout()
            plot_path = os.path.join(
                r"D:\allen\DLR\predictions",
                f"transformer_custom_loss_{CURRENT_AXIS}_axis_training_curves.png"
            )
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"\n✅ Training curve plot saved to: {plot_path}")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":

    # ══════════════════════════════════════════════════════
    # AXIS SELECTION — change to "x", "y", or "z" and re-run
    # X uses Pearson penalty | Y and Z use Spearman penalty
    # ══════════════════════════════════════════════════════
    CURRENT_AXIS = "z"   # ← change this

    ideal_dir     = r"D:\allen\DLR\Original_data\ray_dataset_txt\ideal_method_13_training"
    realistic_dir = r"D:\allen\DLR\Original_data\ray_dataset_txt\realistic_method_13_training"
    model_save_path = rf"D:\allen\DLR\models\optimized_transformer_{CURRENT_AXIS}_axis_custom_loss_13.pth"
    

    corr_name = "Pearson" if CURRENT_AXIS == "x" else "Spearman"
    print("=" * 70)
    print(f"TRANSFORMER TRAINING WITH CUSTOM COMBINED LOSS — {CURRENT_AXIS.upper()}-AXIS")
    print(f"Loss = 0.5 × MSE + 0.5 × (1 - {corr_name})")
    print("=" * 70)

    processor = OptimizedTransformerProcessor(ideal_dir, realistic_dir)
    processor.load_data(augment_training=True)

    processor.build_model(
        model_type='enhanced_transformer',
        d_model=256, nhead=8,
        num_encoder_layers=6,
        dim_feedforward=1024,
        dropout=0.15
    )

    train_start = time.time()
    history = processor.train_model(
        epochs=300, batch_size=64,
        learning_rate=0.0005,
        patience=40,
        use_mixed_precision=True,
        scheduler_type='plateau'
    )
    train_end = time.time()
    elapsed = (train_end - train_start) / 60

    print(f"\n{'='*60}")
    print(f"[TIMING] Transformer Custom Loss Training Time: {elapsed:.2f} minutes ({elapsed*60:.1f} seconds)")
    print(f"{'='*60}")

    metrics = processor.evaluate_model(detailed=True)
    processor.save_model(model_save_path)


    # ── Save training curve plot ───────────────────────────────────────
    print("\nGenerating and saving training plot...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.suptitle(f'Transformer Custom Combined Loss — {CURRENT_AXIS.upper()}-Axis\n'
                 f'Loss = 0.5×MSE + 0.5×(1 - Pearson/Spearman)',
                 fontsize=16, fontweight='bold')

    epochs_range = range(1, len(history['loss']) + 1)

    axes[0].plot(epochs_range, history['loss'],     label='Train Loss', linewidth=2)
    axes[0].plot(epochs_range, history['val_loss'], label='Val Loss',   linewidth=2)
    axes[0].set_title('Train vs Validation Loss', fontsize=16)
    axes[0].set_xlabel('Epoch', fontsize=14); axes[0].set_ylabel('Loss', fontsize=14)
    axes[0].legend(fontsize=14); axes[0].grid(alpha=0.3); axes[0].tick_params(labelsize=13)

    axes[1].plot(epochs_range, history['mae'],     label='Train MAE', linewidth=2)
    axes[1].plot(epochs_range, history['val_mae'], label='Val MAE',   linewidth=2)
    axes[1].set_title('Train vs Validation MAE', fontsize=16)
    axes[1].set_xlabel('Epoch', fontsize=14); axes[1].set_ylabel('MAE', fontsize=14)
    axes[1].legend(fontsize=14); axes[1].grid(alpha=0.3); axes[1].tick_params(labelsize=13)

    axes[2].plot(epochs_range, history['loss'],     label='Train (log)', linewidth=2)
    axes[2].plot(epochs_range, history['val_loss'], label='Val (log)',   linewidth=2)
    axes[2].set_yscale('log')
    axes[2].set_title('Loss (Log Scale)', fontsize=16)
    axes[2].set_xlabel('Epoch', fontsize=14); axes[2].set_ylabel('Loss (log)', fontsize=14)
    axes[2].legend(fontsize=14); axes[2].grid(alpha=0.3); axes[2].tick_params(labelsize=13)

    plt.tight_layout()
    plot_save_path = r"D:\allen\DLR\predictions\\" + f"\\transformer_custom_loss_{CURRENT_AXIS}_axis_training_curves.png"
    plt.savefig(plot_save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✅ Training curve plot saved to: {plot_save_path}")
    print(f"\nDONE — {CURRENT_AXIS.upper()}-axis Transformer Custom Combined Loss training complete!")

    print("\n" + "="*60)
    print("[TIMING SUMMARY] Transformer Custom Loss Training:")
    print(f"  {elapsed:.2f} minutes  ({elapsed*60:.1f} seconds)")
    print("="*60 + "\n")
