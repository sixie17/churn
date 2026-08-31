import sys
import os
sys.path.append(os.path.abspath('..'))

from utils.tf_mlp import calculate_auc
import numpy as np


"""
  Math functions which will be used in this impl
"""

def xavier_init(shape):
    in_dim, out_dim = shape
    xavier_limit = np.sqrt(6.)/np.sqrt(in_dim + out_dim)
    weight_vals = np.random.uniform(-xavier_limit, xavier_limit, size=(in_dim, out_dim))
    return weight_vals


def identity(x):
    return x


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
      return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def cross_entropy_loss(y_pred, y):
      y_pred = np.clip(y_pred, 1e-15, 1.0 - 1e-15)  
      loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
      return loss

def compute_activation_derivative(Z, dA, activation_type='relu'):
    """
    Computes dZ = dA * derivative(Z)
    
    Parameters:
    Z              : Pre-activation matrix from the forward pass (X @ W + b)
    dA             : Upstream gradient (gradient of loss with respect to layer output A)
    activation_type: String specifying 'identity', 'relu', or 'sigmoid'
    """
    if activation_type == 'relu':
        # Derivative is 1 if Z > 0, else 0
        return dA * (Z > 0)
        
    elif activation_type == 'sigmoid':
        # Derivative of sigmoid(Z) is sigmoid(Z) * (1 - sigmoid(Z))
        s = sigmoid(Z)
        return dA * (s * (1.0 - s))
        
    elif activation_type == 'identity':
        # Derivative of x is 1, so dZ is exactly dA
        return dA * 1.0
        
    else:
        raise ValueError(f"Unknown activation type: {activation_type}")


"""
  helper 
"""
def train_mlp_model(model, optimizer, X_train, y_train, X_val, y_val, epochs=10, batch_size=32):
    """
    Main execution loop managing dataset slicing, iteration logging, and validation evaluation.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train).reshape(-1, 1)
    X_val = np.asarray(X_val)
    y_val = np.asarray(y_val).reshape(-1, 1)

    num_samples = X_train.shape[0]
    num_features = X_train.shape[1]
    print("samples", num_samples)
    print("features", num_features)
    best_auc = -1.0
    best_params = None
    
    for epoch in range(epochs):
        indices = np.arange(num_samples)
        np.random.shuffle(indices)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]
        
        epoch_losses = []
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            X_batch = X_shuffled[start_idx:end_idx]
            y_batch = y_shuffled[start_idx:end_idx]
  
            batch_loss = model.train_step(X_batch, y_batch, optimizer)
            epoch_losses.append(batch_loss)
            
        val_loss, val_auc = model.evaluate(X_val, y_val)
        mean_train_loss = np.mean(epoch_losses)
        
        # --- CHECK AND SAVE BEST MODEL STATE ---
        if val_auc > best_auc:
            best_auc = val_auc
            best_params = model.get_weights_and_biases()
            print(f"-> Epoch {epoch+1:02d}: New best Val AUC achieved: {best_auc:.4f}! Saving parameters...")
        
        print(f"Epoch {epoch+1:02d}/{epochs:02d} | "
              f"Train Loss: {mean_train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val AUC: {val_auc:.4f}")
              
    # Return the optimal state parameters back to the main script context
    return best_params

"""
  classes
"""


class Layer():
  """
    A simple dense layer impl in numpy
  """
  def __init__(self, out_dim, weight_init=xavier_init, activation_type='identity'):
        self.out_dim = out_dim
        self.weight_init = weight_init
        self.activation_type = activation_type
        
        # Resolve the actual function mapping from type string
        if activation_type == 'relu': self.activation_fn = relu
        elif activation_type == 'sigmoid': self.activation_fn = sigmoid
        else: self.activation_fn = identity
            
        self.is_built = False
        
        self.x_input = None
        self.z = None
        self.w = None
        self.b = None

  def forward(self, x):
      if not self.is_built:
          in_dim = x.shape[1]
          self.w = self.weight_init((in_dim, self.out_dim))
          self.b = np.zeros((1, self.out_dim))
          self.is_built = True
          
      self.x_input = x
      self.z = x @ self.w + self.b
      return self.activation_fn(self.z)


class NPMLP():
    def __init__(self, layers):
        self.layers = layers

    def __call__(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def get_weights_and_biases(self):
        """Returns a deep copy of all layers' weights and biases."""
        state = []
        for layer in self.layers:
            state.append({
                'w': layer.w.copy(),  # .copy() is vital to prevent reference updates
                'b': layer.b.copy()
            })
        return state

    def set_weights_and_biases(self, state):
        """Restores the weights and biases into the layers."""
        for i, layer_state in enumerate(state):
            self.layers[i].w = layer_state['w'].copy()
            self.layers[i].b = layer_state['b'].copy()
    
    def train_step(self, x_batch, y_batch, optimizer):
        """
        Executes a single forward pass, gradient calculation, and Adam update step.
        """
        activation = x_batch
        for layer in self.layers:
            activation = layer.forward(activation)
        y_pred = activation
        
        loss = cross_entropy_loss(y_pred, y_batch)
        
        dZ = y_pred - y_batch
        m = x_batch.shape[0]
        
        optimizer.t += 1
        
        for i in reversed(range(len(self.layers))):
            layer = self.layers[i]
            
            # Compute layer specific parameter gradients
            dW = (layer.x_input.T @ dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m
            
            dX = dZ @ layer.w.T
            
            layer.w = optimizer.update(layer.w, dW, f'W_{i}')
            layer.b = optimizer.update(layer.b, db, f'b_{i}')
            
            if i > 0:
                prev_layer = self.layers[i - 1]
                dZ = compute_activation_derivative(prev_layer.z, dX, activation_type=prev_layer.activation_type)
                
        return loss
    def evaluate(self, x_val, y_val):
        """
        Inferences validation/test datasets and scores using provided calculate_auc.
        """
        y_pred = self.__call__(x_val)
        loss = cross_entropy_loss(y_pred, y_val)
        
        auc_score = calculate_auc(y_val.flatten(), y_pred.flatten())
        return loss, auc_score


class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, param, grad, param_name):
        """
        param: numpy array (the weights/biases to update)
        grad: numpy array (the gradients dW or db)
        param_name: string (unique identifier key like 'W1', 'b1')
        """
        if param_name not in self.m:
            self.m[param_name] = np.zeros_like(param)
            self.v[param_name] = np.zeros_like(param)
            

        self.m[param_name] = self.beta1 * self.m[param_name] + (1 - self.beta1) * grad
        self.v[param_name] = self.beta2 * self.v[param_name] + (1 - self.beta2) * (grad ** 2)

        m_corrected = self.m[param_name] / (1 - self.beta1 ** self.t)
        v_corrected = self.v[param_name] / (1 - self.beta2 ** self.t)
        
        param -= self.lr * m_corrected / (np.sqrt(v_corrected) + self.eps)
        return param

  


