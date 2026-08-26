import tensorflow as tf
import numpy as np

# GUDE: https://www.tensorflow.org/guide/core/mlp_core

def xavier_init(shape):
    """
    Xavier initialization for weights.
    Args:
        shape (tuple): Shape of the weight matrix (in_dim, out_dim).
    Returns:
        tf.Tensor: Initialized weight matrix.
    """
    in_dim, out_dim = shape
    xavier_lim = tf.sqrt(6.)/tf.sqrt(tf.cast(in_dim + out_dim, tf.float32))
    weight_vals = tf.random.uniform(shape=(in_dim, out_dim), 
                                    minval=-xavier_lim, maxval=xavier_lim, seed=22)
    return weight_vals

class DenseLayer(tf.Module):
    """
        A simple dense layer implementation using TensorFlow.
    """
    def __init__(self, out_dim, weight_init=xavier_init, activation=tf.identity):
        """
            Initializes the DenseLayer.
            out_dim: Number of output neurons.
            weight_init: Function to initialize weights. default is xavier_init.
            activation: Activation function to apply. default is identity (no activation).
            
        """
        super().__init__()
        self.out_dim = out_dim
        self.weight_init = weight_init
        self.activation = activation
        self.is_built = False

    def __call__(self, x, training=False):
        """
            Forward pass through the layer.
            x: Input tensor of shape (batch_size, in_dim).
            Returns: Output tensor after applying weights, bias, and activation.
        """
        if not self.is_built:
            in_dim = x.shape[1]
            self.w = tf.Variable(self.weight_init((in_dim, self.out_dim)), trainable=True)
            self.b = tf.Variable(tf.zeros([self.out_dim]), trainable=True)
            self.is_built = True
        return self.activation(tf.add(tf.matmul(x, self.w), self.b))

class DropoutLayer(tf.Module):
    """
    A custom Dropout layer for regularization.
    """
    def __init__(self, rate=0.5):
        super().__init__()
        self.rate = rate

    def __call__(self, x, training=False):
        """
        x: Input tensor.
        training: Boolean flag. If True, applies dropout. If False, acts as identity.
        """
        if training and self.rate > 0.0:
            return tf.nn.dropout(x, rate=self.rate)
        return x

class MLP(tf.Module):
    """
        A simple Multi-Layer Perceptron (MLP) implementation using TensorFlow.
    """
    def __init__(self, layers):
        """
            Initializes the MLP.
            layers: List of DenseLayer instances representing the network architecture.
        """
        super().__init__()
        self.layers = layers

    @tf.function
    def __call__(self, x, training=False): 
        """
            Forward pass through the MLP.
            x: Input tensor of shape (batch_size, input_dim).
            training: If True, performs dropout.
            Returns: Output tensor after passing through all layers.
        """
        for layer in self.layers:
            x = layer(x, training=training)
        return x


def calculate_auc(y_true, y_scores):
    """
    Calculates AUC-ROC from scratch without external libraries.
    it will be used to evaluate the model in the training loop implementation.
    Args:
        y_true (list or np.array): True binary labels (0 or 1).
        y_scores (list or np.array): Predicted scores (continuous values).
    Returns:
        float: AUC-ROC value between 0 and 1.
    """
    # Separate indices of positive and negative classes
    pos_indices = [i for i, label in enumerate(y_true) if label == 1]
    neg_indices = [i for i, label in enumerate(y_true) if label == 0]
    
    total_pairs = len(pos_indices) * len(neg_indices)
    if total_pairs == 0:
        return 0.0
        
    correctly_ranked_pairs = 0
    
    # Compare every positive score against every negative score
    for p_idx in pos_indices:
        for n_idx in neg_indices:
            if y_scores[p_idx] > y_scores[n_idx]:
                correctly_ranked_pairs += 1
            elif y_scores[p_idx] == y_scores[n_idx]:
                correctly_ranked_pairs += 0.5  # Handle ties
                
    return correctly_ranked_pairs / total_pairs

def cross_entropy_loss(y_pred, y):
  """
    Computes the cross-entropy loss between predicted logits and true labels.
    refer to https://www.geeksforgeeks.org/machine-learning/what-is-cross-entropy-loss-function/
  """
  sparse_ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=y_pred)
  return tf.reduce_mean(sparse_ce)


class Adam:
    """
    Adaptive Moment Estimation (Adam) optimizer implementation from scratch.
    This optimizer maintains moving averages of both the gradients and their squares,
    and uses these to adaptively adjust the learning rate for each parameter.
    """
    def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999, ep=1e-7):
      # Initialize optimizer parameters and variable slots
      self.beta_1 = beta_1
      self.beta_2 = beta_2
      self.learning_rate = learning_rate
      self.ep = ep
      self.t = 1.
      self.v_dvar, self.s_dvar = [], []
      self.built = False

    def apply_gradients(self, grads, vars):
      # Initialize variables on the first call
      if not self.built:
        for var in vars:
          v = tf.Variable(tf.zeros(shape=var.shape))
          s = tf.Variable(tf.zeros(shape=var.shape))
          self.v_dvar.append(v)
          self.s_dvar.append(s)
        self.built = True
      # Update the model variables given their gradients
      for i, (d_var, var) in enumerate(zip(grads, vars)):
        self.v_dvar[i].assign(self.beta_1*self.v_dvar[i] + (1-self.beta_1)*d_var)
        self.s_dvar[i].assign(self.beta_2*self.s_dvar[i] + (1-self.beta_2)*tf.square(d_var))
        v_dvar_bc = self.v_dvar[i]/(1-(self.beta_1**self.t))
        s_dvar_bc = self.s_dvar[i]/(1-(self.beta_2**self.t))
        var.assign_sub(self.learning_rate*(v_dvar_bc/(tf.sqrt(s_dvar_bc) + self.ep)))
      self.t += 1.
      return


def train_step(x_batch, y_batch, loss, acc, model, optimizer):
  # Update the model state given a batch of data
  with tf.GradientTape() as tape:
    y_pred = model(x_batch)
    batch_loss = loss(y_pred, y_batch)
  batch_acc = acc(y_pred, y_batch)
  grads = tape.gradient(batch_loss, model.variables)
  optimizer.apply_gradients(grads, model.variables)
  return batch_loss, batch_acc

def val_step(x_batch, y_batch, loss, model):
    y_pred = model(x_batch, training=False) # Dropout is OFF
    batch_loss = loss(y_pred, y_batch)
    return batch_loss, y_pred, y_batch

def train_model(mlp, train_data, val_data, loss, optimizer, epochs):
    train_losses, val_losses, val_accs = [], [], []

    for epoch in range(epochs):
        batch_losses_train = []
        batch_losses_val = []
        
        # Accumulators for Global AUC
        val_preds_global = []
        val_labels_global = []

        # --- Training Loop (Kept simple, you can apply global AUC here too if you want) ---
        for x_batch, y_batch in train_data:
            # Note: you'll need to remove 'acc' from train_step signature too 
            # if you stop passing it in
            with tf.GradientTape() as tape:
                y_pred = mlp(x_batch, training=True) # Dropout is ON
                batch_loss = loss(y_pred, y_batch)
            grads = tape.gradient(batch_loss, mlp.variables)
            optimizer.apply_gradients(grads, mlp.variables)
            batch_losses_train.append(batch_loss)

        # --- Validation Loop ---
        for x_batch, y_batch in val_data:
            batch_loss, y_pred, y_true = val_step(x_batch, y_batch, loss, mlp)
            batch_losses_val.append(batch_loss)
            
            # Convert logits to probabilities for the positive class (index 1)
            probs = tf.nn.softmax(y_pred)[:, 1]
            
            # Store as standard Python lists for calculate_auc
            val_preds_global.extend(probs.numpy().tolist())
            val_labels_global.extend(y_true.numpy().tolist())

        # --- Epoch Metrics ---
        train_loss = tf.reduce_mean(batch_losses_train)
        val_loss = tf.reduce_mean(batch_losses_val)
        
        # Calculate AUC once per epoch using all validation data
        val_auc = calculate_auc(val_labels_global, val_preds_global)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_auc)
        
        print(f"Epoch: {epoch}")
        print(f"Training loss: {train_loss:.3f}")
        print(f"Validation loss: {val_loss:.3f}, Global Validation AUC: {val_auc:.3f}")
        
    return train_losses, val_losses, val_accs


def auc_metric_adapter(y_pred_logits, y_batch):
    """Adapts TF logits and tensors for the custom calculate_auc function."""
    # Apply softmax to get probabilities, extract the positive class (index 1)
    probs = tf.nn.softmax(y_pred_logits)[:, 1]
    
    # Convert TF tensors to NumPy arrays
    return calculate_auc(y_batch.numpy(), probs.numpy())