import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
import random
import json
from datetime import datetime
from typing import Dict, Any
import math
import pandas as pd
from torch.utils.data import TensorDataset, DataLoader


class NNLUT(nn.Module):
    """
    Neural Network Look-Up Table (NN-LUT) implementation.
    A one-hidden-layer ReLU network that can be converted to LUT.
    """

    def __init__(self, num_neurons: int = 15):
        super(NNLUT, self).__init__()
        self.num_neurons = num_neurons

        # First layer: linear transformation with ReLU activation
        self.hidden = nn.Linear(1, num_neurons, bias=True)

        # Second layer: linear combination of hidden neurons
        self.output = nn.Linear(num_neurons, 1, bias=False)

        # ReLU activation
        self.relu = nn.ReLU()

    def forward(self, x):
        # Pass through hidden layer with ReLU activation
        hidden_out = self.relu(self.hidden(x))
        # Pass through output layer
        output = self.output(hidden_out)
        return output


class LUTConverter:
    """
    Converts trained NN-LUT to hardware-friendly Look-Up Table format.
    """

    def __init__(self, model: NNLUT):
        self.model = model
        self.breakpoints = []
        self.lut_params = []

    def convert_to_lut(self, input_range: Tuple[float, float] = (-5.0, 5.0)):
        """
        Convert the trained neural network to LUT parameters.
        Following the mathematical derivation from the paper.
        """
        # Extract network parameters
        with torch.no_grad():
            # First layer weights and biases
            n = self.model.hidden.weight.data.squeeze().numpy()  # Shape: [num_neurons]
            b = self.model.hidden.bias.data.numpy()  # Shape: [num_neurons]

            # Second layer weights
            m = self.model.output.weight.data.squeeze().numpy()  # Shape: [num_neurons]

        # Calculate breakpoints: -b_i/n_i for each neuron
        breakpoints = []
        for i in range(len(n)):
            if n[i] != 0:
                breakpoint = -b[i] / n[i]
                breakpoints.append((breakpoint, i))

        # Sort breakpoints
        breakpoints.sort(key=lambda x: x[0])

        # Filter breakpoints within input range
        filtered_breakpoints = []
        indices = []
        for bp, idx in breakpoints:
            if input_range[0] <= bp <= input_range[1]:
                filtered_breakpoints.append(bp)
                indices.append(idx)

        # Add boundary points
        sorted_breakpoints = [input_range[0]] + filtered_breakpoints + [input_range[1]]

        # Calculate LUT parameters for each interval
        lut_params = []

        for i in range(len(sorted_breakpoints) - 1):
            # For each interval [d_i, d_{i+1}], calculate slope s_i and intercept t_i
            x_mid = (sorted_breakpoints[i] + sorted_breakpoints[i + 1]) / 2

            # Calculate which neurons are active at this point
            s_i = 0.0  # slope
            t_i = 0.0  # intercept

            for j in range(len(n)):
                neuron_input = n[j] * x_mid + b[j]
                if neuron_input > 0:  # ReLU activation
                    s_i += m[j] * n[j]
                    t_i += m[j] * b[j]

            lut_params.append((s_i, t_i))

        self.breakpoints = sorted_breakpoints[:-1]  # Remove last boundary
        self.lut_params = lut_params

        return self.breakpoints, self.lut_params

    def lut_forward(self, x: float) -> float:
        """
        Forward pass using LUT parameters instead of neural network.
        """
        if not self.breakpoints or not self.lut_params:
            raise ValueError("LUT not converted yet. Call convert_to_lut() first.")

        # Find the appropriate interval
        interval_idx = 0
        for i, bp in enumerate(self.breakpoints):
            if x >= bp:
                interval_idx = i
            else:
                break

        # Use the last interval if x is beyond all breakpoints
        if interval_idx >= len(self.lut_params):
            interval_idx = len(self.lut_params) - 1

        # Apply linear approximation: y = s*x + t
        s, t = self.lut_params[interval_idx]
        return s * x + t

    def lut_forward_hardware(self, x: float) -> float:
        """
        Forward pass using LUT parameters instead of neural network.
        """
        if not self.breakpoints or not self.lut_params:
            raise ValueError("LUT not converted yet. Call convert_to_lut() first.")

        # Find the appropriate interval
        interval_idx = 0
        for i, bp in enumerate(self.breakpoints):
            if x >= bp:
                interval_idx = i
            else:
                break

        # Use the last interval if x is beyond all breakpoints
        if interval_idx >= len(self.lut_params):
            interval_idx = len(self.lut_params) - 1

        # Apply linear approximation: y = s*x + t
        s, t = self.lut_params[interval_idx]
        #print(f"Using LUT interval {interval_idx}: s={s}, t={t} for x={x}")
        _,s_quant = float_to_fixed(s,6,-11,True)
        _,t_quant = float_to_fixed(t,6,-11,True)
        _,x_quant = float_to_fixed(x,6,-11,True)
        prod = s_quant * x_quant + t_quant
        _,prod_quant = float_to_fixed(prod,13,-11,True)
        _, res_quant = float_to_fixed(prod_quant,0,-11,True)
        return res_quant

    def load_from_csv(self, filepath: str):
        """
        Load LUT parameters from a CSV file.
        The file should have columns: breakpoints, slopes, intercepts.
        """
        df = pd.read_csv(filepath)
        self.breakpoints = df['breakpoints'].tolist()
        self.lut_params = list(zip(df['slopes'], df['intercepts']))
        #print(f"Loaded LUT from {filepath} with {len(self.breakpoints)} breakpoints and {len(self.lut_params)} parameters.")


def generate_dataset(size: int = 10000, input_range: Tuple[float, float] = (-5.0, 0.0)):
    """
    Generate dataset for training NN-LUT to approximate e^x.
    Following the paper's suggestion for exponential function input range.
    """
    # Generate random inputs from uniform distribution
    x_data = np.random.uniform(size=size, low=input_range[0], high=input_range[1])
    x_data = x_data - np.max(x_data)


    # Calculate target outputs: e^x
    y_data = np.exp(x_data)

    # Convert to tensors
    x_tensor = torch.FloatTensor(x_data).unsqueeze(1)  # Shape: [size, 1]
    y_tensor = torch.FloatTensor(y_data).unsqueeze(1)  # Shape: [size, 1]

    return x_tensor, y_tensor


def train_nn_lut(model: NNLUT, x_train: torch.Tensor, y_train: torch.Tensor,
                 epochs: int = 1000, lr: float = 0.001) -> List[float]:
    """
    Train the NN-LUT model to approximate the target function.
    """
    # Initialize weights as suggested in the paper
    with torch.no_grad():
        # Initialize first layer weights to positive values for exponential
        nn.init.uniform_(model.hidden.weight)
        nn.init.uniform_(model.hidden.bias)
        # Initialize output layer weights
        nn.init.normal_(model.output.weight, 0.0, 0.1)

    # Loss function and optimizer (using L1 loss as suggested in paper)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    losses = []

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass
        outputs = model(x_train)
        loss = criterion(outputs, y_train) * 1.0  # Scale loss by 0.5 as in the paper

        # Backward pass
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.6f}')

    return losses


'''def train_nn_lut(model: NNLUT, x_train: torch.Tensor, y_train: torch.Tensor,
                 epochs: int = 1000, lr: float = 0.001, batch_size: int = 32,
                 shuffle: bool = True, validation_split: float = 0.0,
                 x_val: torch.Tensor = None, y_val: torch.Tensor = None) -> Tuple[List[float], List[float]]:
    """
    Train the NN-LUT model to approximate the target function using batched training.

    Args:
        model: NNLUT model to train
        x_train: Training input data
        y_train: Training target data
        epochs: Number of training epochs
        lr: Learning rate
        batch_size: Size of training batches
        shuffle: Whether to shuffle training data
        validation_split: Fraction of training data to use for validation (0.0-1.0)
        x_val: Optional separate validation input data
        y_val: Optional separate validation target data

    Returns:
        Tuple of (training_losses, validation_losses)
    """
    device = next(model.parameters()).device

    # Move data to device
    x_train = x_train.to(device)
    y_train = y_train.to(device)

    # Handle validation data
    if x_val is not None and y_val is not None:
        x_val = x_val.to(device)
        y_val = y_val.to(device)
        use_separate_validation = True
    elif validation_split > 0.0:
        # Split training data for validation
        n_samples = len(x_train)
        n_val = int(n_samples * validation_split)
        indices = torch.randperm(n_samples)

        train_indices = indices[n_val:]
        val_indices = indices[:n_val]

        x_val = x_train[val_indices]
        y_val = y_train[val_indices]
        x_train = x_train[train_indices]
        y_train = y_train[train_indices]
        use_separate_validation = True
    else:
        use_separate_validation = False

    # Create data loaders
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)

    if use_separate_validation:
        val_dataset = TensorDataset(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize weights as suggested in the paper
    with torch.no_grad():
        # Initialize first layer weights to positive values for exponential
        nn.init.uniform_(model.hidden.weight)
        nn.init.uniform_(model.hidden.bias)
        # Initialize output layer weights
        nn.init.normal_(model.output.weight, 0.0, 0.1)

    # Loss function and optimizer (using L1 loss as suggested in paper)
    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Optional learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                     patience=50)

    train_losses = []
    val_losses = []

    model.train()
    for epoch in range(epochs):
        # Training phase
        epoch_train_loss = 0.0
        num_batches = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()

            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

            # Backward pass
            loss.backward()

            # Optional gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            epoch_train_loss += loss.item()
            num_batches += 1

        # Calculate average training loss for the epoch
        avg_train_loss = epoch_train_loss / num_batches
        train_losses.append(avg_train_loss)

        # Validation phase
        if use_separate_validation:
            model.eval()
            epoch_val_loss = 0.0
            val_batches = 0

            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = model(batch_x)
                    val_loss = criterion(outputs, batch_y)
                    epoch_val_loss += val_loss.item()
                    val_batches += 1

            avg_val_loss = epoch_val_loss / val_batches
            val_losses.append(avg_val_loss)

            # Update learning rate based on validation loss
            scheduler.step(avg_val_loss)

            model.train()  # Set back to training mode

        # Print progress
        if (epoch + 1) % 100 == 0:
            if use_separate_validation:
                print(f'Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}')
            else:
                print(f'Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_train_loss:.6f}')

    return train_losses, val_losses if use_separate_validation else []'''

def evaluate_converter(converter: LUTConverter, test_range: Tuple[float, float] = (-5.0, 0.0),msb=4,lsb=-11):
    # Generate test data
    x_test = np.linspace(test_range[0], test_range[1], 10000)
    x_quant = []
    for x in x_test:
        _ ,quant = float_to_fixed(x,msb,lsb,True)
        x_quant.append(quant)

    y_true = np.exp(x_quant)

    y_lut_pred = np.array([converter.lut_forward_hardware(x) for x in x_quant])

    lut_mae = np.mean(np.abs(y_true - y_lut_pred))
    print(f"LUT MAE: {lut_mae:.6f}")



def evaluate_approximation(model: NNLUT, converter: LUTConverter,
                           test_range: Tuple[float, float] = (-5.0, 0.0)):
    """
    Evaluate the approximation accuracy of both NN and LUT implementations.
    """
    # Generate test data
    x_test = np.linspace(test_range[0], test_range[1], 10000)

    y_true = np.exp(x_test)

    # NN predictions
    model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor(x_test).unsqueeze(1)
        y_nn_pred = model(x_tensor).squeeze().numpy()

    # LUT predictions
    y_lut_pred = np.array([converter.lut_forward(x) for x in x_test])


    # Calculate errors
    nn_mae = np.mean(np.abs(y_true - y_nn_pred))
    lut_mae = np.mean(np.abs(y_true - y_lut_pred))

    print(f"Neural Network MAE: {nn_mae:.6f}")
    print(f"LUT MAE: {lut_mae:.6f}")

    return x_test, y_true, y_nn_pred, y_lut_pred


def parse_float_to_binary(float_val: float, is_signed: bool, msb: int, lsb: int) -> str:
    """
    Convert floating point value to binary string based on fixed-point format

    Args:
        float_val: Floating point value to convert
        is_signed: Whether the number is signed
        msb: Most significant bit position
        lsb: Least significant bit position

    Returns:
        Binary representation as string
    """
    if float_val == 0.0:
        return '0' * (msb - lsb + 1)

    # Scale the float value by 2^(-lsb) to get integer representation
    scaled_val = float_val / (2.0 ** lsb)

    # Round to nearest integer
    int_val = round(scaled_val)

    total_bits = msb - lsb + 1

    if is_signed:
        # Check if value is within range for signed representation
        min_val = -(1 << (total_bits - 1))
        max_val = (1 << (total_bits - 1)) - 1

        if int_val < min_val or int_val > max_val:
            raise ValueError(f"Value {float_val} is out of range for signed {total_bits}-bit representation")

        # Handle negative values using two's complement
        if int_val < 0:
            int_val = int_val + (1 << total_bits)
    else:
        # Check if value is within range for unsigned representation
        if int_val < 0 or int_val >= (1 << total_bits):
            raise ValueError(f"Value {float_val} is out of range for unsigned {total_bits}-bit representation")

    # Convert to binary and pad with leading zeros
    binary_str = format(int_val, f'0{total_bits}b')

    return binary_str

def parse_binary_to_float(binary_str: str, is_signed: bool, msb: int, lsb: int) -> float:
    """
    Convert binary string to floating point value based on fixed-point format
    Args:
        binary_str: Binary representation as string
        is_signed: Whether the number is signed
        msb: Most significant bit position
        lsb: Least significant bit position
    Returns:
        Floating point value
    """
    if not binary_str or len(binary_str) == 0:
        return 0.0

    # Input validation
    if msb < lsb:
        raise ValueError("MSB must be >= LSB")

    total_bits = msb - lsb + 1

    # Remove any '0b' prefix if present
    if binary_str.startswith('0b'):
        binary_str = binary_str[2:]

    # Pad with leading zeros if necessary
    if len(binary_str) < total_bits:
        binary_str = binary_str.zfill(total_bits)
    elif len(binary_str) > total_bits:
        # Truncate from the left if too long
        binary_str = binary_str[-total_bits:]

    # Convert binary string to integer
    int_val = int(binary_str, 2)

    if is_signed:
        # Handle two's complement for signed numbers
        if int_val >= (1 << (total_bits - 1)):
            int_val = int_val - (1 << total_bits)

    # Scale by 2^lsb to get the actual value
    return int_val * (2.0 ** lsb)




def float_to_fixed(value: float, msb: int, lsb: int, is_signed: bool, tie_to_even: bool = True) -> Tuple[int, float]:
    """
    Quantize a float to fixed-point with format sfix(msb, lsb) (or ufix if is_signed=False).
    Returns (int_repr, quantized_float_value).

    int_repr is the signed integer that represents the fixed-point (two's complement for signed).
    quantized_float_value = int_repr * (2**lsb)
    Rounding: nearest; tie-to-even if tie_to_even True.
    """
    step = 2.0 ** lsb
    # scaled value that will be rounded to integer
    scaled = value / step

    if tie_to_even:
        # numpy's rounding is tie-to-even for float64
        rounded = int(np.round(scaled))
    else:
        # round half away from zero
        rounded = int(np.floor(scaled + 0.5)) if scaled >= 0 else int(np.ceil(scaled - 0.5))

    # compute representable range
    total_bits = msb - lsb + 1
    if is_signed:
        min_int = - (1 << (total_bits - 1))
        max_int = (1 << (total_bits - 1)) - 1
    else:
        min_int = 0
        max_int = (1 << total_bits) - 1

    # saturate
    if rounded < min_int:
        rounded = min_int
    if rounded > max_int:
        rounded = max_int

    quantized_float = rounded * step
    return rounded, quantized_float


def float_to_q3_8(value,exp=5,frac=11, saturate=True):
    """
    Convert float -> 12-bit Q3.8 sign-magnitude binary string.
    Format: [sign(1)] [integer(3) + frac(8) => 11 magnitude bits]
    Range (magnitude): 0 .. 2047/256 = 7.99609375

    If saturate=True then values outside range are clamped to max magnitude;
    otherwise ValueError is raised on overflow.
    """
    scale = 1 << frac
    max_mag = (1 << exp+frac-1) - 1  # 2047

    # magnitude after scaling and rounding
    raw_abs = int(round(abs(value) * scale))

    if raw_abs > max_mag:
        if saturate:
            raw_abs = max_mag
        else:
            raise ValueError(f"Value {value} - {raw_abs} -  {max_mag} out of range for Q3.8 sign-magnitude")


    # preserve sign of -0.0 using copysign
    sign = 1 if math.copysign(1.0, value) < 0 else 0
    print(raw_abs)
    packed = (sign << exp+frac-1) | raw_abs
    print(packed)
    return format(packed, '012b')

def save_lut_data(converter: LUTConverter, filepath: str):
    all_values = [*converter.breakpoints, *(p for params in converter.lut_params for p in params)]

    # 2) Compute needed exponent‐bit width and bias


    with open("exp_orig.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"{bp}\t"
                f"{s}\t"
                f"{t}\n"
            )

    breakpoints = converter.breakpoints
    slopes = [s for s, _ in converter.lut_params]
    intercepts = [t for _, t in converter.lut_params]

    df = pd.DataFrame({
        'breakpoints': breakpoints,
        'slopes': slopes,
        'intercepts': intercepts
    })

    df.to_csv("exp_table.csv", index=False)

    df_bin = pd.DataFrame({
        'breakpoints': [parse_float_to_binary(bp,True,5,-11) for bp in breakpoints],
        'slopes': [parse_float_to_binary(s,True,5,-11) for s in slopes],
        'intercepts': [parse_float_to_binary(t,True,5,-11) for t in intercepts]
    })

    df_bin.to_csv("exp_table_bin.csv", index=False)



    with open("breakpoints.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(bp,True,5,-11)}\",\n"
            )
    with open("slope.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(s,True,5,-11)}\",\n"
            )
    with open("intercept.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(t,True,5,-11)}\",\n"
            )






def load_lut_data(filepath: str):
    """
    Load LUT data from JSON file.

    Args:
        filepath: Path to the saved JSON file

    Returns:
        Dictionary with breakpoints, lut_params, and metadata
    """
    with open(filepath, 'r') as f:
        lut_data = json.load(f)

    # Convert lut_params back to list of tuples
    lut_data['lut_params'] = [tuple(param) for param in lut_data['lut_params']]

    print(f"✓ LUT data loaded from {filepath}")
    print(f"  - {len(lut_data['breakpoints'])} breakpoints")
    print(f"  - {len(lut_data['lut_params'])} parameter pairs")

    return lut_data


def plot_results(x_test, y_true, y_nn_pred, y_lut_pred, converter, breakpoints):
    """
    Plot the approximation results and breakpoints.
    """
    plt.figure(figsize=(15, 10))

    # Plot 1: Function approximation
    plt.subplot(2, 2, 1)
    plt.plot(x_test, y_true, 'k-', label='True e^x', linewidth=2)
    plt.plot(x_test, y_nn_pred, 'r--', label='NN Approximation', linewidth=2)
    plt.plot(x_test, y_lut_pred, 'b:', label='LUT Approximation', linewidth=2)

    # Add vertical lines for breakpoints
    for bp in breakpoints:
        plt.axvline(x=bp, color='gray', linestyle=':', alpha=0.7)

    plt.xlabel('Input (x)')
    plt.ylabel('Output (e^x)')
    plt.title('Function Approximation Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 2: Error comparison
    plt.subplot(2, 2, 2)
    nn_error = np.abs(y_true - y_nn_pred)
    lut_error = np.abs(y_true - y_lut_pred)

    plt.plot(x_test, nn_error, 'r-', label='NN Error', linewidth=2)
    plt.plot(x_test, lut_error, 'b-', label='LUT Error', linewidth=2)
    plt.xlabel('Input (x)')
    plt.ylabel('Absolute Error')
    plt.title('Approximation Error')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')

    # Plot 3: Zoom in on a specific region
    plt.subplot(2, 2, 3)
    mask = (x_test >= -8) & (x_test <= -6)
    plt.plot(x_test[mask], y_true[mask], 'k-', label='True e^x', linewidth=2)
    plt.plot(x_test[mask], y_nn_pred[mask], 'r--', label='NN Approximation', linewidth=2)
    plt.plot(x_test[mask], y_lut_pred[mask], 'b:', label='LUT Approximation', linewidth=2)

    # Add breakpoints in zoom region
    for bp in breakpoints:
        if -8 <= bp <= -6:
            plt.axvline(x=bp, color='gray', linestyle=':', alpha=0.7)
    plt.ylim(-0.002,0.002)
    plt.xlabel('Input (x)')
    plt.ylabel('Output (e^x)')
    plt.title('Zoomed View (-3 to -1)')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot 4: LUT parameters visualization
    plt.subplot(2, 2, 4)
    breakpoints_extended = breakpoints + [0.0]  # Add end point for visualization
    for i, (s, t) in enumerate(converter.lut_params):
        x_start = breakpoints_extended[i]
        x_end = breakpoints_extended[i + 1] if i + 1 < len(breakpoints_extended) else x_start + 0.5
        x_segment = np.linspace(x_start, x_end, 50)
        y_segment = s * x_segment + t
        plt.plot(x_segment, y_segment, linewidth=2, label=f'Segment {i + 1}')

    plt.xlabel('Input (x)')
    plt.ylabel('Output')
    plt.title('LUT Piecewise Linear Segments')
    plt.grid(True, alpha=0.3)
    if len(converter.lut_params) <= 10:  # Only show legend if not too many segments
        plt.legend()

    plt.tight_layout()
    plt.savefig('nn_lut_results.png', dpi=300, bbox_inches='tight')

def read_three_q3_8_fixed_point(filename):
    """
    Reads a file where each line has three 12‑bit binary numbers
    (1 sign bit, 3 integer bits, 8 fractional bits), converts each to float,
    and prints them.
    """
    bin_data = pd.read_csv(filename, header=None, sep=',')



    def q3_8_to_float(b,exp_bits=5, frac_bits=11):
        raw = int(b, 2)
        if raw & (1 << exp_bits+frac_bits-1):    # sign bit set → negative
            raw -= (1 << exp_bits+frac_bits)
        return raw / (1 << frac_bits)

    breks = []
    slopes = []
    intercepts = []

    for i, row in bin_data.iterrows():

        if i == 0:
            continue

        b1, b2, b3 = str(row[0]), str(row[1]), str(row[2])
        f1 = parse_binary_to_float(b1,True,5,-11)
        f2 = parse_binary_to_float(b2,True,5,-11)
        f3 = parse_binary_to_float(b3,True,5,-11)
        breks.append(f1)
        slopes.append(f2)
        intercepts.append(f3)
        #print(f"Line {i+1}: {f1:.6f}, {f2:.6f}, {f3:.6f}")

    df = pd.DataFrame({
        'breakpoints': breks,
        'slopes': slopes,
        'intercepts': intercepts
    })
    df.to_csv("exp_table_orig.csv", index=False)

    """with open(filename, 'r') as f:

        for lineno, line in enumerate(f, start=1):
            parts = line.strip().split()
            if len(parts) != 3:
                print(f"Line {lineno}: expected 3 columns, got {len(parts)}")
                continue

            values = []


            for p in parts:
                #if len(p) != 12 or any(c not in '01' for c in p):
                #    print(f"Line {lineno}: invalid binary '{p}'")
                #    break
                values.append(float(p))
            else:
                # all three parsed successfully

                print(f"Line {lineno}: {values[0]:.6f}, {values[1]:.6f}, {values[2]:.6f}")"""



def main():
    """
    Main function to demonstrate NN-LUT implementation.
    """
    print("NN-LUT Implementation for e^x Approximation")
    print("=" * 50)

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Configuration
    NUM_NEURONS = 30# As used in the paper
    NEURON_SIZES = [10, 16, 25, 30, 32, 45, 64, 128, 256]
    INPUT_RANGE = (-32.0, 0)  # For exponential function as in paper
    DATASET_SIZE = 10000
    EPOCHS = 20000
    LEARNING_RATE = 0.0001
    BATCH_SIZE = 32
    VALIDATION_SPLIT = 0.1  # Use 10% of training data for validation


    print(f"Configuration:")
    print(f"  Number of neurons: {NUM_NEURONS}")
    print(f"  Input range: {INPUT_RANGE}")
    print(f"  Dataset size: {DATASET_SIZE}")
    print(f"  Training epochs: {EPOCHS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print()

    # Step 1: Generate dataset
    print("1. Generating dataset...")
    x_train, y_train = generate_dataset(DATASET_SIZE, INPUT_RANGE)
    print(f"   Generated {DATASET_SIZE} training samples")
    print(f"   Input range: [{x_train.min():.2f}, {x_train.max():.2f}]")
    print(f"   Output range: [{y_train.min():.6f}, {y_train.max():.2f}]")
    print()

    # Storage for all training logs
    model = NNLUT(num_neurons=NUM_NEURONS)
    losses = train_nn_lut(model, x_train, y_train, epochs=EPOCHS, lr=LEARNING_RATE)

    '''all_training_logs = {}

    for i, num_neurons in enumerate(NEURON_SIZES):
        print(f"2.{i + 1}. Training with {num_neurons} neurons...")

        # Create model
        model = NNLUT(num_neurons=num_neurons)

        # Train the model
        losses = train_nn_lut(model, x_train, y_train, epochs=EPOCHS, lr=LEARNING_RATE)

        # Extract loss every 100 epochs (including epoch 0)
        loss_every_100 = []
        for epoch in range(0, EPOCHS, 100):
            if epoch < len(losses):
                loss_every_100.append(losses[epoch])
        # Add final loss if not already included
        if (EPOCHS - 1) % 100 != 0:
            loss_every_100.append(losses[-1])

        all_training_logs[f'neurons_{num_neurons}'] = np.array(loss_every_100)

        print(f"   Final loss: {losses[-1]:.6f}")
        print(f"   Logged {len(loss_every_100)} loss values")
        print()

    # Save all training logs to numpy file
    print("3. Saving training logs...")
    np.savez('nn_lut_training_logs.npz', **all_training_logs)'''

    # Step 3: Convert to LUT
    print("3. Converting neural network to LUT...")
    converter = LUTConverter(model)
    breakpoints, lut_params = converter.convert_to_lut(INPUT_RANGE)

    print(f"   Number of breakpoints: {len(breakpoints)}")
    print(f"   Number of LUT entries: {len(lut_params)}")
    print(f"   Breakpoints: {[f'{bp:.3f}' for bp in breakpoints[:5]]}{'...' if len(breakpoints) > 5 else ''}")
    print()

    # Step 4: Evaluate approximation
    print("4. Evaluating approximation accuracy...")
    x_test, y_true, y_nn_pred, y_lut_pred = evaluate_approximation(model, converter, INPUT_RANGE)
    print()

    # Step 5: Display LUT parameters (first few entries)
    print("5. LUT Parameters (first 5 entries):")
    for i, (s, t) in enumerate(lut_params[:5]):
        print(f"   Entry {i}: slope={s:.6f}, intercept={t:.6f}")
    if len(lut_params) > 5:
        print(f"   ... and {len(lut_params) - 5} more entries")
    print()

    # Step 6: Hardware efficiency analysis
    print("6. Hardware Efficiency Analysis:")
    print(f"   Original function: Requires exponential computation")
    print(f"   NN-LUT: Requires only 1 comparison + 1 MAC operation")
    print(f"   LUT size: {len(lut_params)} entries × 2 parameters = {len(lut_params) * 2} values")
    print(f"   Memory requirement: ~{len(lut_params) * 2 * 4} bytes (assuming 32-bit float)")
    print()

    # Step 7: Plot results
    print("7. Plotting results...")
    plot_results(x_test, y_true, y_nn_pred, y_lut_pred, converter,breakpoints)

    print("8. Saving LUT data to JSON file...")
    save_lut_data(converter, 'exponential_lut.txt')
    """
    , {
        'function': 'e^x',
        'neurons': NUM_NEURONS,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE
    }
    """
    read_three_q3_8_fixed_point('exp_table_bin.csv')
    converter = LUTConverter(None)
    converter.load_from_csv('exp_table_orig.csv')
    evaluate_converter(converter, test_range=(-32.0, 0.0))
    torch.save(model.state_dict(), 'nn_lut_model.pth')

    print("NN-LUT implementation completed successfully!")

    return model, converter, losses





import numpy as np
import matplotlib.pyplot as plt

def plot_exponential():
    # Create x values in the range (-32, 0)
    read_three_q3_8_fixed_point('exp_table_bin_perf.csv')
    converter = LUTConverter(None)
    converter.load_from_csv('exp_table_orig.csv')
    x = np.linspace(-32, 0, 10000)  # 1000 points for smooth curve

    # Calculate y = e^x
    y = [converter.lut_forward(t) for t in x]

    # Create the plot
    plt.figure(figsize=(12, 8))
    plt.plot(x, y, 'b-', linewidth=2, label='y = e^x')

    # Customize the plot
    plt.xlabel('x', fontsize=14)
    plt.ylabel('y = e^x', fontsize=14)
    plt.title('Graph of y = e^x in range (-32, 0)', fontsize=16, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)

    # Set y-axis to log scale for better visualization (since values are very small)


    # Add some annotations for key points
    key_points_x = [-30, -20, -10, -5, -1, 0]
    for x_point in key_points_x:
        y_point = np.exp(x_point)
        plt.plot(x_point, y_point, 'ro', markersize=6)
        plt.annotate(f'({x_point}, {y_point:.2e})',
                    xy=(x_point, y_point),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=10,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

    # Set axis limits
    plt.xlim(-32, 0)
    #plt.ylim(1e-14, 1.1)  # Adjust y-limits for log scale

    # Improve layout
    plt.tight_layout()

    # Display the plot
    plt.savefig("exp_test_plot.png", dpi=300)


if __name__ == "__main__":
    model, converter, losses = main()
    #read_three_q3_8_fixed_point('exp_table_bin.csv')
    #converter = LUTConverter(None)
    #converter.load_from_csv('exp_table_orig.csv')
    #evaluate_converter(converter, test_range=(-32.0, 0.0),msb=6,lsb=-11)
    #print(float_to_fixed(converter.lut_forward_hardware(-2.12890625),0,-11,True))
    #plot_exponential()
    '''x = [
        [float(t) for t in ['19.984375', '-22.140625', '20.718750', '0.796875', '-27.187500', '-30.250000', '16.812500', '-30.437500', '-10.796875', '10.421875']],
        [float(t) for t in ['-11.968750', '22.703125', '0.500000', '-30.500000', '23.703125', '16.375000', '16.265625', '-12.687500', '13.421875', '-10.640625']],
        [float(t) for t in ['31.796875', '-12.484375', '30.187500', '8.968750', '-26.546875', '26.671875', '22.250000', '-24.265625', '17.562500', '-31.984375']],
    ]

    for row in x:
        data_ = np.array(row)
        data_ = data_ - np.max(data_)
        y = np.array([converter.lut_forward(v) for v in data_])
        sum_ = y.sum()
        soft = y / sum_
        print(f"Raw: {soft}")'''
