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

lsb = -11
pos_pow_of_2 = 2**(-lsb)
N = 10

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
        self._initialize_weights()

    def _initialize_weights(self):
        """
        Improved weight initialization specifically for log(x+1) approximation
        """
        with torch.no_grad():
            # Initialize first layer weights with more strategic distribution
            # Mix of positive and negative weights for better coverage
            pos_weights = torch.rand(self.num_neurons // 2, 1) * 2.0  # 0 to 2
            neg_weights = -torch.rand(self.num_neurons - self.num_neurons // 2, 1) * 2.0  # -2 to 0
            self.hidden.weight.data = torch.cat([pos_weights, neg_weights], dim=0)

            # Initialize biases to create good breakpoint distribution
            # Spread them across the input range
            self.hidden.bias.data = torch.linspace(-5, 5, self.num_neurons)

            # Initialize output weights with small random values
            self.output.weight.data = torch.randn(1, self.num_neurons) * 0.1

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
            if abs(n[i]) > 1e-8:
                breakpoint = -b[i] / n[i]
                breakpoints.append((breakpoint, i))

        # Sort breakpoints
        breakpoints.sort(key=lambda x: x[0])



        # Filter breakpoints within input range
        filtered_breakpoints = []
        indices = []
        print(breakpoints)
        for bp, idx in breakpoints:
            if input_range[0] <= bp <= input_range[1]:
                filtered_breakpoints.append(bp)
                indices.append(idx)

        # Add boundary points
        sorted_breakpoints = filtered_breakpoints
        # Add boundary points if needed
        sorted_breakpoints = [bp for bp in filtered_breakpoints]
        if not sorted_breakpoints or sorted_breakpoints[0] > input_range[0]:
            sorted_breakpoints.insert(0, input_range[0])
        if not sorted_breakpoints or sorted_breakpoints[-1] < input_range[1]:
            sorted_breakpoints.append(input_range[1])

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
        #print(f"Using LUT interval {interval_idx}: s={s}, t={t} for x={x}")
        return s * x + t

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
    uniform_samples = int(size * 0.7)
    log_samples = size - uniform_samples

    # Uniform sampling
    x_uniform = np.random.uniform(size=uniform_samples, low=input_range[0], high=input_range[1])

    # Log-spaced sampling (more points near 0 where log(x+1) changes rapidly)
    x_log = np.logspace(np.log10(0.1), np.log10(input_range[1]), log_samples)

    # Combine and shuffle
    x_data = np.concatenate([x_uniform, x_log])
    np.random.shuffle(x_data)

    # Calculate target outputs: log(x+1)
    y_data = np.log(x_data + 1)

    # Convert to tensors
    x_tensor = torch.FloatTensor(x_data).unsqueeze(1)
    y_tensor = torch.FloatTensor(y_data).unsqueeze(1)

    return x_tensor, y_tensor


def train_nn_lut(model: NNLUT, x_train: torch.Tensor, y_train: torch.Tensor,
                 epochs: int = 1000, lr: float = 0.001) -> List[float]:
    """
    Train the NN-LUT model to approximate the target function.
    """
    # Initialize weights as suggested in the paper
    #with torch.no_grad():
        # Initialize first layer weights to positive values for exponential
    #    nn.init.uniform_(model.hidden.weight,-1.0,1.0)
    #    nn.init.uniform_(model.hidden.bias,-1.0,1.0)
        # Initialize output layer weights
    #    nn.init.uniform_(model.output.weight, -1.0, 1.0)

    # Loss function and optimizer (using L1 loss as suggested in paper)
    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=lr,weight_decay=1e-5)



    losses = []

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass
        outputs = model(x_train)
        loss = criterion(outputs, y_train) * 1.0  # Scale loss by 0.5 as in the paper

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


        losses.append(loss.item())


        if (epoch + 1) % 100 == 0:
            print(f'Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.6f}')

    return losses


def quantization_aware_training(model: NNLUT, x_train: torch.Tensor, y_train: torch.Tensor,
                                epochs: int = 10000, lr: float = 0.0001):
    """
    Additional training phase that simulates quantization effects
    """
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-6)

    def quantize_simulate(x, bits=16):
        """Simulate fixed-point quantization during training"""
        scale = 2 ** (bits - 5)  # Leave some headroom
        return torch.round(x * scale) / scale

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass with simulated quantization
        hidden_out = model.relu(model.hidden(x_train))
        # Simulate quantization of hidden activations
        hidden_out = quantize_simulate(hidden_out)
        output = model.output(hidden_out)

        loss = criterion(output, y_train)
        loss.backward()

        # Quantize gradients
        for param in model.parameters():
            if param.grad is not None:
                param.grad = quantize_simulate(param.grad)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()

        if (epoch + 1) % 2000 == 0:
            print(f'QAT Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.6f}')

def relative_mse_loss(pred, target, epsilon=1e-8):
    """Relative MSE loss to handle large dynamic range"""
    relative_error = (pred - target) / (target + epsilon)
    return torch.mean(relative_error ** 2)

def evaluate_converter(converter: LUTConverter, test_range: Tuple[float, float] = (-5.0, 0.0)):
    # Generate test data
    x_test = np.linspace(test_range[0], test_range[1], 10000)

    y_true = np.log(x_test+1)

    y_lut_pred = np.array([converter.lut_forward(x) for x in x_test])

    lut_mae = np.mean(np.abs(y_true - y_lut_pred))
    print(f"LUT MAE: {lut_mae:.6f}")


def evaluate_approximation(model: NNLUT, converter: LUTConverter,
                           test_range: Tuple[float, float] = (-5.0, 0.0)):
    """
    Evaluate the approximation accuracy of both NN and LUT implementations.
    """
    #Generate test data with higher density
    x_test = np.linspace(test_range[0], test_range[1], 20000)
    y_true = np.log(x_test + 1)

    # NN predictions
    model.eval()
    with torch.no_grad():
        x_tensor = torch.FloatTensor(x_test).unsqueeze(1)
        y_nn_pred = model(x_tensor).squeeze().numpy()

    # LUT predictions
    y_lut_pred = np.array([converter.lut_forward(x) for x in x_test])

    # Calculate multiple error metrics
    nn_mae = np.mean(np.abs(y_true - y_nn_pred))
    lut_mae = np.mean(np.abs(y_true - y_lut_pred))

    nn_mse = np.mean((y_true - y_nn_pred) ** 2)
    lut_mse = np.mean((y_true - y_lut_pred) ** 2)

    nn_max_error = np.max(np.abs(y_true - y_nn_pred))
    lut_max_error = np.max(np.abs(y_true - y_lut_pred))

    print(f"Neural Network - MAE: {nn_mae:.6f}, MSE: {nn_mse:.6f}, Max Error: {nn_max_error:.6f}")
    print(f"LUT - MAE: {lut_mae:.6f}, MSE: {lut_mse:.6f}, Max Error: {lut_max_error:.6f}")
    print(f"LUT/NN MAE Ratio: {lut_mae / nn_mae:.3f}")

    return x_test, y_true, y_nn_pred, y_lut_pred


def float_to_sfix_bin(value: float, exp_bits: int, bias: int, frac_bits: int = 7) -> str:
    if value == 0:
        return '0' + '0'*exp_bits + '0'*frac_bits

    sign = '0' if value >= 0 else '1'
    v = abs(value)
    exp = math.floor(math.log2(v))
    exp = max(-bias, min(exp, (1 << exp_bits) - bias - 1))    # clamp to representable
    frac = v / (2**exp) - 1.0
    frac_scaled = int(round(frac * (2**frac_bits)))
    frac_scaled = min(frac_scaled, (1 << frac_bits) - 1)

    stored_exp = exp + bias
    exp_fmt = f"{stored_exp:0{exp_bits}b}"
    frac_fmt = f"{frac_scaled:0{frac_bits}b}"
    return f"{sign}{exp_fmt}{frac_fmt}"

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

def save_lut_data(converter: LUTConverter, filepath: str):
    all_values = [*converter.breakpoints, *(p for params in converter.lut_params for p in params)]

    # 2) Compute needed exponent‐bit width and bias


    with open("div_orig.txt", 'w') as f:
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

    df.to_csv("div_table.csv", index=False)

    df_bin = pd.DataFrame({
        'breakpoints': [parse_float_to_binary(bp,True,4,-11) for bp in breakpoints],
        'slopes': [parse_float_to_binary(s,True,4,-11) for s in slopes],
        'intercepts': [parse_float_to_binary(t,True,4,-11) for t in intercepts]
    })

    df_bin.to_csv("div_table_bin.csv", index=False)



    with open("breakpoints.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(bp,True,4,-11)}\",\n"
            )
    with open("slope.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(s,True,4,-11)}\",\n"
            )
    with open("intercept.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{parse_float_to_binary(t,True,4,-11)}\",\n"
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
    plt.plot(x_test, y_true, 'k-', label='True', linewidth=2)
    plt.plot(x_test, y_nn_pred, 'r--', label='NN Approximation', linewidth=2)
    plt.plot(x_test, y_lut_pred, 'b:', label='LUT Approximation', linewidth=2)

    # Add vertical lines for breakpoints
    for bp in breakpoints:
        plt.axvline(x=bp, color='gray', linestyle=':', alpha=0.7)

    plt.xlabel('Input (x)')
    plt.ylabel('Output (Y)')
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
    #plt.yscale('log')

    # Plot 3: Zoom in on a specific region
    plt.subplot(2, 2, 3)
    mask = (x_test >= -8) & (x_test <= -6)
    plt.plot(x_test[mask], y_true[mask], 'k-', label='True', linewidth=2)
    plt.plot(x_test[mask], y_nn_pred[mask], 'r--', label='NN Approximation', linewidth=2)
    plt.plot(x_test[mask], y_lut_pred[mask], 'b:', label='LUT Approximation', linewidth=2)

    # Add breakpoints in zoom region
    for bp in breakpoints:
        if -8 <= bp <= -6:
            plt.axvline(x=bp, color='gray', linestyle=':', alpha=0.7)
    plt.ylim(-0.002,0.002)
    plt.xlabel('Input (x)')
    plt.ylabel('Output (Y)')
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
    plt.savefig('nn_lut_DIV_results.png', dpi=300, bbox_inches='tight')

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
        f1 = q3_8_to_float(b1,9,11)
        f2 = q3_8_to_float(b2,9,11)
        f3 = q3_8_to_float(b3,9,11)
        breks.append(f1)
        slopes.append(f2)
        intercepts.append(f3)
        #print(f"Line {i+1}: {f1:.6f}, {f2:.6f}, {f3:.6f}")

    df = pd.DataFrame({
        'breakpoints': breks,
        'slopes': slopes,
        'intercepts': intercepts
    })
    df.to_csv("div_table_orig.csv", index=False)



def main():
    """
    Main function to demonstrate NN-LUT implementation.
    """
    print("NN-LUT Implementation for e^x Approximation")
    print("=" * 50)

    # Set random seeds for reproducibility
    r_seed = 42 #12 42
    torch.manual_seed(r_seed)
    np.random.seed(r_seed)
    random.seed(r_seed)

    # Configuration
    NUM_NEURONS = 35  # As used in the paper
    NEURON_SIZES = [ 10, 16,25, 32, 35,50,64,128,256]
    INPUT_RANGE = (0, N)  # For logarithm function as in paper
    DATASET_SIZE = 10000
    EPOCHS = 20000
    LEARNING_RATE = 0.0001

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

    # Step 2: Create and train model
    print("2. Creating and training NN-LUT model...")
    model = NNLUT(num_neurons=NUM_NEURONS)
    print(f"   Model architecture: 1 -> {NUM_NEURONS} -> 1")

    # Train the model
    losses = train_nn_lut(model, x_train, y_train, epochs=EPOCHS, lr=LEARNING_RATE)
    print(f"   Training completed. Final loss: {losses[-1]:.6f}")
    print()


    # Step 3: Convert to LUT
    print("4. Converting neural network to LUT...")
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
    print(f" mniustm  NN-LUT: Requires only 1 comparison + 1 MAC operation")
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
    read_three_q3_8_fixed_point('div_table_bin.csv')
    converter = LUTConverter(None)
    converter.load_from_csv('div_table_orig.csv')
    evaluate_converter(converter, test_range=(0, N))
    torch.save(model.state_dict(), 'nn_lut_div_model.pth')

    print("NN-LUT implementation completed successfully!")

    return model, converter, None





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

