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


def generate_dataset(size: int = 10000, input_range: Tuple[float, float] = (-5.0, 0.0)):
    """
    Generate dataset for training NN-LUT to approximate e^x.
    Following the paper's suggestion for exponential function input range.
    """
    # Generate random inputs from uniform distribution
    x_data = np.random.uniform(size=size, low=input_range[0], high=input_range[1])
    #x_data = x_data - np.max(x_data)


    # Calculate target outputs: e^x
    y_data = np.log(x_data)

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
        nn.init.uniform_(model.hidden.weight, 0.1, 2.0)
        nn.init.uniform_(model.hidden.bias, -1.0, 1.0)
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


def evaluate_approximation(model: NNLUT, converter: LUTConverter,
                           test_range: Tuple[float, float] = (-5.0, 0.0)):
    """
    Evaluate the approximation accuracy of both NN and LUT implementations.
    """
    # Generate test data
    x_test = np.linspace(test_range[0], test_range[1], 1000)
    y_true = np.log(x_test)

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

def float_to_q3_8(value):
    """
    Converts a float to a 12-bit Q3.8 fixed-point binary string.
    - 1 sign bit, 3 integer bits, 8 fractional bits.
    Range: [-8.0, 7.99609375].
    """
    # Scale by 2^8 and round to nearest integer
    raw = int(round(value * (1 << 8)))

    # Check for overflow
    min_raw = -(1 << 11)      # -2048
    max_raw = (1 << 11) - 1   # +2047
    if raw < min_raw or raw > max_raw:
        raise ValueError(f"Value {value} out of range for Q3.8 fixed‑point")

    # Convert negative values to two's‑complement
    if raw < 0:
        raw = (1 << 12) + raw  # wrap around

    # Format as 12-bit binary
    return format(raw, '012b')

def save_lut_data(converter: LUTConverter, filepath: str):
    all_values = [*converter.breakpoints, *(p for params in converter.lut_params for p in params)]

    # 2) Compute needed exponent‐bit width and bias
    exponents = [math.floor(math.log2(abs(v))) for v in all_values if v != 0]
    min_exp, max_exp = min(exponents), max(exponents)
    exp_range = max_exp - min_exp
    exp_bits = max(1, math.ceil(math.log2(exp_range + 1)))   # number of bits to encode [min_exp…max_exp]
    bias = -min_exp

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

    print(f"Saving LUT in format with {exp_bits} exponent bits and bias {bias}")

    with open("breakpoints.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{float_to_q3_8(bp)}\",\n"
            )
    with open("slope.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{float_to_q3_8(s)}\",\n"
            )
    with open("intercept.txt", 'w') as f:
        for bp, (s, t) in zip(converter.breakpoints, converter.lut_params):
            f.write(
                f"\"{float_to_q3_8(t)}\",\n"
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
    mask = (x_test >= -3) & (x_test <= -1)
    plt.plot(x_test[mask], y_true[mask], 'k-', label='True e^x', linewidth=2)
    plt.plot(x_test[mask], y_nn_pred[mask], 'r--', label='NN Approximation', linewidth=2)
    plt.plot(x_test[mask], y_lut_pred[mask], 'b:', label='LUT Approximation', linewidth=2)

    # Add breakpoints in zoom region
    for bp in breakpoints:
        if -3 <= bp <= -1:
            plt.axvline(x=bp, color='gray', linestyle=':', alpha=0.7)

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
    def q3_8_to_float(b):
        raw = int(b, 2)
        if raw & (1 << 11):    # sign bit set → negative
            raw -= (1 << 12)
        return raw / (1 << 8)

    with open(filename, 'r') as f:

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

                print(f"Line {lineno}: {values[0]:.6f}, {values[1]:.6f}, {values[2]:.6f}")



def main():
    """
    Main function to demonstrate NN-LUT implementation.
    """
    print("NN-LUT Implementation for log Approximation")
    print("=" * 50)

    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    # Configuration
    NUM_NEURONS = 300  # As used in the paper
    INPUT_RANGE = (0, 8)  # For exponential function as in paper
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
        'function': 'log',
        'neurons': NUM_NEURONS,
        'epochs': EPOCHS,
        'learning_rate': LEARNING_RATE
    }
    """
    torch.save(model.state_dict(), 'nn_lut_model.pth')

    print("NN-LUT implementation completed successfully!")

    return model, converter, losses


if __name__ == "__main__":
    model, converter, losses = main()
    #read_three_q3_8_fixed_point('exp_orig.txt')