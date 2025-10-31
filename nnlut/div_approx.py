import numpy as np
import random
import matplotlib.pyplot as plt


class FixedPoint:
    """Fixed-point number representation"""

    def __init__(self, value, int_bits, frac_bits):
        self.int_bits = int_bits
        self.frac_bits = frac_bits
        self.total_bits = int_bits + frac_bits
        self.scale = 2 ** frac_bits

        # Convert to fixed-point representation
        if isinstance(value, (int, float)):
            self.raw_value = int(round(value * self.scale))
        else:
            self.raw_value = value

        # Apply saturation/overflow protection
        max_val = (1 << (self.total_bits - 1)) - 1
        min_val = -(1 << (self.total_bits - 1))
        self.raw_value = max(min_val, min(max_val, self.raw_value))

    def to_float(self):
        """Convert back to floating point"""
        return self.raw_value / self.scale

    def __add__(self, other):
        if isinstance(other, FixedPoint):
            # Assume same format for simplicity
            result_raw = self.raw_value + other.raw_value
        else:
            other_fp = FixedPoint(other, self.int_bits, self.frac_bits)
            result_raw = self.raw_value + other_fp.raw_value
        return FixedPoint(result_raw / self.scale, self.int_bits, self.frac_bits)

    def __sub__(self, other):
        if isinstance(other, FixedPoint):
            result_raw = self.raw_value - other.raw_value
        else:
            other_fp = FixedPoint(other, self.int_bits, self.frac_bits)
            result_raw = self.raw_value - other_fp.raw_value
        return FixedPoint(result_raw / self.scale, self.int_bits, self.frac_bits)

    def __repr__(self):
        return f"FixedPoint({self.to_float():.6f}, {self.int_bits}, {self.frac_bits})"


def leading_one_detector(fp_num):
    """
    Hardware Leading One Detector simulation
    Returns normalized mantissa F and shift amount S where num = F * 2^S, F ∈ [1, 2)
    """
    value = abs(fp_num.to_float())

    if value == 0:
        return FixedPoint(1.0, fp_num.int_bits, fp_num.frac_bits), 0

    # Find the position of the most significant bit
    shift_amount = 0
    normalized_value = value

    # Normalize to [1, 2) range
    while normalized_value >= 2.0:
        normalized_value /= 2.0
        shift_amount += 1

    while normalized_value < 1.0:
        normalized_value *= 2.0
        shift_amount -= 1

    # Create fixed-point representation of normalized mantissa
    mantissa = FixedPoint(normalized_value, fp_num.int_bits, fp_num.frac_bits)

    return mantissa, shift_amount


def approximate_log_division(f1, f2):
    """
    Approximate log2(f1) - log2(f2) as (f1 - f2)
    This is the key approximation from the paper
    """
    return f1 - f2


def hardware_division_approximate(numerator_fp, denominator_fp):
    """
    Simulate the hardware division process from the paper:
    1. Apply Leading One Detector (LOD) to both inputs
    2. Use linear approximation: log2(F) ≈ F
    3. Compute division in log domain
    4. Convert back to linear domain
    """

    # Step 1: Leading One Detection
    f1, s1 = leading_one_detector(numerator_fp)
    f2, s2 = leading_one_detector(denominator_fp)

    # Step 2: Linear approximation of logarithms
    log_diff_approx = approximate_log_division(f1, f2)
    shift_diff = s1 - s2

    # Step 3: Combine results
    # Result = 2^(shift_diff + log_diff_approx)

    # Convert log difference back to linear domain
    # Since we used linear approximation, we need to "undo" it approximately
    linear_factor = log_diff_approx.to_float()

    # Apply power of 2 scaling
    if shift_diff >= 0:
        result_value = linear_factor * (2 ** shift_diff)
    else:
        result_value = linear_factor / (2 ** abs(shift_diff))

    # Handle the approximation error by adding a correction factor
    # This simulates the "remainder omission" mentioned in the paper
    #correction = 0.95  # Empirical correction factor
    #result_value *= correction

    # Create result as fixed-point with appropriate bit-width
    # Using numerator format for result
    result_fp = FixedPoint(result_value, numerator_fp.int_bits, numerator_fp.frac_bits)

    return result_fp


def calculate_ulp_error(approx_val, exact_val, frac_bits):
    """
    Calculate ULP (Unit in the Last Place) error
    ULP is the spacing between representable values
    """
    ulp = 2 ** (-frac_bits)
    ulp_error = abs(approx_val - exact_val) / ulp
    return ulp_error


def run_simulation():
    """Run the complete simulation with 1000 samples"""

    print("Hardware Division Process Simulation")
    print("=" * 50)
    print(f"Numerator format: sfix(5, -11) - 5 integer bits, 11 fractional bits")
    print(f"Denominator format: sfix(9, -11) - 9 integer bits, 11 fractional bits")
    print(f"Numerator range: (0, 1]")
    print(f"Denominator range: [{10 * 2 ** -11:.6f}, 10]")
    print()

    # Generate test data
    num_samples = 1000

    # Numerator: random numbers in (0, 1]
    # Denominator: random numbers in [10*2^-11, 10]
    min_denom = 10 * (2 ** -11)  # ~0.00488
    max_denom = 10.0

    numerators = []
    denominators = []
    exact_results = []
    approx_results = []
    errors = []
    ulp_errors = []

    random.seed(42)  # For reproducibility

    for i in range(num_samples):
        # Generate random inputs
        num_val = random.uniform(0.001, 1.0)  # Avoid exactly 0
        denom_val = random.uniform(min_denom, max_denom)

        # Create fixed-point representations
        num_fp = FixedPoint(num_val, 5, 11)  # sfix(5, -11)
        denom_fp = FixedPoint(denom_val, 9, 11)  # sfix(9, -11)

        # Calculate exact division (floating point reference)
        exact_result = num_fp.to_float() / denom_fp.to_float()

        # Calculate approximate division using hardware method
        approx_fp = hardware_division_approximate(num_fp, denom_fp)
        approx_result = approx_fp.to_float()

        # Calculate errors
        absolute_error = abs(approx_result - exact_result)
        ulp_error = calculate_ulp_error(approx_result, exact_result, 11)

        # Store results
        numerators.append(num_fp.to_float())
        denominators.append(denom_fp.to_float())
        exact_results.append(exact_result)
        approx_results.append(approx_result)
        errors.append(absolute_error)
        ulp_errors.append(ulp_error)

        # Print first few results for verification
        if i < 5:
            print(f"Sample {i + 1}:")
            print(f"  Numerator: {num_fp.to_float():.6f}")
            print(f"  Denominator: {denom_fp.to_float():.6f}")
            print(f"  Exact result: {exact_result:.6f}")
            print(f"  Approx result: {approx_result:.6f}")
            print(f"  Absolute error: {absolute_error:.8f}")
            print(f"  ULP error: {ulp_error:.2f}")
            print()

    # Calculate statistics
    mae = np.mean(errors)
    max_error = np.max(errors)
    min_error = np.min(errors)
    std_error = np.std(errors)

    mean_ulp_error = np.mean(ulp_errors)
    max_ulp_error = np.max(ulp_errors)
    min_ulp_error = np.min(ulp_errors)

    # Calculate relative errors
    relative_errors = [abs(approx - exact) / abs(exact) if exact != 0 else 0
                       for approx, exact in zip(approx_results, exact_results)]
    mean_relative_error = np.mean(relative_errors) * 100  # Convert to percentage

    print("SIMULATION RESULTS")
    print("=" * 50)
    print(f"Number of samples: {num_samples}")
    print(f"Mean Absolute Error (MAE): {mae:.8f}")
    print(f"Maximum Absolute Error: {max_error:.8f}")
    print(f"Minimum Absolute Error: {min_error:.8f}")
    print(f"Standard Deviation: {std_error:.8f}")
    print(f"Mean Relative Error: {mean_relative_error:.4f}%")
    print()
    print("ULP ERROR ANALYSIS:")
    print(f"Mean ULP Error: {mean_ulp_error:.2f}")
    print(f"Maximum ULP Error: {max_ulp_error:.2f}")
    print(f"Minimum ULP Error: {min_ulp_error:.2f}")
    print(f"ULP = 2^(-11) = {2 ** -11:.8f}")
    print()

    # Error distribution analysis
    error_ranges = [
        (0, 0.001, "< 0.001"),
        (0.001, 0.01, "0.001-0.01"),
        (0.01, 0.1, "0.01-0.1"),
        (0.1, float('inf'), "> 0.1")
    ]

    print("ERROR DISTRIBUTION:")
    for min_err, max_err, label in error_ranges:
        count = sum(1 for err in errors if min_err <= err < max_err)
        percentage = (count / num_samples) * 100
        print(f"  {label}: {count} samples ({percentage:.1f}%)")

    # Create visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # Plot 1: Scatter plot of exact vs approximate results
    ax1.scatter(exact_results, approx_results, alpha=0.6, s=20)
    ax1.plot([min(exact_results), max(exact_results)],
             [min(exact_results), max(exact_results)], 'r--', label='Perfect accuracy')
    ax1.set_xlabel('Exact Result')
    ax1.set_ylabel('Approximate Result')
    ax1.set_title('Exact vs Approximate Division Results')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Error histogram
    ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Absolute Error')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Absolute Errors')
    ax2.grid(True, alpha=0.3)

    # Plot 3: ULP error histogram
    ax3.hist(ulp_errors, bins=50, alpha=0.7, edgecolor='black', color='orange')
    ax3.set_xlabel('ULP Error')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Distribution of ULP Errors')
    ax3.grid(True, alpha=0.3)

    # Plot 4: Error vs input magnitude
    input_magnitudes = [num / denom for num, denom in zip(numerators, denominators)]
    ax4.scatter(input_magnitudes, errors, alpha=0.6, s=20, c='green')
    ax4.set_xlabel('Result Magnitude (Numerator/Denominator)')
    ax4.set_ylabel('Absolute Error')
    ax4.set_title('Error vs Result Magnitude')
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('division_approximation_analysis.png', dpi=300)

    return {
        'mae': mae,
        'max_error': max_error,
        'mean_ulp_error': mean_ulp_error,
        'max_ulp_error': max_ulp_error,
        'mean_relative_error': mean_relative_error,
        'errors': errors,
        'ulp_errors': ulp_errors,
        'numerators': numerators,
        'denominators': denominators,
        'exact_results': exact_results,
        'approx_results': approx_results
    }


if __name__ == "__main__":
    results = run_simulation()