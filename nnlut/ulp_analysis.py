import numpy as np
import struct
import math


class ULPErrorAnalyzer:
    """
    ULP (Unit in the Last Place) error analyzer for floating-point operations
    Based on the methodology from the ReHIT paper, adapted for parallel softmax architectures
    """

    def __init__(self, precision='fp32'):
        """
        Initialize ULP analyzer for different precisions
        precision: 'fp16', 'fp32', or 'fp64'
        """
        self.precision = precision
        if precision == 'fp16':
            self.mantissa_bits = 10
            self.exponent_bits = 5
            self.bias = 15
            self.dtype = np.float16
        elif precision == 'fp32':
            self.mantissa_bits = 23
            self.exponent_bits = 8
            self.bias = 127
            self.dtype = np.float32
        elif precision == 'fp64':
            self.mantissa_bits = 52
            self.exponent_bits = 11
            self.bias = 1023
            self.dtype = np.float64
        else:
            raise ValueError("Unsupported precision")

    def get_ulp(self, x):
        """
        Calculate ULP for a given floating-point number x
        """
        if np.isnan(x) or np.isinf(x):
            return np.nan

        if x == 0.0:
            return np.finfo(self.dtype).tiny

        # Get the exponent of x
        if self.precision == 'fp32':
            bits = struct.unpack('>I', struct.pack('>f', abs(x)))[0]
            exponent = ((bits >> self.mantissa_bits) & ((1 << self.exponent_bits) - 1)) - self.bias
        elif self.precision == 'fp64':
            bits = struct.unpack('>Q', struct.pack('>d', abs(x)))[0]
            exponent = ((bits >> self.mantissa_bits) & ((1 << self.exponent_bits) - 1)) - self.bias
        else:  # fp16
            x32 = np.float32(x)
            bits = struct.unpack('>I', struct.pack('>f', abs(x32)))[0]
            exponent = ((bits >> 23) & 0xFF) - 127

        ulp = 2.0 ** (exponent - self.mantissa_bits)
        return ulp

    def calculate_ulp_error(self, computed_value, reference_value):
        """
        Calculate ULP error between computed and reference values
        """
        if np.isnan(computed_value) or np.isnan(reference_value):
            return np.nan

        diff = abs(computed_value - reference_value)
        ulp = self.get_ulp(reference_value)

        if ulp == 0:
            return np.inf if diff != 0 else 0

        return diff / ulp

    def softmax_reference(self, x):
        """
        Reference softmax implementation using high precision
        """
        x = np.array(x, dtype=np.float64)
        x_max = np.max(x)
        exp_x = np.exp(x - x_max)
        return exp_x / np.sum(exp_x)

    def analyze_parallel_softmax_components(self, exp_func, div_func, num_tests=100000,
                                            vector_sizes=None):
        """
        Comprehensive analysis for parallel softmax implementation

        exp_func: Your exponential function implementation
        div_func: Your division function implementation
        num_tests: Number of random test vectors
        vector_sizes: List of specific vector sizes to test (optional)
        """
        if vector_sizes is None:
            vector_sizes = [2, 4, 8, 16, 32, 64, 128]  # Common softmax sizes

        results = {}

        for vec_size in vector_sizes:
            print(f"\nTesting vector size: {vec_size}")

            exp_errors = []
            div_errors = []
            overall_errors = []
            accumulator_errors = []

            num_tests_per_size = max(1000, num_tests // len(vector_sizes))

            for i in range(num_tests_per_size):
                # Generate test vector
                if self.precision == 'fp16':
                    test_input = np.random.uniform(-8, 8, vec_size).astype(np.float16)
                elif self.precision == 'fp32':
                    test_input = np.random.uniform(-50, 50, vec_size).astype(np.float32)
                else:
                    test_input = np.random.uniform(-100, 100, vec_size).astype(np.float64)

                # Step 1: Max finding and subtraction (hardware perfect)
                x_max = np.max(test_input)
                shifted_input = test_input - x_max

                # Step 2: Parallel exponential computation
                exp_computed = []
                exp_reference = np.exp(shifted_input, dtype=np.float64)

                for x in shifted_input:
                    exp_val = exp_func(x)
                    exp_computed.append(exp_val)

                exp_computed = np.array(exp_computed, dtype=self.dtype)
                exp_ref_typed = exp_reference.astype(self.dtype)

                # Analyze exponential errors
                for j in range(len(exp_computed)):
                    exp_ulp_error = self.calculate_ulp_error(exp_computed[j], exp_ref_typed[j])
                    if not np.isnan(exp_ulp_error):
                        exp_errors.append(exp_ulp_error)

                # Step 3: Accumulation
                sum_computed = np.sum(exp_computed)
                sum_reference = np.sum(exp_ref_typed)

                # Analyze accumulator error
                acc_ulp_error = self.calculate_ulp_error(sum_computed, sum_reference)
                if not np.isnan(acc_ulp_error):
                    accumulator_errors.append(acc_ulp_error)

                # Step 4: Parallel division
                softmax_computed = []
                for exp_val in exp_computed:
                    div_result = div_func(exp_val, sum_computed)
                    softmax_computed.append(div_result)

                softmax_computed = np.array(softmax_computed, dtype=self.dtype)

                # Reference division
                softmax_ref_intermediate = exp_ref_typed / sum_reference

                # Analyze division errors
                for j in range(len(softmax_computed)):
                    div_ulp_error = self.calculate_ulp_error(
                        softmax_computed[j], softmax_ref_intermediate[j]
                    )
                    if not np.isnan(div_ulp_error):
                        div_errors.append(div_ulp_error)

                # Overall softmax accuracy
                reference_softmax = self.softmax_reference(test_input).astype(self.dtype)
                for j in range(len(softmax_computed)):
                    overall_ulp = self.calculate_ulp_error(
                        softmax_computed[j], reference_softmax[j]
                    )
                    if not np.isnan(overall_ulp):
                        overall_errors.append(overall_ulp)

            # Store results for this vector size
            results[vec_size] = {
                'exp_max_ulp': np.max(exp_errors) if exp_errors else 0,
                'exp_avg_ulp': np.mean(exp_errors) if exp_errors else 0,
                'exp_99th': np.percentile(exp_errors, 99) if exp_errors else 0,

                'div_max_ulp': np.max(div_errors) if div_errors else 0,
                'div_avg_ulp': np.mean(div_errors) if div_errors else 0,
                'div_99th': np.percentile(div_errors, 99) if div_errors else 0,

                'acc_max_ulp': np.max(accumulator_errors) if accumulator_errors else 0,
                'acc_avg_ulp': np.mean(accumulator_errors) if accumulator_errors else 0,

                'overall_max_ulp': np.max(overall_errors) if overall_errors else 0,
                'overall_avg_ulp': np.mean(overall_errors) if overall_errors else 0,
                'overall_99th': np.percentile(overall_errors, 99) if overall_errors else 0,
                'within_1_ulp_percent': np.sum(np.array(overall_errors) <= 1.0) / len(
                    overall_errors) * 100 if overall_errors else 0,

                'samples': len(overall_errors)
            }

        return results

    def print_analysis_report(self, results):
        """
        Print a comprehensive analysis report
        """
        print("\n" + "=" * 80)
        print(f"PARALLEL SOFTMAX ULP ANALYSIS REPORT ({self.precision.upper()})")
        print("=" * 80)

        print(
            f"{'Vector Size':<12} {'Exp Max':<10} {'Div Max':<10} {'Acc Max':<10} {'Overall Max':<12} {'Within 1 ULP':<12}")
        print("-" * 80)

        worst_exp = 0
        worst_div = 0
        worst_overall = 0

        for vec_size in sorted(results.keys()):
            data = results[vec_size]
            worst_exp = max(worst_exp, data['exp_max_ulp'])
            worst_div = max(worst_div, data['div_max_ulp'])
            worst_overall = max(worst_overall, data['overall_max_ulp'])

            print(f"{vec_size:<12} {data['exp_max_ulp']:<10.3f} {data['div_max_ulp']:<10.3f} "
                  f"{data['acc_max_ulp']:<10.3f} {data['overall_max_ulp']:<12.3f} {data['within_1_ulp_percent']:<12.1f}%")

        print("\n" + "=" * 80)
        print("COMPONENT ANALYSIS SUMMARY")
        print("=" * 80)
        print(f"Worst-case Exponential ULP Error: {worst_exp:.3f}")
        print(f"Worst-case Division ULP Error: {worst_div:.3f}")
        print(f"Worst-case Overall ULP Error: {worst_overall:.3f}")

        # Error budget analysis
        print(f"\nERROR BUDGET ANALYSIS:")
        print(f"- Target: < 1.0 ULP (industry standard)")
        print(f"- ReHIT paper achieved: 0.78 ULP")
        print(f"- Your implementation: {worst_overall:.3f} ULP")

        if worst_overall < 1.0:
            print("✓ PASS: Meets < 1 ULP requirement")
        else:
            print("✗ FAIL: Exceeds 1 ULP requirement")
            print("  Consider: Higher precision intermediate calculations")
            print("           Improved exponential/division algorithms")


# Example implementations for testing
def example_exp_fp32(x):
    """Example exponential - replace with your hardware implementation"""
    return np.exp(np.float32(x), dtype=np.float32)


def example_div_fp32(numerator, denominator):
    """Example division - replace with your hardware implementation"""
    return np.float32(numerator) / np.float32(denominator)


def example_exp_fp16(x):
    """Example exponential for FP16"""
    return np.exp(np.float16(x)).astype(np.float16)


def example_div_fp16(numerator, denominator):
    """Example division for FP16"""
    return np.float16(numerator) / np.float16(denominator)


# Demonstration
if __name__ == "__main__":
    print("PARALLEL SOFTMAX ULP ANALYSIS")
    print("Replace example_exp_* and example_div_* with your actual hardware implementations")

    # Test FP32
    #analyzer_fp32 = ULPErrorAnalyzer('fp32')
    #results_fp32 = analyzer_fp32.analyze_parallel_softmax_components(
    #    example_exp_fp32, example_div_fp32,
    #    num_tests=20000,
    #    vector_sizes=[4, 8, 16, 64]
    #)
    #analyzer_fp32.print_analysis_report(results_fp32)

    # Test FP16
    print("\n\n")
    analyzer_fp16 = ULPErrorAnalyzer('fp16')
    results_fp16 = analyzer_fp16.analyze_parallel_softmax_components(
        example_exp_fp16, example_div_fp16,
        num_tests=20000,
        vector_sizes=[4, 8, 16, 64]
    )
    analyzer_fp16.print_analysis_report(results_fp16)

    # Individual component testing
    #print("\n" + "=" * 80)
    #print("INDIVIDUAL COMPONENT TESTING EXAMPLE")
    #print("=" * 80)

    #test_vals = [-2.0, -1.0, 0.0, 1.0, 2.0]
    #print("Testing individual exponential function:")

    #for val in test_vals:
    #   computed = example_exp_fp32(val)
    #    reference = np.exp(val, dtype=np.float32)
    #    ulp_error = analyzer_fp32.calculate_ulp_error(computed, reference)
    #    print(f"exp({val:4.1f}): computed={computed:.6f}, reference={reference:.6f}, ULP error={ulp_error:.3f}")