#!/usr/bin/env python3
"""
Softmax Analysis Script
Analyzes FloPoCo Softmax operator results by computing MAE and KL divergence
"""
import json
import struct

import numpy as np
import re
from typing import List, Tuple, Dict,Any
import argparse
import math
import statistics

import pandas as pd

wE=5
wF=10
output_signed = True
expected_length = 1+2+wE+wF  # 1 sign + 2 extra + wE exponent + wF fraction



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

    # Convert binary string to integer
    int_val = int(binary_str, 2)
    total_bits = msb - lsb + 1

    if is_signed and len(binary_str) == total_bits:
        # Handle two's complement for signed numbers
        if int_val >= (1 << (total_bits - 1)):
            int_val = int_val - (1 << total_bits)

    # Scale by 2^lsb to get the actual value
    return int_val * (2.0 ** lsb)


def parse_binary_to_nfloat(binary_str: str, wE: int, wF: int) -> float:
    """
    Convert binary string to floating point value based on Nfloat format

    Format: |2 extra bits | 1 sign bit | wE biased exponent bits | wF fractional bits|

    Extra bits meaning:
    - 00: Zero (±0 according to sign bit)
    - 01: Normal number
    - 10: Infinity (±∞ according to sign bit)
    - 11: NaN (Not a Number)

    Args:
        binary_str: Binary representation as string
        wE: Width of exponent field in bits
        wF: Width of fractional field in bits

    Returns:
        Floating point value
    """
    import math

    if not binary_str or len(binary_str) == 0:
        return 0.0

    # Expected total length: 2 (extra) + 1 (sign) + wE (exponent) + wF (fractional)
    expected_length = 2 + 1 + wE + wF

    # Pad with leading zeros if necessary
    if len(binary_str) < expected_length:
        binary_str = binary_str.zfill(expected_length)
    elif len(binary_str) > expected_length:
        # Take the rightmost bits if string is too long
        binary_str = binary_str[-expected_length:]

    # Extract bit fields
    extra_bits = binary_str[0:2]
    sign_bit = int(binary_str[2])
    exponent_bits = binary_str[3:3 + wE]
    fractional_bits = binary_str[3 + wE:3 + wE + wF]

    # Convert to integers
    exponent_val = int(exponent_bits, 2) if exponent_bits else 0
    fractional_val = int(fractional_bits, 2) if fractional_bits else 0

    # Determine sign
    sign = -1 if sign_bit == 1 else 1

    # Process based on extra bits
    if extra_bits == "00":
        # Zero
        return 0.0 if sign == 1 else -0.0

    elif extra_bits == "01":
        # Normal number
        # Bias for exponent (typically 2^(wE-1) - 1)
        bias = (1 << (wE - 1)) - 1

        # Check for special exponent values
        if exponent_val == 0:
            # Subnormal number (exponent is 1-bias, no implicit leading 1)
            actual_exponent = 1 - bias
            mantissa = fractional_val / (1 << wF)
        else:
            # Normal number (implicit leading 1)
            actual_exponent = exponent_val - bias
            mantissa = 1.0 + fractional_val / (1 << wF)

        # Calculate final value: sign × mantissa × 2^exponent
        result = sign * mantissa * (2.0 ** actual_exponent)
        return result

    elif extra_bits == "10":
        # Infinity
        return float('inf') if sign == 1 else float('-inf')

    elif extra_bits == "11":
        # NaN
        return float('nan')

    else:
        # This shouldn't happen with 2-bit extra field
        return float('nan')

def parse_input_file(filename: str) -> Tuple[List[List[float]], List[List[Tuple[float, float]]]]:
    """
    Parse the FloPoCo test input file

    Returns:
        Tuple of (inputs, expected_outputs) where:
        - inputs: List of test cases, each containing list of input values
        - expected_outputs: List of test cases, each containing list of (min, max) tuples
    """
    inputs = []
    expected_outputs = []



    with open(filename, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith('##### Test #'):
            # Next line contains inputs
            i += 1
            input_line = lines[i].strip()

            # Extract input values (12-bit binary strings)
            input_values = input_line.split()
            test_inputs = []

            for inp in input_values:

                if len(inp) == expected_length:  # 12-bit input
                    # Convert sfix(6,6): MSB=5, LSB=-6, signed
                    val = parse_binary_to_nfloat(inp,wE, wF)
                    test_inputs.append(val)

            inputs.append(test_inputs)

            # Skip comment line and get expected outputs
            i += 2
            expected_line = lines[i].strip()

            # Parse expected outputs - format: "2 min_val max_val 2 min_val max_val ..."
            tokens = expected_line.split()
            test_expected = []

            j = 0
            while j < len(tokens):
                if tokens[j] == '2':  # Indicates 2 values follow (min, max)
                    if j + 2 < len(tokens):
                        min_val = parse_binary_to_nfloat(tokens[j + 1],wE,wF)  # ufix(0,12)
                        max_val = parse_binary_to_nfloat(tokens[j + 2],wE, wF)  # ufix(0,12)
                        test_expected.append(('2', min_val, max_val))
                        j += 3
                    else:
                        break
                elif tokens[j] == '-2':  # Indicates 2 values follow (min, max)
                    if j + 2 < len(tokens):
                        min_val = parse_binary_to_nfloat(tokens[j + 1],wE, wF)  # ufix(0,12)
                        max_val = parse_binary_to_nfloat(tokens[j + 2], wE,wF)  # ufix(0,12)
                        test_expected.append(('-2', min_val, max_val))
                        j += 3
                    else:
                        break
                elif tokens[j] == '3':  # Indicates 2 values follow (min, max)
                    if j + 3 < len(tokens):
                        min_val = parse_binary_to_nfloat(tokens[j + 1], wE,wF)  # ufix(0,12)
                        near_val = parse_binary_to_nfloat(tokens[j + 2], wE,wF)  # ufix(0,12)
                        max_val = parse_binary_to_nfloat(tokens[j + 3], wE,wF)  # ufix(0,12)
                        test_expected.append(('3', min_val, near_val, max_val))
                        j += 4
                    else:
                        break
                elif tokens[j] == '1':  # Single value (min=max)
                    if j + 1 < len(tokens):
                        val = parse_binary_to_nfloat(tokens[j + 1],wE,wF)
                        test_expected.append(('1',val))
                        j += 2
                else:
                    j += 1

            expected_outputs.append(test_expected)

        i += 1

    return inputs, expected_outputs


def parse_file_to_dataframe(file_path: str) -> pd.DataFrame:
    """
    Parse the binary data file and convert to DataFrame.

    Args:
        file_path (str): Path to the input file

    Returns:
        pd.DataFrame: DataFrame with parsed data
    """
    data_rows = []

    with open(file_path, 'r') as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            # Split by ':' to separate entry number from data
            parts = line.split(':', 1)
            if len(parts) != 2:
                continue

            entry_num = parts[0].strip()
            dict_str = parts[1].strip()

            # Remove the outer braces and split by commas
            dict_str = dict_str.strip('{}').strip()

            # Parse the dictionary-like string
            row_data = {'entry': int(entry_num)}

            # Split by commas and parse each key-value pair
            pairs = dict_str.split(',')

            for pair in pairs:
                pair = pair.strip()

                if ':' in pair:
                    key, value = pair.split(':', 1)
                    key = key.strip()
                    value = value.strip()

                    # Convert binary value to float
                    try:
                        float_val = parse_binary_to_nfloat(value,wE,wF)
                        row_data[key] = float_val
                    except (ValueError, struct.error) as e:
                        # If conversion fails, store as string
                        print(f"Warning: Could not convert {key}={value} to float: {e}")
                        row_data[key] = value

            data_rows.append(row_data)

    # Create DataFrame
    df = pd.DataFrame(data_rows)

    return df
def parse_output_file(filename: str, num_tests: int, num_outputs: int) -> List[List[float]]:
    """
    Parse the hardware output file

    Args:
        filename: Output file path
        num_tests: Expected number of test cases
        num_outputs: Number of outputs per test

    Returns:
        List of test cases, each containing list of output values
    """
    outputs = []

    with open(filename, 'r') as f:
        lines = f.readlines()

    for line in lines:

        line = line.strip()
        if not line or line.startswith('#'):
            continue

        # Split by colon to get test number and values
        parts = line.split(':', 1)

        if len(parts) != 2:
            continue

        values = parts[1].strip().split()

        test_outputs = []

        for val in values:
            if len(val) == expected_length:  # 12-bit output
                # Convert ufix(0,12): MSB=-1, LSB=-12, unsigned
                float_val = parse_binary_to_nfloat(val,wE,wF)
                test_outputs.append(float_val)

        if len(test_outputs) == num_outputs:
            outputs.append(test_outputs)

    return outputs


def softmax_reference(inputs: List[float]) -> List[float]:
    """
    Compute reference softmax implementation
    """
    x = np.array(inputs, dtype=np.float64)

    # Subtract max for numerical stability
    x_shifted = x - np.max(x)
    exp_x = np.exp(x_shifted)

    return (exp_x / np.sum(exp_x)).tolist()


def round_to_nfloat(x: float, wE: int = 5, wF: int = 10) -> float:
    """
    Round Python float x to nearest representable value in nfloat(wE,wF).
    Nearest rounding, ties -> round to nearest even fractional integer (best-effort).
    Returns Python float that equals that representable value.
    """
    if math.isnan(x): return float('nan')
    if math.isinf(x): return float('inf') if x > 0 else float('-inf')

    sign = -1.0 if math.copysign(1.0, x) < 0 else 1.0
    ax = abs(x)

    bias = (1 << (wE - 1)) - 1
    emin = 1 - bias
    # assume exponent field all-ones reserved => max_exponent_field = (1<<wE)-2
    max_exp_field = (1 << wE) - 2
    emax = max_exp_field - bias

    subnormal_spacing = 2.0 ** (emin - wF)
    smallest_normal = 2.0 ** emin

    # tiny zero
    if ax == 0.0:
        return -0.0 if sign < 0 else 0.0

    # overflow -> representable as infinity in this format
    # if ax >= 2**(emax+1) then it is too large (because max normal ~ (2 - 2^-wF)*2^emax)
    if ax >= (2.0 - 2.0**(-wF)) * (2.0 ** emax):
        return float('-inf') if sign < 0 else float('inf')

    # subnormal range
    if ax < smallest_normal:
        # round to nearest integer multiple of subnormal spacing
        m_int = int(round(ax / subnormal_spacing))
        # clamp to available subnormal integers (max value is (2**wF -1) * subnormal_spacing typically)
        max_sub_int = (1 << wF) - 1
        if m_int <= 0:
            return -0.0 if sign < 0 else 0.0
        if m_int > max_sub_int:
            # becomes smallest_normal after carry
            return sign * smallest_normal
        return sign * (m_int * subnormal_spacing)

    # normalized
    e = math.floor(math.log2(ax))
    if e > emax:
        return float('-inf') if sign < 0 else float('inf')

    # normalized mantissa in [1.0, 2.0)
    mant = ax / (2.0 ** e)  # in [1,2)
    frac = mant - 1.0       # in [0,1)
    frac_scaled = frac * (1 << wF)

    # round to nearest integer; tie-breaking: round to even
    frac_int = int(math.floor(frac_scaled + 0.5))
    # handle tie to even: when fractional part exactly .5, check evenness
    if abs((frac_scaled + 0.0) - (math.floor(frac_scaled) + 0.5)) < 1e-30:
        # exactly halfway: make even
        if (frac_int & 1) == 1:
            frac_int -= 1

    if frac_int >= (1 << wF):
        # rounding carried into implicit 1 => mantissa becomes 1.0 and exponent e+1
        frac_int = 0
        e += 1
        if e > emax:
            return float('-inf') if sign < 0 else float('inf')

    value = (1.0 + (frac_int / (1 << wF))) * (2.0 ** e)
    return sign * value


def ulp_of(x: float, wE: int = 5, wF: int = 10) -> float:
    """
    Compute ULP spacing for nfloat(wE,wF) at value x (absolute value used).

    Definition: If x lies between two consecutive floating-point numbers a and b,
    then ulp(x) = |b - a|. Otherwise, ulp(x) is the distance between the two
    finite floating-point numbers nearest x.
    """
    if math.isnan(x):
        return float('nan')
    if math.isinf(x):
        # For infinity, return ULP at the largest finite number
        bias = (1 << (wE - 1)) - 1
        emax = bias
        largest_finite_exp = emax - wF
        return 2.0 ** largest_finite_exp

    bias = (1 << (wE - 1)) - 1
    emin = 1 - bias
    emax = bias
    subnormal_spacing = 2.0 ** (emin - wF)
    smallest_normal = 2.0 ** emin

    ax = abs(x)

    # Handle zero and subnormal range
    if ax == 0.0 or ax < smallest_normal:
        return subnormal_spacing

    # For normalized numbers, find the exponent
    # math.frexp returns (mantissa, exponent) where x = mantissa * 2^exponent
    # and 0.5 <= |mantissa| < 1.0
    mantissa, exp = math.frexp(ax)
    floor_log2_x = exp - 1

    # Check if we're at a binade boundary (power of 2)
    if mantissa == 0.5:  # This means ax is exactly 2^(exp-1)
        # At binade boundary, ULP is the smaller of the two possible spacings
        if ax == smallest_normal:
            # At boundary between subnormal and normal
            return subnormal_spacing
        else:
            # At boundary between two normal binades
            current_ulp = 2.0 ** (floor_log2_x - wF)
            prev_ulp = 2.0 ** (floor_log2_x - 1 - wF)
            return prev_ulp
    else:
        # Not at binade boundary, standard case
        return 2.0 ** (floor_log2_x - wF)

'''def ulp_of(x: float, wE: int = 5, wF: int = 10) -> float:
    """
    Compute ULP spacing for nfloat(wE,wF) at value x (absolute value used).
    - Subnormal spacing = 2^(emin - wF) where emin = 1 - bias, bias = 2^(wE-1)-1
    - For normalized x >= 2^emin: ULP = 2^(floor(log2(x)) - wF)
    """
    if math.isnan(x) or math.isinf(x):
        return float('nan')
    bias = (1 << (wE - 1)) - 1
    emin = 1 - bias
    subnormal_spacing = 2.0 ** (emin - wF)
    eps = 0.5 * subnormal_spacing

    ax = abs(x)
    if ax <= eps:
        return subnormal_spacing
    # smallest normalized value:
    smallest_normal = 2.0 ** emin
    if ax < smallest_normal:
        return subnormal_spacing
    # use frexp to get exponent: x = m * 2^e with 0.5 <= |m| < 1 -> floor(log2(x)) = e-1
    e = math.frexp(ax)[1] - 1
    return 2.0 ** (e - wF)
'''

def analyze_operations(df, inputs, wE=8, wF=23):
    """
    Analyze MAE and ULP for each operation in the softmax pipeline

    Args:
        df: DataFrame with parsed hardware outputs
        inputs: List of test cases, each containing list of input values
        wE: Exponent width
        wF: Fraction width

    Returns:
        Dictionary with analysis results for each operation
    """
    results = {
        'subtract': {'mae': [], 'ulps': []},
        'exponential': {'mae': [], 'ulps': []},
        'accumulation': {'mae': [], 'ulps': []},
        'division': {'mae': [], 'ulps': []}
    }

    for idx, row in df.iterrows():
        if idx >= len(inputs):
            break

        test_inputs = inputs[idx]
        num_inputs = len(test_inputs)

        # High precision reference calculations
        max_input = max(test_inputs)
        ref_subtract = [x - max_input for x in test_inputs]

        ref_exp = [np.exp(x) for x in ref_subtract]
        ref_sum = sum(ref_exp)
        ref_division = [x / ref_sum for x in ref_exp]

        # 1. Subtract operation analysis
        temp_sub_mae = []
        temp_sub_ulps = []
        for i in range(num_inputs):
            hw_sub = row.get(f'RX_sub_{i}', np.nan)

            if not np.isnan(hw_sub):
                error = abs(hw_sub - ref_subtract[i])
                ulp = ulp_of(ref_subtract[i], wE, wF)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                temp_sub_mae.append(error)
                if not np.isnan(ulps) and np.isfinite(ulps):
                    temp_sub_ulps.append(ulps)

        results['subtract']['mae'].append(np.mean(temp_sub_mae))
        results['subtract']['ulps'].append(np.mean(temp_sub_ulps))

        # 2. Exponential operation analysis
        temp_exp_mae = []
        temp_exp_ulps = []
        for i in range(num_inputs):
            hw_exp = row.get(f'Rexp_res_{i}', np.nan)
            if not np.isnan(hw_exp):
                error = abs(hw_exp - ref_exp[i])
                ulp = ulp_of(ref_exp[i], wE, wF)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                temp_exp_mae.append(error)
                if not np.isnan(ulps) and np.isfinite(ulps):
                    temp_exp_ulps.append(ulps)

        results['exponential']['mae'].append(np.mean(temp_exp_mae))
        results['exponential']['ulps'].append(np.mean(temp_exp_ulps))

        # 3. Accumulation (summation) analysis

        hw_sum = row.get('Rsum_float', np.nan)
        if not np.isnan(hw_sum):
            error = abs(hw_sum - ref_sum)
            ulp = ulp_of(ref_sum, wE, wF)
            ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

            results['accumulation']['mae'].append(error)
            if not np.isnan(ulps) and np.isfinite(ulps):
                results['accumulation']['ulps'].append(ulps)

        # 4. Division operation analysis (final softmax outputs)
        temp_div_mae = []
        temp_div_ulps = []
        for i in range(num_inputs):
            hw_div = row.get(f'RX_{i}', np.nan)
            if not np.isnan(hw_div):
                error = abs(hw_div - ref_division[i])
                ulp = ulp_of(ref_division[i], wE, wF)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                temp_div_mae.append(error)
                if not np.isnan(ulps) and np.isfinite(ulps):
                    temp_div_ulps.append(ulps)

        results['division']['mae'].append(np.mean(temp_div_mae))
        results['division']['ulps'].append(np.mean(temp_div_ulps))


    # Compute statistics for each operation
    summary = {}
    for op_name, data in results.items():
        mae_vals = data['mae']
        ulp_vals = data['ulps']

        summary[op_name] = {
            'mae_mean': np.mean(mae_vals) if mae_vals else np.nan,
            'mae_max': np.max(mae_vals) if mae_vals else np.nan,
            'ulps_mean': np.mean(ulp_vals) if ulp_vals else np.nan,
            'ulps_median': np.median(ulp_vals) if ulp_vals else np.nan,
            'ulps_max': np.max(ulp_vals) if ulp_vals else np.nan,
            'count': len(mae_vals)
        }
    json.dump(results, open("summary_float.json", "w"), indent=4)
    return summary

def compute_mae_and_ulps(
    actual: List[List[float]],
    expected: List[List[float]],
    wE: int = 5,
    wF: int = 10,
    return_per_element: bool = False
) -> Dict[str, Any]:
    """
    Compute MAE between actual and expected and also compute ULPS per element.
    Returns a dict with:
      - mae: overall mean absolute error
      - mean_ulps, median_ulps, max_ulps
      - per_test_mae: list of MAE per test-case (if useful)
      - per_test_mean_ulps: mean ULPS per test-case
      - per_element_ulps: optional (if return_per_element True) nested list matching input shape
    """
    total_error = 0.0
    total_count = 0

    per_element_ulps: List[List[float]] = []
    per_test_mae: List[float] = []
    per_test_mean_ulps: List[float] = []
    all_ulps: List[float] = []

    for i, (act_test, exp_test) in enumerate(zip(actual, expected)):
        if len(act_test) != len(exp_test):
            print(f"Warning: Test {i + 1} has mismatched output counts: {len(act_test)} vs {len(exp_test)}")
            continue

        test_errors = []
        test_ulps = []
        for j, (act_val, exp_val) in enumerate(zip(act_test, exp_test)):
            exp_val = round_to_nfloat(exp_val, wE=wE, wF=wF)
            err = abs(act_val - exp_val)

            total_error += err
            total_count += 1
            test_errors.append(err)

            # compute ulp at the expected value (use expected as reference)
            ulp = ulp_of(exp_val, wE=wE, wF=wF)
            # if ulp is nan (expected inf/nan) then record nan; else compute ulps
            if math.isnan(ulp) or ulp == 0.0:
                ulps = float('nan')
            else:
                ulps = err / ulp
            if i == 9998:
                print(f"Debug: Test {i+1}, Output {j+1}, Actual: {act_val}, Expected: {exp_val} -> Error: {err} ULP: {ulp} ULPS: {ulps}")
            test_ulps.append(ulps)
            if not math.isnan(ulps) and math.isfinite(ulps):
                all_ulps.append(ulps)


        per_test_mae.append(sum(test_errors) / len(test_errors) if test_errors else float('inf'))
        per_test_mean_ulps.append(statistics.mean(test_ulps) if test_ulps else float('nan'))
        per_element_ulps.append(test_ulps)

    overall_mae = total_error / total_count if total_count > 0 else float('inf')

    if all_ulps:
        mean_ulps = statistics.mean(all_ulps)
        median_ulps = statistics.median(all_ulps)
        max_ulps = max(all_ulps)
    else:
        mean_ulps = median_ulps = max_ulps = float('nan')


    for i,p in enumerate(per_element_ulps):
        if any(x > 10 for x in p) and i == 9998:
            print(f"Warning: Test {i+1} has some outputs with >10 ulps error: {p}")


    result: Dict[str, Any] = {
        "mae": overall_mae,
        "mean_ulps": mean_ulps,
        "median_ulps": median_ulps,
        "max_ulps": max_ulps,
        #"per_test_mae": per_test_mae,
        #"per_test_mean_ulps": per_test_mean_ulps,
    }
    if return_per_element:
        result["per_element_ulps"] = per_element_ulps

    return result


def compute_kl_divergence(actual: List[List[float]], reference: List[List[float]]) -> float:
    """
    Compute KL divergence between actual softmax outputs and reference implementation
    """
    total_kl = 0.0
    valid_tests = 0

    for act_test, ref_test in zip(actual, reference):
        if len(act_test) != len(ref_test):
            continue

        # Convert to numpy arrays and ensure they sum to 1
        p = np.array(act_test, dtype=np.float64)
        q = np.array(ref_test, dtype=np.float64)

        # Normalize to ensure they're valid probability distributions
        p = np.maximum(p, 1e-15)  # Avoid log(0)
        q = np.maximum(q, 1e-15)

        p = p / np.sum(p)
        q = q / np.sum(q)

        # Compute KL divergence: D_KL(p||q) = sum(p * log(p/q))
        kl = np.sum(p * np.log(p / q))

        if np.isfinite(kl):
            total_kl += kl
            valid_tests += 1

    return total_kl / valid_tests if valid_tests > 0 else float('inf')


def analyze_test_case(test_num: int, inputs: List[float], actual: List[float],
                      expected: List[Tuple[float, float]], reference: List[float]):
    """
    Analyze a single test case in detail
    """
    print(f"\n=== Test Case {test_num} Analysis ===")
    print("Inputs:", [f"{x:.6f}" for x in inputs])
    print("Reference Softmax:", [f"{x:.6f}" for x in reference])
    print("Actual Output:", [f"{x:.6f}" for x in actual])

    print("\nExpected Intervals:")
    for i, exp_vals in enumerate(expected):
        if exp_vals[0] == '3':
            mid_val = (exp_vals[1] + exp_vals[2] + exp_vals[3]) / 3.0
            print(f"  Output[{i}]: [{exp_vals[1]:.6f}, {exp_vals[2]:.6f}, {exp_vals[3]:.6f}] (mid: {mid_val:.6f})")
        elif exp_vals[0] == '2':
            mid_val = (exp_vals[1] + exp_vals[2]) / 2.0
            print(f"  Output[{i}]: [{exp_vals[1]:.6f}, {exp_vals[2]:.6f}] (mid: {mid_val:.6f})")
        elif exp_vals[0] == '-2':
            print(f"  Output[{i}]: {{{exp_vals[1]:.6f}, {exp_vals[2]:.6f}}} (exact match)")

    print("\nErrors (vs interval midpoint):")
    for i, (act, exp_vals) in enumerate(zip(actual, expected)):
        if exp_vals[0] == '3':
            exp_mid = (exp_vals[1] + exp_vals[2] + exp_vals[3]) / 3.0
            error = act - exp_mid
            print(f"  Output[{i}]: {error:.6f}")
        elif exp_vals[0] == '2':
            exp_mid = (exp_vals[1] + exp_vals[2]) / 2.0
            error = act - exp_mid
            print(f"  Output[{i}]: {error:.6f}")
        elif exp_vals[0] == '-2':
            error = 0.0 if (act == exp_vals[1] or act == exp_vals[2]) else 1.0
            print(f"  Output[{i}]: {'Match' if error == 0.0 else 'No Match'}")







def main():
    parser = argparse.ArgumentParser(description='Analyze Softmax operator results')
    global wE,wF, expected_length

    parser.add_argument('precision', choices=['half', 'single'], help='Precision of the operator')


    args = parser.parse_args()
    wE = 5 if args.precision == 'half' else 8
    wF = 10 if args.precision == 'half' else 23
    expected_length = 1 + 2 + wE + wF
    input_file = "test_baseline_half_float.input" if args.precision == 'half' else "test_baseline_single_float.input"
    output_file = "Softmax_baseline_5_10_7.output" if args.precision == 'half' else "Softmax_baseline_8_23_7.output"
    print("expected_length:", expected_length)
    print("Parsing input file...")
    inputs, expected_outputs = parse_input_file(input_file)
    print(f"Found {len(inputs)} test cases with {len(inputs[0]) if inputs else 0} inputs each")

    print("Parsing output file...")
    actual_outputs = parse_file_to_dataframe(output_file)
    print(f"Found {len(actual_outputs)} output test cases")

    '''if len(inputs) != len(actual_outputs):
        print(f"Warning: Mismatch in test case counts: {len(inputs)} inputs vs {len(actual_outputs)} outputs")
        min_tests = min(len(inputs), len(actual_outputs))
        inputs = inputs[:min_tests]
        expected_outputs = expected_outputs[:min_tests]
        actual_outputs = actual_outputs[:min_tests]'''

    '''for idx in [0, 1, 2]:
        row = actual_outputs.iloc[idx]
        print(f"Test {idx}:")
        print(f"  RX_sub_0 binary: {row.get('RX_sub_0_binary', 'N/A')}")
        print(f"  Parsed value: {row.get('RX_sub_0', 'N/A')}")
        print(f"  Expected: {inputs[idx][0] - max(inputs[idx])}")

    print("Sample subtract results:")
    for i in range(5):
        hw_val = actual_outputs.iloc[i].get('RX_sub_0', 0)
        expected = inputs[i][0] - max(inputs[i])
        print(f"HW: {hw_val:.6f}, Expected: {expected:.6f}")'''

    print("Analyzing operations...")
    analysis_results = analyze_operations(actual_outputs, inputs,wE=wE,wF=wF)
    for operation, metrics in analysis_results.items():
        print(f"\n{operation.upper()} Operation:")
        print(f"  MAE Mean: {metrics['mae_mean']:.8f}")
        print(f"  MAE Max: {metrics['mae_max']:.8f}")
        print(f"  ULP Mean: {metrics['ulps_mean']:.2f}")
        print(f"  ULP Median: {metrics['ulps_median']:.2f}")
        print(f"  ULP Max: {metrics['ulps_max']:.2f}")
        print(f"  Count: {metrics['count']}")


if __name__ == "__main__":
    main()
