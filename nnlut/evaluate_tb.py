#!/usr/bin/env python3
"""
Softmax Analysis Script
Analyzes FloPoCo Softmax operator results by computing MAE and KL divergence
"""
import json
import math
import struct

import numpy as np
import re
from typing import List, Tuple, Dict, Optional
import argparse
import pandas as pd



msbIn = 4
lsbIn = -11
msbOut = 0
lsbOut = -15
wE = 5
wF = 10
output_signed = True

number_formats = {
    'Rsum':{'msb':4,'lsb':-11},
'convFP_sum':{'wE':wE,'wF':wF},
    'RSub':{'msb':6,'lsb':-11},
    'Rexp':{'msb':0,'lsb':-11},
    'convFP':{'wE':wE,'wF':wF},
    'div':{'wE':wE,'wF':wF},
    'RX':{'msb':0,'lsb':-15},
}


class LUTConverter:
    """
    Converts trained NN-LUT to hardware-friendly Look-Up Table format.
    """

    def __init__(self):

        self.breakpoints = []
        self.lut_params = []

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
        prod = s_quant * x_quant
        _,prod_quant = float_to_fixed(prod,13,-11,True)
        _, res_quant = float_to_fixed(prod_quant + t_quant,0,-11,True)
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
    expected_length = msbIn - lsbIn + 1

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
                    val = parse_binary_to_float(inp, True, msbIn, lsbIn)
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
                        min_val = parse_binary_to_float(tokens[j + 1], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        max_val = parse_binary_to_float(tokens[j + 2], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        test_expected.append(('2', min_val, max_val))
                        j += 3
                    else:
                        break
                elif tokens[j] == '-2':  # Indicates 2 values follow (min, max)
                    if j + 2 < len(tokens):
                        min_val = parse_binary_to_float(tokens[j + 1], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        max_val = parse_binary_to_float(tokens[j + 2], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        test_expected.append(('-2', min_val, max_val))
                        j += 3
                    else:
                        break
                elif tokens[j] == '3':  # Indicates 2 values follow (min, max)
                    if j + 3 < len(tokens):
                        min_val = parse_binary_to_float(tokens[j + 1], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        near_val = parse_binary_to_float(tokens[j + 2], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        max_val = parse_binary_to_float(tokens[j + 3], output_signed, msbOut, lsbOut)  # ufix(0,12)
                        test_expected.append(('3', min_val, near_val, max_val))
                        j += 4
                    else:
                        break
                elif tokens[j] == '1':  # Single value (min=max)
                    if j + 1 < len(tokens):
                        val = parse_binary_to_float(tokens[j + 1], output_signed, msbOut, lsbOut)
                        test_expected.append((val, val))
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
                        format_key = key.split('_')[0]
                        if format_key in ['convFP', 'div']:
                            if key == 'convFP_sum':
                                row_data[key] = parse_binary_to_nfloat(value, number_formats[key]['wE'],
                                                                       number_formats[key]['wF'])
                            else:
                                row_data[key] = parse_binary_to_nfloat(value, number_formats[format_key]['wE'],
                                                                       number_formats[format_key]['wF'])
                        else:
                            row_data[key] = parse_binary_to_float(value, True, number_formats[format_key]['msb'], number_formats[format_key]['lsb'])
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
    expected_length = msbOut - lsbOut + 1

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
                float_val = parse_binary_to_float(val, output_signed, msbOut, lsbOut)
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



def ulp_of_float(x: float, wE: int = 5, wF: int = 10) -> float:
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

def ulp_of_fix(lsb:float) -> float:
    """ Compute ULP spacing for fixed-point with given LSB position """
    return 2.0 ** lsb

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
        f1 = parse_binary_to_float(b1,True,6,-11)
        f2 = parse_binary_to_float(b2,True,6,-11)
        f3 = parse_binary_to_float(b3,True,6,-11)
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

def analyze_operations(df, inputs):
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
        'subtract': {'mae': [], 'ulps': [], 'mse':[]},
        'exponential': {'mae': [], 'ulps': [], 'mse':[]},
        'convFP': {'mae': [], 'ulps': [], 'mse':[]},
        'accumulation': {'mae': [], 'ulps': [], 'mse':[]},
        'convFP_sum': {'mae': [], 'ulps': [], 'mse':[]},
        'div_fp': {'mae': [], 'ulps': [], 'mse':[]},
        'output': {'mae': [], 'ulps': [], 'mse':[]},
    }

    read_three_q3_8_fixed_point('exp_table_bin.csv')
    converter = LUTConverter()
    converter.load_from_csv('exp_table_orig.csv')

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



        sub_mae = []
        # 1. Subtract operation analysis
        for i in range(num_inputs):
            hw_sub = row.get(f'RSub_{i}', np.nan)

            if not np.isnan(hw_sub):
                error = np.abs(hw_sub - ref_subtract[i])
                error_sq = (hw_sub - ref_subtract[i]) ** 2
                ulp = ulp_of_fix(lsbIn)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                results['subtract']['mae'].append(error)
                results['subtract']['mse'].append(error_sq)

                if not np.isnan(ulps) and np.isfinite(ulps):
                    results['subtract']['ulps'].append(ulps)



        exp_mae = []
        # 2. Exponential operation analysis
        for i in range(num_inputs):
            hw_exp = row.get(f'Rexp_{i}', np.nan)#converter.lut_forward_hardware(float_to_fixed(ref_subtract[i],6,-11,True)[1])
            if not np.isnan(hw_exp):
                error = np.abs(hw_exp - ref_exp[i])
                error_sq = (hw_exp - ref_exp[i]) ** 2
                ulp = ulp_of_fix(number_formats['Rexp']['lsb'])
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                results['exponential']['mae'].append(error)
                results['exponential']['mse'].append(error_sq)


                if not np.isnan(ulps) and np.isfinite(ulps):
                    results['exponential']['ulps'].append(ulps)



        # 3. ConvFP operation analysis
        for i in range(num_inputs):
            hw_exp = row.get(f'convFP_{i}', np.nan)
            if not np.isnan(hw_exp):
                error = np.abs(hw_exp - ref_exp[i])
                error_sq = (hw_exp - ref_exp[i]) ** 2
                ulp = ulp_of_float(ref_exp[i], wE, wF)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                results['convFP']['mae'].append(error)
                results['convFP']['mse'].append(error_sq)

                if not np.isnan(ulps) and np.isfinite(ulps):
                    results['convFP']['ulps'].append(ulps)

        sum_mae = []
        # 4. Accumulation (summation) analysis
        hw_sum = row.get('Rsum', np.nan)
        if not np.isnan(hw_sum):
            error = np.abs(hw_sum - ref_sum)
            error_sq = (hw_sum - ref_sum) ** 2
            ulp = ulp_of_fix(number_formats['Rsum']['lsb'])
            ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

            results['accumulation']['mae'].append(error)
            results['accumulation']['mse'].append(error_sq)


            if not np.isnan(ulps) and np.isfinite(ulps):
                results['accumulation']['ulps'].append(ulps)



        # 5. ConvFP_sum operation analysis
        hw_sum = row.get('convFP_sum', np.nan)
        if not np.isnan(hw_sum):
            error = np.abs(hw_sum - ref_sum)
            error_sq = (hw_sum - ref_sum) ** 2
            ulp = ulp_of_float(ref_sum, wE, wF)
            ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

            results['convFP_sum']['mae'].append(error)
            results['convFP_sum']['mse'].append(error_sq)

            if not np.isnan(ulps) and np.isfinite(ulps):
                results['convFP_sum']['ulps'].append(ulps)


        div_mae_ = []
        # 6. Division operation analysis (final softmax outputs)
        for i in range(num_inputs):
            hw_div = row.get(f'div_{i}', np.nan)
            if not np.isnan(hw_div):
                error = np.abs(hw_div - ref_division[i])
                error_sq = (hw_div - ref_division[i]) ** 2
                ulp = ulp_of_float(ref_division[i], wE, wF)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                results['div_fp']['mae'].append(error)
                results['div_fp']['mse'].append(error_sq)

                div_mae_.append(error)
                if not np.isnan(ulps) and np.isfinite(ulps):
                    results['div_fp']['ulps'].append(ulps)


        # 7. Final output analysis
        for i in range(num_inputs):
            hw_div = row.get(f'RX_{i}', np.nan)
            #print( f"Test {idx}, Output {i}, HW: {hw_div}, Ref: {ref_division[i]}")
            if not np.isnan(hw_div):
                error = np.abs(hw_div - ref_division[i])
                error_sq = (hw_div - ref_division[i]) ** 2
                ulp = ulp_of_fix(lsbOut)
                ulps = error / ulp if ulp != 0 and not np.isnan(ulp) else np.nan

                results['output']['mae'].append(error)
                results['output']['mse'].append(error_sq)
                #results['sum_all']['mae'][idx][i] += np.abs(div_mae_[i] - error)
                if not np.isnan(ulps) and np.isfinite(ulps):
                    results['output']['ulps'].append(ulps)
                    #results['sum_all']['ulps'][idx][i] += ulps


        #8. sum of all outputs


    # Compute statistics for each operation
    summary = {}
    for op_name, data in results.items():
        mae_vals = data['mae']
        ulp_vals = data['ulps']
        '''if op_name == 'sum_all':
            summary[op_name] = {
                'mae_mean': np.mean(mae_vals,axis=1) if mae_vals else np.nan,
                'mae_max': np.max(mae_vals,axis=1) if mae_vals else np.nan,
                'ulps_mean': np.mean(ulp_vals,axis=1) if ulp_vals else np.nan,
                'ulps_median': np.median(ulp_vals,axis=1) if ulp_vals else np.nan,
                'ulps_max': np.max(ulp_vals,axis=1) if ulp_vals else np.nan,
                'count': len(mae_vals)
            }
        else:'''
        summary[op_name] = {
            'mae_mean': np.mean(mae_vals) if mae_vals else np.nan,
            'mae_max': np.max(mae_vals) if mae_vals else np.nan,
            'mse_mean': np.mean(data['mse']) if data['mse'] else np.nan,
            'mse_max': np.max(data['mse']) if data['mse'] else np.nan,
            'ulps_mean': np.mean(ulp_vals) if ulp_vals else np.nan,
            'ulps_median': np.median(ulp_vals) if ulp_vals else np.nan,
            'ulps_max': np.max(ulp_vals) if ulp_vals else np.nan,
            'count': len(mae_vals)
        }

    json.dump(results, open("summary_exp.json","w"), indent=4)

    return summary




def compute_mae(actual: List[List[float]], expected: List[List[float]]) -> float:
    """
    Compute Mean Absolute Error between actual outputs and expected interval midpoints
    """
    total_error = 0.0
    total_count = 0

    for i, (act_test, exp_test) in enumerate(zip(actual, expected)):
        if len(act_test) != len(exp_test):
            print(f"Warning: Test {i + 1} has mismatched output counts: {len(act_test)} vs {len(exp_test)}")
            continue
        for j, (act_val, exp_vals) in enumerate(zip(act_test, exp_test)):
            error = abs(act_val - exp_vals)
            total_error += error
            total_count += 1

        '''for j, (act_val, exp_vals) in enumerate(zip(act_test, exp_test)):
            # Use midpoint of expected interval
            if exp_vals[0] == '3':
                exp_mid = (exp_vals[1] + exp_vals[2] + exp_vals[3]) / 3.0
                error = abs(act_val - exp_mid)
                total_error += error
            elif exp_vals[0] == '2':
                exp_mid = (exp_vals[1] + exp_vals[2]) / 2.0
                error = abs(act_val - exp_mid)
                total_error += error
            elif exp_vals[0] == '-2':
                error = int(not (act_val == exp_vals[1] or act_val == exp_vals[2]))
                total_error += error

            total_count += 1'''

    return total_error / total_count if total_count > 0 else float('inf')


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

    input_file = 'test_nnlut_4_11_0_15_opt.input'
    output_file = 'Softmax_nnlut4_11_0_15_10_opt.output'
    num_outputs = 10

    print("Parsing input file...")
    inputs, expected_outputs = parse_input_file(input_file)
    print(f"Found {len(inputs)} test cases with {len(inputs[0]) if inputs else 0} inputs each")

    print("Parsing output file...")
    actual_outputs = parse_file_to_dataframe(output_file)
    actual_outputs.to_csv("parsed_output.csv", index=False)
    print(f"Found {len(actual_outputs)} output test cases")

    '''if len(inputs) != len(actual_outputs):
        print(f"Warning: Mismatch in test case counts: {len(inputs)} inputs vs {len(actual_outputs)} outputs")
        min_tests = min(len(inputs), len(actual_outputs))
        inputs = inputs[:min_tests]
        expected_outputs = expected_outputs[:min_tests]
        actual_outputs = actual_outputs[:min_tests]

    # Compute reference softmax for each test
    print("Computing reference softmax...")
    reference_outputs = []
    for test_inputs in inputs:
        ref_output = softmax_reference(test_inputs)
        reference_outputs.append(ref_output)

    reference_fixed_outputs = []
    for ref_test in reference_outputs:
        fixed_test = []
        for val in ref_test:
            _, qfloat = float_to_fixed(val, msbOut, lsbOut, output_signed, tie_to_even=True)
            fixed_test.append(qfloat)
        reference_fixed_outputs.append(fixed_test)

    # Compute metrics
    print("\n" + "=" * 50)
    print("ANALYSIS RESULTS")
    print("=" * 50)

    mae = compute_mae(actual_outputs, reference_fixed_outputs)
    kl_div = compute_kl_divergence(actual_outputs, reference_fixed_outputs)
    ulp = mae / (2 ** lsbOut) if mae != float('inf') else float('inf')

    print(f"Mean Absolute Error (vs expected interval midpoint): {mae:.8f}")
    print(f"Mean ULP Error: {ulp:.8f}")
    print(f"KL Divergence (vs reference softmax): {kl_div:.8f}")

    # Detailed analysis of first few test cases
    if args.detailed:
        print(f"\n{'=' * 50}")
        print("DETAILED ANALYSIS")
        print("=" * 50)

        max_detail = min(args.max_detail, len(inputs))
        for i in range(max_detail):
            if i < len(actual_outputs) and i < len(expected_outputs):
                num = len(inputs) - 1 - i
                analyze_test_case(num, inputs[num], actual_outputs[num],
                                  expected_outputs[num], reference_outputs[num])'''

    print("Analyzing operations...")
    analysis_results = analyze_operations(actual_outputs, inputs)
    for operation, metrics in analysis_results.items():
        if isinstance(metrics["mae_mean"],np.float64):
            print(f"\n{operation.upper()} Operation:")
            print(f"  MAE Mean: {metrics['mae_mean']:.8f}")
            print(f"  MAE Max: {metrics['mae_max']:.8f}")
            print(f"  MSE Mean: {metrics['mse_mean']:.8f}")
            print(f"  MSE Max: {metrics['mse_max']:.8f}")
            print(f"  ULP Mean: {metrics['ulps_mean']:.2f}")
            print(f"  ULP Median: {metrics['ulps_median']:.2f}")
            print(f"  ULP Max: {metrics['ulps_max']:.2f}")
            print(f"  Count: {metrics['count']}")
        else:
            print(f"\n{operation.upper()} Operation:")
            print(f"  MAE Mean: {metrics['mae_mean']}")
            print(f"  MAE Max: {metrics['mae_max']}")
            print(f"  MSE Mean: {metrics['mse_mean']:.8f}")
            print(f"  MSE Max: {metrics['mse_max']:.8f}")
            print(f"  ULP Mean: {metrics['ulps_mean']}")
            print(f"  ULP Median: {metrics['ulps_median']}")
            print(f"  ULP Max: {metrics['ulps_max']}")
            print(f"  Count: {metrics['count']}")


if __name__ == "__main__":
    main()
