# gen_softmax_testinput.py
# Generates N test vectors (each of length V_LEN) and writes them in the same format
# as /mnt/data/test.input: an optional header (copied from example), then for each
# sample a line with "1" and then a line with 10 space-separated integers.
#
# Configure fixed-point format (TOTAL_BITS, FRAC_BITS, SIGNED) to match your VHDL.

import numpy as np
from pathlib import Path
import math

# ---------- CONFIG ----------
EXAMPLE_PATH = Path('test.input')         # example to copy header from (if present)
OUT_PATH     = Path('generated_test.input')
N_SAMPLES    = 1000
V_LEN        = 10
SEED         = 0

# Fixed-point config: adjust to match your VHDL
SIGNED       = True
TOTAL_BITS   = 12
INP_FRAC_BITS    = 6   # e.g., Q4.11
OUT_FRAC_BITS     = 12   # e.g., Q3.8
# ----------------------------

def float_to_fixed(value, exp=3, frac=8, saturate=True):
    """
    Convert float(s) -> sign-magnitude binary strings.

    Parameters
    ----------
    value : scalar or numpy.ndarray
        Input float(s).
    exp : int
        Number of integer bits (for Qx.y where x=exp). Example: Q3.8 -> exp=3.
    frac : int
        Number of fractional bits (y in Qx.y).
    saturate : bool
        If True clamp magnitudes to representable range; else raise ValueError on overflow.

    Returns
    -------
    str or list
        If input is scalar -> a single binary string (e.g. '0xxxxxxxxxxx').
        If input is array-like -> nested Python list of binary strings matching the input shape.
    """
    # Validate
    total_mag_bits = int(exp) + int(frac)            # magnitude bits (integer + frac)
    if total_mag_bits <= 0:
        raise ValueError("exp + frac must be positive integers")

    # Convert to numpy array
    arr = np.asarray(value, dtype=np.float64)

    # Compute scale and limits
    scale = 1 << frac
    max_mag = (1 << total_mag_bits) - 1   # e.g. for Q3.8 -> (1<<11)-1 = 2047
    fmt_width = 1 + total_mag_bits        # sign bit + magnitude bits, e.g. 12

    # Compute magnitude and sign
    abs_vals = np.abs(arr)
    raw_abs = np.rint(abs_vals * scale).astype(np.int64)   # rounded magnitudes

    if not saturate:
        # if any exceed max_mag raise with indices
        over_idx = np.where(raw_abs > max_mag)
        if over_idx[0].size:
            # prepare a short message with up to first few offending indices
            idx_preview = list(zip(*(o.tolist() for o in over_idx)))[:5]
            raise ValueError(f"{raw_abs[over_idx].size} value(s) overflow representable range (max_mag={max_mag}). "
                             f"Example indices: {idx_preview}")
    else:
        raw_abs = np.minimum(raw_abs, max_mag)

    # sign: preserve -0.0 using signbit
    sign_bits = np.signbit(arr).astype(np.int64)  # True for negative values (including -0.0)

    # pack into integer: [sign << total_mag_bits] | raw_abs
    packed = (sign_bits << total_mag_bits) | raw_abs

    # format to binary strings with leading zeros
    # vectorize format call
    vectorized_format = np.vectorize(lambda x: format(int(x), '0{}b'.format(fmt_width)), otypes=[object])
    bin_array = vectorized_format(packed)

    # Return scalar string for scalar input, otherwise nested list matching shape
    if arr.shape == ():
        return str(bin_array.item())
    else:
        return bin_array.reshape(arr.shape).tolist()

def copy_header_from_example(example_path, max_lines=200):
    """Return header lines (comments starting with '#') from example file."""
    if not example_path.exists():
        return []
    header = []
    with example_path.open('r') as f:
        for i, ln in enumerate(f):
            if i >= max_lines:
                break
            s = ln.rstrip('\n')
            if s.strip().startswith('#'):
                header.append(s)
            else:
                # stop once we reach the first non-comment line (preserve comment block only)
                break
    return header

def generate_vectors(n_samples, v_len, seed=0):
    """Generate floating point vectors. Adjust distribution as needed."""
    rng = np.random.default_rng(seed)
    # default: normal(0,1). Change to suit your use-case.
    return rng.normal(loc=0.0, scale=1.0, size=(n_samples, v_len))

def write_testfile(out_path, header_lines, quant_inputs,quant_outputs):
    """
    Write file with optional header_lines, then for each sample:
      line with exactly "1"
      line with V_LEN integers separated by single spaces
    """
    with out_path.open('w') as f:
        # write header if provided
        for hl in header_lines:
            f.write(hl + '\n')
        # data blocks
        for i in range(len(quant_inputs)):
            input_line = f"##### Test #{i+1}:  "
            input_line += ' '.join(["X_"+str(j) for j in range(V_LEN)]) + ' = \n'
            input_line += "  "
            input_line += ' '.join(map(str, quant_inputs[i])) + '\n'
            output_line = f"#  Expected outputs for  "
            output_line += ' '.join(["RX_"+str(j) for j in range(V_LEN)]) + '\n'
            output_line += ' '.join([" 1 "+j for j in map(str, quant_outputs[i])]) + '\n'
            f.write(input_line+ output_line)


def main():
    header = ["# TestBench input file, generated by FloPoCo:"]
    floats = generate_vectors(N_SAMPLES, V_LEN, seed=SEED)
    floats_out = np.exp(floats)
    floats_softmax = floats_out / np.sum(floats_out, axis=1, keepdims=True)  # softmax normalization

    quant_inputs = float_to_fixed(floats, TOTAL_BITS - INP_FRAC_BITS, INP_FRAC_BITS )
    quant_outputs = float_to_fixed(floats_softmax, TOTAL_BITS - OUT_FRAC_BITS, OUT_FRAC_BITS)
    write_testfile(OUT_PATH, header, quant_inputs,quant_outputs)
    print(f"Wrote {N_SAMPLES} samples (vectors of length {V_LEN}) to {OUT_PATH}")
    if header:
        print(f"Copied {len(header)} header comment lines from {EXAMPLE_PATH}")

if __name__ == '__main__':
    main()
