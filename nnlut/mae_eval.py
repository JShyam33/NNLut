from cocotb_tools.runner import get_runner
import os

filename = "baseline.vhdl"
top_level = "Softmax_baseline_4_11_1_16_10"

hdl_toplevel_lang = os.getenv("HDL_TOPLEVEL_LANG", "vhdl")
sim = os.getenv("SIM", "nvc")

build_test_args = []
if hdl_toplevel_lang == "vhdl" and sim == "xcelium":
    build_test_args = ["-v93"]



# equivalent to setting the PYTHONPATH environment variable

runner = get_runner(sim)
runner.build(
    sources=[filename],
    hdl_toplevel=top_level,
    always=True,
    build_args=build_test_args,
)
runner.test(
    hdl_toplevel=top_level, test_module="auto_testbench", test_args=build_test_args
)