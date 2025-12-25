import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")

# Dependencies used in the reusable functions have to be defined here
with app.setup:
    import os 
    import sys

# Functions have to be defined at the very top without any other dependencies
@app.function
def func_test():
    print(sys.path)

# Functions can call each other but cannot depend on other components in the file
@app.function
def func_call_test(param):
    print(param)
    func_test()

# These functions can be called across other files and projects
@app.cell
def _():
    func_test()
    return

# And also the function with dependencies
@app.cell
def _():
    func_call_test("hi")
    return

# This script now can be called with both options:
#     python notebooks/notebook_defs.py
# and
#     marimo run notebooks/notebook_defs.py
if __name__ == "__main__":
    app.run()

