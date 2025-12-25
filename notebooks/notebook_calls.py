import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")

with app.setup:
    from notebook_defs import func_test, func_call_test


@app.function
def func_call_test_agg():
    func_test()
    func_call_test


@app.cell
def _():
    func_call_test_agg()
    return


if __name__ == "__main__":
    app.run()
