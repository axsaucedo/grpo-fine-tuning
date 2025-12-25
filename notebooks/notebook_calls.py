import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


# Imports of reusable functions have to be done on relative path
# i.e. not possible to do from notebooks.test_notebook import ...
#    even if there is a module defined (i.e. package, __init__.py, etc)
with app.setup:
    from notebook_defs import func_test, func_call_test


# Similarly new functions can be called out
@app.function
def func_call_test_agg():
    func_test()
    func_call_test

# And similarly these can be called from cells
@app.cell
def _():
    func_call_test_agg()


if __name__ == "__main__":
    app.run()

