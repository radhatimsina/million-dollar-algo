"""bootstrap - will be replaced"""
from quant.app_main import app, server

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8050)
