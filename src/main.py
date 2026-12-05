"""Main entry point for the Dash application."""

import logging

from dash import Dash

from app import callbacks, layout

logging.getLogger("werkzeug").setLevel(logging.ERROR)

app = Dash(__name__)

app.layout = layout()
callbacks(app)


if __name__ == "__main__":
    app.run(debug=False)