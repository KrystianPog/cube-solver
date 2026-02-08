"""Main entry point for the Dash application."""

from dash import Dash

from App import callbacks, layout

app = Dash(__name__)

app.layout = layout()
callbacks(app)


if __name__ == "__main__":
    app.run(debug=True)
