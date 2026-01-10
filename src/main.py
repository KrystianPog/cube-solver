from dash import Dash

from App.layout import layout
from App.callbacks import callbacks


app = Dash(__name__)

app.layout = layout()
callbacks(app)


if __name__ == "__main__":
    app.run(debug=True)
