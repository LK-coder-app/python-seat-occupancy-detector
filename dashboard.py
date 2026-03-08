from flask import Flask
import pandas as pd

app = Flask(__name__)

@app.route("/")

def home():

    data = pd.read_csv("data/seat_log.csv")

    last = data.iloc[-1]

    return f"""
    <h1>Seat Occupancy Dashboard</h1>
    <h2>Total Seats: {last['total']}</h2>
    <h2>Occupied Seats: {last['occupied']}</h2>
    <h2>Free Seats: {last['free']}</h2>
    """

app.run(debug=True)