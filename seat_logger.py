import pandas as pd
from datetime import datetime

def log_data(total, occupied, free):

    data = {
        "time":[datetime.now()],
        "total":[total],
        "occupied":[occupied],
        "free":[free]
    }

    df = pd.DataFrame(data)

    df.to_csv("data/seat_log.csv", mode='a', header=False, index=False)