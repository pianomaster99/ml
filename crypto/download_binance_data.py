import requests
import hashlib

BASE_URL = "https://data.binance.vision/data/"

BTCUSDT_DIR = "spot/monthly/klines/BTCUSDT/5m/"

klines_columns = ["Open time", 
                  "Open", 
                  "High", 
                  "Low",
                  "Close", 
                  "Volume",
                  "Close time", 
                  "Quote asset volume",
                  "Number of trades", 
                  "Taker buy base asset volume",
                  "Taker buy quote asset volume",
                  "Ignore"]

def download_data(input_dir, output_dir, prefix, month, year, end_month, end_year):
    while (year != end_year or month != end_month):
        year_str = str(year)
        month_str = str(month)
        if (month < 10):
            month_str = "0" + month_str
        file = prefix + year_str + "-" + month_str + ".zip"
        URL = BASE_URL + input_dir + file
        response = requests.get(URL)
        cresponse = requests.get(URL + ".CHECKSUM")
        if (response.status_code != 200 or cresponse.status_code != 200):
            print(URL + ": " + str(response.status_code))
        else:
            checksum = hashlib.sha256(response.content).hexdigest()
            if (checksum != cresponse.content.decode('utf-8').split()[0]):
                print(f"Checksum failed for {month_str}/{year_str}")
                print(checksum, cresponse.content.decode('utf-8').split()[0])
                return
            with open(output_dir + str(year) + "-" + str(month) + ".zip", "wb") as f:
                f.write(response.content)
        
        month += 1
        if (month == 13):
            month = 1
            year += 1