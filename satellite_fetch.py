# satellite_fetch.py
import requests
import numpy as np
from PIL import Image
from io import BytesIO
from datetime import date

def get_bbox(lat, lon, km):
    delta = km / 111
    return (
        lon - delta,
        lat - delta,
        lon + delta,
        lat + delta
    )

# def apply_year_offset(lat, lon, selected_date):
#     base_year = 2020   # reference year
#     year_diff = selected_date.year - base_year

#     # 0.02 ~ about 2km shift per year
#     offset = year_diff * 0.02
#     return lat + offset, lon + offset

def fetch_satellite_image(lat, lon, selected_date, km=5, size=512):
    # -------- Future date check --------
    if selected_date > date.today():
        return "FUTURE_DATE"

    # -------- Year-based shift --------
    # lat, lon = apply_year_offset(lat, lon, selected_date)

    bbox = get_bbox(lat, lon, km)
    bbox_str = ",".join(map(str, bbox))

    url = (
        "https://services.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/export"
        f"?bbox={bbox_str}"
        "&bboxSR=4326"
        "&imageSR=4326"
        f"&size={size},{size}"
        "&format=png"
        "&f=image"
    )

    response = requests.get(url, timeout=20)
    response.raise_for_status()

    image = Image.open(BytesIO(response.content)).convert("RGB")
    return np.array(image)
