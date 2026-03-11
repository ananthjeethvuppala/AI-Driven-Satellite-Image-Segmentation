# AI-Driven Satellite Image Segmentation 🛰️

A deep learning web application that performs **semantic segmentation on satellite imagery** to identify different land-cover classes such as **buildings, roads, vegetation, land, water, and unlabeled regions**.

The system allows users to **upload satellite images or fetch satellite imagery using geographic coordinates**, and then visualize segmentation results along with **class distribution analytics**.

---

## 📌 Project Overview

Satellite imagery contains valuable information about land use, urban development, and environmental changes. Manually analyzing these images is difficult and time-consuming.

This project uses a **DeepLabV3 segmentation model with a ResNet-50 backbone** to automatically classify pixels in satellite images into meaningful categories.

The application is built using **Streamlit**, allowing users to interact with the model through a simple web interface.

---

## ✨ Features

- Upload satellite images for segmentation
- Fetch satellite images using **Latitude, Longitude and Date**
- Automatic **semantic segmentation of land-cover classes**
- **Overlay visualization** of segmentation mask on original image
- **Class distribution chart** showing percentage of each class
- **Urbanization estimation** based on vegetation and land coverage
- Interactive **map visualization for selected coordinates**

---

## 🛠 Technologies Used

### Programming Language
- Python

### Libraries & Frameworks
- PyTorch
- Streamlit
- Albumentations
- NumPy
- Pandas
- Pillow (PIL)

### Satellite Data Sources
- Sentinel-2 Imagery
- ArcGIS World Imagery API

---

## 🧠 Model Architecture

The segmentation model is based on:

**DeepLabV3 + ResNet50 Backbone**

This architecture is widely used for **semantic segmentation tasks** because it captures both **local features and global context** using atrous convolution.

### Classes Predicted

| Class | Description |
|------|-------------|
| Buildings | Built structures |
| Roads | Road networks |
| Vegetation | Trees and plants |
| Land | Bare land areas |
| Water | Rivers, lakes, water bodies |
| Unlabeled | Undefined regions |

---

## 📁 Project Structure

```
AI-Driven-Satellite-Image-Segmentation
│
├── app.py
├── satellite_fetch.py
├── satellitesegmentation.ipynb
├── segmentation_results.csv
├── .gitignore
└── README.md
```

---

## 🚀 How to Run the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Application

```bash
streamlit run app.py
```

### 3. Open in Browser

```
http://localhost:8501
```

---

## 🔄 Example Workflow

1. Enter **Latitude and Longitude** or upload a satellite image  
2. Fetch satellite imagery from available sources  
3. Run the segmentation model  
4. View the **segmentation mask and overlay visualization**  
5. Analyze **class distribution statistics**

---

## 📊 Results

The application generates:

- Original satellite image
- Segmentation mask showing predicted classes
- Overlay visualization combining mask and original image
- Bar chart representing **percentage distribution of land-cover classes**

---

## 🔮 Future Improvements

- Real-time satellite data integration
- Support for multiple segmentation models
- Larger satellite image areas
- Change detection between different time periods
- Downloadable segmentation results

---

## 👨‍💻 Author

**Ananth Jeeth Vuppala**

B.Tech – Electronics and Communication Engineering  
Sreenidhi Institute of Science and Technology

GitHub:  
https://github.com/ananthjeethvuppala

---

## 📜 License

This project is intended for **educational and research purposes**.