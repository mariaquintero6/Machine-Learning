from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

modelo = joblib.load("modelo_precio_casas.pkl")
columnas = joblib.load("columnas_modelo_precio_casas.pkl")

app = FastAPI(title="Bienvenido a la API de prediccion precio casas")

class Casa(BaseModel):
    superficie: float
    habitaciones: int
    antiguedad: int
    ubicacion: int  # 0 para urbano, 1 para rural

@app.post("/predict/")
def predict(data: Casa):
    x_new = pd.DataFrame([[data.superficie, data.habitaciones, data.antiguedad, data.ubicacion]], columns=columnas)
    prediccion = modelo.predict(x_new)
    return {"precio_predicho": prediccion[0]}

@app.get("/")
def home():
    return {"message": "Bienvenido a la API de predicción de precios de casas"}