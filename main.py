from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import json
import os
from typing import List
import uvicorn
from pathlib import Path

# Get the base directory of the project
BASE_DIR = Path(__file__).parent.absolute()

# Configure paths using environment variables with defaults
UTILS_DIR = os.getenv('UTILS_DIR', BASE_DIR / 'utils')
MODEL_WITH_OUTLIERS = os.getenv('MODEL_WITH_OUTLIERS', UTILS_DIR / 'modelo_denuncias_2024_con_outliers.pkl')
MODEL_WITHOUT_OUTLIERS = os.getenv('MODEL_WITHOUT_OUTLIERS', UTILS_DIR / 'modelo_denuncias_2024_sin_outliers.pkl')
DEPARTMENTS_JSON = os.getenv('DEPARTMENTS_JSON', UTILS_DIR / 'modelo_denuncias_2024_departamentos.json')
DATA_CSV = os.getenv('DATA_CSV', UTILS_DIR / 'datos_agrupados.csv')

app = FastAPI(title="API Predicción de Denuncias", version="1.0.0")

class PrediccionAPI:
    def __init__(self):
        self.modelo_con_outliers = None
        self.modelo_sin_outliers = None
        self.scaler = None
        self.encoders = {}
        self.features_entrenamiento = []
        self.datos_agrupados = None
        self.dptos_con_outliers = []
        self.dptos_sin_outliers = []
        
    def cargar_modelos(self, 
                      path_modelo_con_outliers: str,
                      path_modelo_sin_outliers: str,
                      path_json_departamentos: str,
                      path_csv_datos: str):
        """Carga los modelos entrenados y datos necesarios"""
        try:
            # Cargar modelo con outliers
            modelo_con = joblib.load(path_modelo_con_outliers)
            self.modelo_con_outliers = modelo_con['modelo']
            
            # Cargar modelo sin outliers
            modelo_sin = joblib.load(path_modelo_sin_outliers)
            self.modelo_sin_outliers = modelo_sin['modelo']
            
            # Usar scaler y encoders del primer modelo (deberían ser iguales)
            self.scaler = modelo_con['scaler']
            self.encoders = modelo_con['encoders']
            self.features_entrenamiento = modelo_con['features_entrenamiento']
            
            # Cargar separación de departamentos
            with open(path_json_departamentos, 'r', encoding='utf-8') as f:
                separacion = json.load(f)
                self.dptos_con_outliers = separacion['dptos_con_outliers']
                self.dptos_sin_outliers = separacion['dptos_sin_outliers']
            
            # Cargar datos agrupados
            self.datos_agrupados = pd.read_csv(path_csv_datos)
            
            print("✅ Modelos y datos cargados exitosamente")
            return True
            
        except Exception as e:
            print(f"❌ Error cargando modelos: {e}")
            return False
    
    def obtener_tipos_delito_departamento_anio(self, departamento: str, anio: int):
        """Obtiene tipos de delito históricos para un departamento y año"""
        datos_dept = self.datos_agrupados
        
        if datos_dept.empty:
            return pd.DataFrame()
        
        tipos_delito = datos_dept[[
            'generico', 'subgenerico', 'distrito_fiscal', 
            'prov_pjfs', 'dist_pjfs', 'ubigeo_pjfs'
        ]].drop_duplicates()
        
        tipos_delito['anio_denuncia'] = anio
        tipos_delito['dpto_pjfs'] = departamento
        return tipos_delito
    
    def preparar_features_prediccion(self, datos_prediccion: pd.DataFrame):
        """Prepara features para predicción"""
        datos = datos_prediccion.copy()
        
        # Codificar variables categóricas
        features_categoricas = [
            'distrito_fiscal', 'generico', 'subgenerico',
            'dpto_pjfs', 'prov_pjfs', 'dist_pjfs', 'anio_denuncia', 'ubigeo_pjfs'
        ]
        
        for col in features_categoricas:
            if col in datos.columns and col in self.encoders:
                datos[col + '_encoded'] = datos[col].apply(
                    lambda x: self.encoders[col].transform([str(x)])[0] 
                    if str(x) in self.encoders[col].classes_ else 0
                )
        
        # Seleccionar features y escalar
        X = datos[self.features_entrenamiento]
        X_scaled = self.scaler.transform(X)
        
        return X_scaled, datos
    
    def predecir_departamento_anio(self, departamento: str, anio: int):
        """Realiza predicción para un departamento y año específico"""
        # Obtener tipos de delito
        tipos_delito = self.obtener_tipos_delito_departamento_anio(departamento, anio)
        
        if tipos_delito.empty:
            return None
        
        # Determinar qué modelo usar
        if departamento in self.dptos_con_outliers:
            modelo = self.modelo_con_outliers
            tipo_modelo = "con_outliers"
        else:
            modelo = self.modelo_sin_outliers
            tipo_modelo = "sin_outliers"
        
        # Preparar features
        X_scaled, datos_preparados = self.preparar_features_prediccion(tipos_delito)
        
        # Realizar predicción
        predicciones = modelo.predict(X_scaled)
        predicciones = np.maximum(predicciones, 0)  # No predicciones negativas
        
        # Preparar resultados
        resultados = datos_preparados.copy()
        resultados['prediccion'] = np.round(predicciones).astype(int)
        resultados = resultados.sort_values('prediccion', ascending=False)
        
        return {
            'departamento': departamento,
            'anio': anio,
            'modelo_usado': tipo_modelo,
            'total_predicho': int(resultados['prediccion'].sum()),
            'predicciones': resultados.to_dict('records')
        }

# Instancia global
predictor = PrediccionAPI()
try:
    # Cargar modelos al iniciar la API (usando variables de entorno o rutas por defecto)
    predictor.cargar_modelos(
        path_modelo_con_outliers=str(MODEL_WITH_OUTLIERS),
        path_modelo_sin_outliers=str(MODEL_WITHOUT_OUTLIERS),
        path_json_departamentos=str(DEPARTMENTS_JSON),
        path_csv_datos=str(DATA_CSV)
    )
except Exception as e:
    print(f"❌ No se pudieron cargar los modelos al iniciar la API: {e}")
    print(f"Asegúrese de que los archivos existan en:")
    print(f"  - {MODEL_WITH_OUTLIERS}")
    print(f"  - {MODEL_WITHOUT_OUTLIERS}")
    print(f"  - {DEPARTMENTS_JSON}")
    print(f"  - {DATA_CSV}")
    exit(1)

# Modelos de datos para la API
class ConfiguracionModelos(BaseModel):
    path_modelo_con_outliers: str
    path_modelo_sin_outliers: str
    path_json_departamentos: str
    path_csv_datos: str

class SolicitudPrediccion(BaseModel):
    departamento: str
    anio: int

class SolicitudPrediccionMultiple(BaseModel):
    departamentos: List[str]
    anio: int

@app.get("/powerbi/predict")
async def predict_all():
    """
    Endpoint optimizado para consultas interactivas desde Power BI
    Responde a selecciones dinámicas de departamento y año
    """
    if predictor.modelo_con_outliers is None:
        raise HTTPException(status_code=400, detail="Modelos no cargados")

    anios = [2024, 2025]
    todos_departamentos = predictor.dptos_con_outliers + predictor.dptos_sin_outliers
    try:

        datos = []
        for anio in anios:
            for departamento in todos_departamentos:                
                # Realizar predicción
                resultado = predictor.predecir_departamento_anio(departamento, anio)
                if resultado is None:
                    return {
                        "data": [],
                        "metadata": {
                            "departamento": departamento,
                            "anio": anio,
                            "mensaje": "Sin datos históricos para esta combinación"
                        }
                    }
                
                for pred in resultado['predicciones']:
                    registro = {
                        "departamento": departamento,
                        "anio": anio,
                        "modelo_usado": resultado['modelo_usado'],
                        "generico": pred['generico'],
                        "subgenerico": pred['subgenerico'],
                        "prediccion": pred['prediccion'],
                        "distrito_fiscal": pred['distrito_fiscal'],
                        "prov_pjfs": pred['prov_pjfs'],
                        "dist_pjfs": pred['dist_pjfs'],
                        "ubigeo_pjfs": pred['ubigeo_pjfs'],
                        "fecha_consulta": pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    datos.append(registro)
            # Convertir datos a DataFrame si se requiere procesamiento adicional
            df = pd.DataFrame(datos)
            print(df.groupby(['departamento', 'anio'])['prediccion'].sum().reset_index().sort_values("departamento"))
        
        return {
            "data": datos,
            "success": True
        }
        
    except Exception as e:
        return {
            "data": [],
            "metadata": {
                "error": str(e),
                "departamento": departamento,
                "anio": anio
            },
            "success": False
        }


# Ejemplo de uso
if __name__ == "__main__":
    # Configurar host y puerto desde variables de entorno
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 8000))
    
    print(f"🚀 Iniciando API en {host}:{port}")
    print(f"📁 Directorio base: {BASE_DIR}")
    print(f"📁 Directorio de modelos: {UTILS_DIR}")
    
    uvicorn.run(app, host=host, port=port)