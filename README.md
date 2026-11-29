# TESIS_DiagraMo

Proyecto de tesis de **Alessandro Augusto Arrieta Villanueva** y **Claudia Jimena Tiburcio Mejorada**. Estudia la detección de dificultades grafomotoras infantiles mediante aprendizaje automático y señales de escritura digital capturadas con una tableta. El proyecto compara tareas individuales y combinaciones de tareas para distinguir dos grupos de participantes a partir de cómo ejecutan los trazos.

## Datos

DiaGraMo reúne registros de **276 niños de 8 a 12 años de la República Checa** en 16 tareas de escritura y trazado. El proyecto analiza registros JSON de escritura digital y utiliza características temporales, espaciales, cinemáticas, direccionales, de presión y de orientación del lápiz.

La evaluación final utiliza una **cohorte común de 253 participantes** con registros válidos en las tareas consideradas de TSK5 a TSK14. La etiqueta `group` identifica al grupo de desarrollo típico de escritura (`0`, 107 participantes) y al grupo con dificultades de escritura (`1`, 146 participantes). La unidad de análisis es el participante.

Descarga los datos desde Zenodo y conserva localmente la versión y el archivo original. El DOI de la colección agrupa varias versiones. La versión inicial tiene acceso restringido y la versión 2 incorpora cambios de privacidad. Para replicar las cifras, registra el DOI de la versión efectivamente utilizada y verifica que el esquema y la cohorte coincidan con los del experimento. [Colección DiaGraMo](https://doi.org/10.5281/zenodo.18299326) · [Versión 1](https://zenodo.org/records/18299327) · [Versión 2](https://zenodo.org/records/21236910)

## Instalación en Windows y VS Code

1. Instala Python de 64 bits y abre la carpeta del repositorio en VS Code. Si dispones de la versión de Python registrada en la corrida original, úsala para replicarla.
2. Abre una terminal PowerShell en la raíz del repositorio y crea un entorno virtual.

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```

3. En la paleta de comandos de VS Code, ejecuta **Python: Select Interpreter** y selecciona `.venv\Scripts\python.exe`. Los comandos de abajo también pueden ejecutarse directamente, sin activar el entorno.
4. Instala las dependencias desde `requirements.txt` si el repositorio incluye ese archivo. Si no está disponible, instala las bibliotecas documentadas del flujo de evaluación. Esa instalación puede resolver versiones distintas de las originales.

   ```powershell
   if (Test-Path .\requirements.txt) {
       .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
   } else {
       .\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn matplotlib xgboost lightgbm
   }
   ```

## Estructura del flujo final

```text
TESIS_DiagraMo/
├── README.md
├── scripts/
│   ├── 11b_optimize_rf_svm_multitask.py
│   └── 12_final_evaluation_multitask.py
├── 03_features/
│   └── all_tasks/
│       ├── common_cohort_TSK5_TSK14.csv
│       └── TSK<n>_features.csv
└── 06_models/
    └── final_evaluation/
```

El árbol muestra las rutas documentadas para las etapas finales. `TSK<n>_features.csv` representa una tabla por tarea, por ejemplo `TSK7_features.csv`. Las tablas de entrada y las salidas se generan localmente. Las rutas y los nombres de los scripts de las etapas previas deben cotejarse con el código incorporado al repositorio.

## Ejecución por etapas

| Paso experimental | Trabajo | Entrada o resultado |
| --- | --- | --- |
| Preparación | Leer los JSON, verificar señales y conservar registros válidos por tarea. | Registros de escritura organizados por participante y tarea. |
| 11–13 | Entrenar la línea base de TSK8 y explorar selección de variables e hiperparámetros. | Resultados de referencia para la tarea individual. |
| 14 | Extraer características para TSK5–TSK14 y construir la cohorte común mediante la intersección de participantes válidos. | Tablas por tarea y `common_cohort_TSK5_TSK14.csv`. |
| 15–16b | Comparar tareas individuales y combinaciones multitarea, incluido el aporte de TSK8. | Combinaciones candidatas para cada modelo. |
| 17–17b | Explorar hiperparámetros de XGBoost y LightGBM, y luego de Random Forest y SVM RBF. | Configuraciones candidatas para la evaluación final. |
| 18 | Evaluar las cuatro configuraciones en la misma cohorte y guardar predicciones externas por participante. | Métricas, predicciones OOF y gráficos en `06_models/final_evaluation/`. |
| 19 | Interpretabilidad de las predicciones. | Etapa planteada para trabajo posterior. |

Para repetir el paso 18 con las características ya generadas, verifica que `03_features/all_tasks/` contenga la cohorte común y al menos las tablas de **TSK7, TSK8, TSK9, TSK10 y TSK12**. Las tablas por tarea incluyen `participant_id` y `group`, además de las variables extraídas. Ejecuta desde la raíz del repositorio.

```powershell
.\.venv\Scripts\python.exe .\scripts\12_final_evaluation_multitask.py
```

Para repetir también la optimización exploratoria de Random Forest y SVM RBF del paso 17b con las tablas generadas, ejecuta el siguiente script. El paso 18 define sus propios candidatos y realiza el ajuste interno de los modelos que lo requieren.

```powershell
.\.venv\Scripts\python.exe .\scripts\11b_optimize_rf_svm_multitask.py
```

## Metodología y reproducibilidad

- **Representación multitarea.** Se combinan las características por participante. El modelo principal usa 53 variables por tarea para TSK7 (`saw-fast`), TSK9 (`lower-loops-fast`) y TSK10 (`rainbow-fast`), con 159 variables en total. El identificador y la etiqueta se excluyen de los predictores.
- **Evaluación interna.** La validación cruzada externa estratificada usa 5 particiones y 5 repeticiones, para un total de 25 *folds* externos. Cada participante se evalúa una vez por repetición.
- **Ajuste y preprocesamiento.** XGBoost y Random Forest usan búsqueda aleatoria de 20 configuraciones con 4 *folds* internos por entrenamiento externo. LightGBM y SVM RBF usan configuraciones fijas en el paso 18. El preprocesamiento que requiere ajuste, como imputación o escalado según el modelo, se realiza dentro del entrenamiento correspondiente.
- **Registro de corridas.** El paso 18 fija la semilla en `42` y configura 2 000 réplicas para el *bootstrap* de las predicciones agregadas. Para reproducir una corrida, conserva el commit, la versión de los datos, los criterios de inclusión, la versión de Python y las dependencias. Guarda estos últimos dos datos con `python --version` y `python -m pip freeze` desde el intérprete de `.venv`.

## Resultados internos del paso 18

Valores expresados como **media ± desviación estándar** de los 25 *folds* externos. La desviación estándar describe la dispersión entre particiones.

| Modelo | Tareas | Accuracy | Balanced Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| **XGBoost** | **TSK7 + TSK9 + TSK10** | **0.745 ± 0.064** | **0.736 ± 0.066** | **0.813 ± 0.055** |
| LightGBM | TSK7 + TSK8 + TSK9 + TSK12 | 0.732 ± 0.074 | 0.722 ± 0.079 | 0.779 ± 0.076 |
| Random Forest | TSK7 + TSK9 + TSK12 | 0.720 ± 0.067 | 0.712 ± 0.069 | 0.787 ± 0.074 |
| SVM RBF | TSK7 + TSK9 + TSK12 | 0.703 ± 0.072 | 0.700 ± 0.074 | 0.763 ± 0.068 |

En los *folds* externos, XGBoost obtuvo además una **sensibilidad de 0.789 ± 0.082** y una **especificidad de 0.684 ± 0.101**.

### Predicciones OOF agregadas

Al agregar las cinco predicciones *out-of-fold* de cada participante, XGBoost obtuvo Accuracy **0.755**, Balanced Accuracy **0.744**, Macro-F1 **0.746**, sensibilidad **0.815**, especificidad **0.673** y ROC-AUC **0.831**. Estas métricas se calculan sobre una predicción agregada por participante. La tabla principal resume las métricas calculadas por separado en cada *fold* externo.

| Grupo real | Predicho típico | Predicho con dificultades |
| --- | ---: | ---: |
| Desarrollo típico | 72 | 35 |
| Dificultades de escritura | 27 | 119 |

### Alcance y limitaciones

- La estimación procede de una sola cohorte. La generalización a otros idiomas, edades, tabletas o contextos educativos requiere validación externa.
- Las tareas y los modelos candidatos se exploraron previamente en el mismo conjunto de participantes. La validación anidada controla el ajuste dentro de los *folds*, pero las decisiones exploratorias previas pueden introducir optimismo.
- Las diferencias entre modelos son descriptivas. Para sostener superioridad estadística se necesita una comparación pareada que considere el diseño de evaluación.
- XGBoost mostró mayor sensibilidad que especificidad. Su uso se limita al contexto de investigación descrito. Una aplicación clínica requeriría validación específica.

## Privacidad y publicación en GitHub

Mantén fuera del repositorio público los registros originales, las tablas por participante, los identificadores, las predicciones individuales y los artefactos con datos de menores. Publica el código y los resultados agregados que puedan compartirse según las condiciones de la versión del dataset utilizada.

Adapta este ejemplo de `.gitignore` a las carpetas locales. Guarda los JSON originales y las extracciones auxiliares en `data/` si configuras los scripts para leer desde allí.

```gitignore
# Entorno y cachés de Python
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.ipynb_checkpoints/

# Datos locales y artefactos generados
/data/
/03_features/
/06_models/
*.svc
*.rds
*.zip

# Configuración local
.env
.env.*
!.env.example
```

Antes del primer envío, revisa los archivos preparados con `git status --short` y `git diff --cached --name-only`. Los patrones de `.gitignore` se aplican a archivos sin seguimiento. Revisa también el historial si ya hubo commits con datos.

## Cita y licencia

Si utilizas los datos, cita la versión consultada y conserva la atribución a sus autores.

> Zvončáková, K., Mekyska, J., Klocek, A., Mucha, J. y Galáž, Z. (2026). *Multimodal Czech online handwriting and cognitive data from children with and without handwriting disabilities* [Conjunto de datos]. Zenodo. [DOI de la colección](https://doi.org/10.5281/zenodo.18299326)

Para referenciar este código, identifica a Alessandro Augusto Arrieta Villanueva y Claudia Jimena Tiburcio Mejorada como autores de *TESIS_DiagraMo* e incluye el enlace y el commit o la versión utilizada. [Artículo descriptor de DiaGraMo](https://doi.org/10.1038/s41597-026-08625-x)

**Licencia del código pendiente de confirmación por los autores.** Los datos se rigen por las condiciones del depósito de Zenodo correspondiente.
