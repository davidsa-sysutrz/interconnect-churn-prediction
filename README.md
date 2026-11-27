# Predicción de cancelación de clientes — Interconnect

Modelo de machine learning que identifica a los clientes de un operador de telecomunicaciones con mayor riesgo de cancelar su servicio, para que el equipo de Marketing pueda ofrecerles promociones a tiempo. Proyecto final del bootcamp de Data Science de TripleTen.

## Resultados principales

| Métrica (conjunto de prueba) | Valor |
|---|---|
| AUC-ROC | **0.840** |
| Recall | **0.794** |

- El modelo detectó a **371 de 467** clientes que cancelaron (79%) en datos que nunca vio.
- Marcando como "en riesgo" al **42%** de los clientes, alcanza al **79%** de los que se iban a ir. Una campaña al azar tendría que contactar al 79% de la base para lograr lo mismo.

## Problema de negocio

Interconnect quiere anticipar qué clientes se darán de baja para ofrecerles códigos promocionales y planes especiales. Un cliente que se va sin ser detectado es ingreso perdido, por lo que además del AUC-ROC (métrica principal) se priorizó el Recall.

## Datos

Cuatro tablas unidas por `customerID` (proporcionadas por TripleTen, no incluidas en el repositorio):

| Tabla | Contenido |
|---|---|
| `contract` | Fechas de inicio y fin, tipo de contrato, facturación y cargos |
| `personal` | Datos demográficos |
| `internet` | Servicios de internet contratados |
| `phone` | Servicio de líneas múltiples |

- 7,043 clientes; el 26.5% canceló (clases desbalanceadas).
- Fecha de corte de los datos: 1 de febrero de 2020.

## Metodología

1. **Análisis exploratorio:** proporción de cancelación, valores anómalos (11 vacíos en `TotalCharges`, de clientes nuevos) y diferencias por tipo de contrato y cargo mensual.
2. **Preprocesamiento:** unión con *left join* desde `contract`, servicios no contratados como 'No', nueva columna `tiene_telefono` y antigüedad calculada a partir de las fechas.
3. **Prevención de fugas de información** (ver abajo).
4. **Modelos base sin balanceo:** Regresión Logística y Random Forest, evaluados con validación cruzada estratificada de 5 bloques.
5. **Optimización:** ajuste de pesos (`class_weight='balanced'`) y búsqueda de hiperparámetros con `GridSearchCV` para Regresión Logística, Random Forest y LightGBM, todo dentro de *pipelines* de scikit-learn.
6. **Evaluación final:** una sola vez en el conjunto de prueba (25%), más importancia de variables por permutación.

## Fugas de información detectadas y evitadas

- **Fechas de inicio y fin:** junto con la antigüedad, permiten calcular cuándo terminó el contrato y, con eso, saber si el cliente se fue. Se eliminaron.
- **Antigüedad en días:** como todas las fechas caen en día 1, el número exacto de días depende de qué meses abarca el contrato y delata el mes de salida. El 58.5% de los clientes que se fueron tenía una cantidad de días que ningún cliente activo tenía (por ejemplo, con 2 meses de antigüedad, todos los activos suman 62 días y todos los que se fueron, 61). Por eso se usó la antigüedad **en meses**. Con este cambio, el AUC-ROC del Random Forest bajó de 0.839 a 0.820, lo que confirma que estaba aprovechando ese patrón.

## Comparación de modelos (validación cruzada)

| Modelo | AUC-ROC | Recall |
|---|---|---|
| Regresión Logística (base) | 0.847 | 0.542 |
| Random Forest (base) | 0.820 | 0.484 |
| Regresión Logística balanceada | 0.847 | 0.806 |
| Random Forest afinado | 0.849 | 0.779 |
| **LightGBM afinado (modelo final)** | **0.851** | **0.805** |

El balanceo subió el Recall sin cambiar el AUC-ROC; la optimización y el boosting mejoraron ligeramente el AUC-ROC.

## Variables más importantes

Tipo de contrato, antigüedad y tipo de servicio de internet. Los contratos mes a mes tienen una tasa de cancelación de 42.7%, contra 2.8% en los de dos años.

## Tecnologías

Python · pandas · NumPy · scikit-learn · LightGBM · Matplotlib · Jupyter

## Contenido

- `interconnect_churn.ipynb`: notebook completo (plan de trabajo, código e informe para Marketing). Los datos se leen de `/datasets/final_provider/`, la ruta del entorno de TripleTen.

**Autor:** David ([davidsa-sysutrz](https://github.com/davidsa-sysutrz))
