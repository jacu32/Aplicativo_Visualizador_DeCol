DEGRADACIÓN Y FRAGMENTACIÓN DE LA VEGETACIÓN NATURAL · COLOMBIA (1985-2025)
Aplicación Streamlit con los datos BETA de MapBiomas Degradación

CORRERLA EN SU COMPUTADOR (Anaconda Prompt)
  conda create -n degradacion python=3.12 -y
  conda activate degradacion
  cd /d C:\Users\tropi\MapBiomas_wd\Degradacion\Experimentos\App_visualizador\mi_app_2
  pip install -r requirements.txt
  streamlit run app.py

SUBIRLA A INTERNET
  Siga Tutorial_publicar_en_linea.pdf (privada, pública con clave o pública)
  Clave de acceso: en Streamlit, App settings > Secrets, escriba  clave = "su-clave"  . Sin esa línea no pide clave.
  Nunca la escriba en app.py ni en otro archivo que suba a GitHub.

QUÉ HAY EN LA CARPETA
  app.py                  la aplicación
  requirements.txt        librerías que instala Streamlit
  .streamlit/config.toml  colores y letra
  data/                   datos ya procesados (28 MB); es lo que lee la aplicación
  preparar_datos.py       arma data/ a partir de ../mi_app/data y ../mi_app/Capas
  requirements_preparacion.txt   librerías adicionales para preparar_datos.py
  fuentes/                conteo real de parches y transiciones medidas de Tamaño de Parche
  herramientas/           script para medir transiciones con rásteres
  reporte_union_mapas.csv territorios sin polígono en las capas

CUANDO LLEGUEN DATOS NUEVOS
  1. Reemplace los CSV en mi_app\data con los mismos nombres (o cambie ARCHIVOS en preparar_datos.py).
  2. pip install -r requirements_preparacion.txt
  3. python preparar_datos.py        (--sin-capas si los mapas no cambiaron)
  4. Suba a GitHub la carpeta data. La aplicación se actualiza sola.
  El aviso BETA de 2025 está fijo en la función anios_beta de app.py: quite el 2025 cuando el equipo cierre los datos.
  Los demás años se detectan solos.

SANKEY: MEDIDO Y ESTIMADO
  Tamaño de Parche: medido píxel a píxel (1985, 2005, 2024 y 2025) por región y departamento.
  Morfología y Aislamiento: estimado. Los CSV no dicen de qué clase a qué clase pasó cada hectárea.
  Para medirlos: herramientas/transiciones_desde_rasteres.py con los mapas de clases. Después corra
  preparar_datos.py --sin-capas, y la aplicación usará el dato medido.

NÚMERO DE PARCHES: DOS CONTEOS
  Real (el del factsheet): 850.528 en 1985 y 827.150 en 2025. Cuenta los parches de los mapas de ID de parche y trae
  el tamaño medio. País, regiones y departamentos: fuentes/Fragmentos_por_territorio_1985_2025.csv. Municipios:
  fuentes/Fragmentos_por_municipio_1985_2025.csv, calculado con fragmentos_por_territorio.py --niveles Municipio.
  No se suma entre territorios: un parche que cruza un límite cuenta en los dos lados.
  Aproximado (N_Parches_Nacional_1985_2025.csv): área de cada clase dividida por su tamaño. Sirve para separar por clase
  y para áreas protegidas, resguardos y sitios Ramsar. No incluye parches de menos de 1 ha.

CAPAS
  Los municipios salen de mi_app/Capas/DEPARTAMENTOS: es la versión con la que se calcularon los datos (1.134 de 1.134).
  Las capas 2026 (MUNICIPIOS_CON_ETIS, MUNICIPIOS_Y_ETI_2, ETIS_V2_1) cambian nombres y límites de las entidades
  territoriales indígenas; úselas solo cuando los datos se recalculen con ellas.
  Áreas protegidas: RUNAP nacional (mi_app/Capas/latest/runap.shp), por categoría, nombre y municipio. Las capas de
  MapBiomas quedan de respaldo. Es el registro actual: algunos límites cambiaron después de calcular los datos.
  Para unir un área con otro nombre en la capa: EQUIVALENCIAS, en preparar_datos.py.

FUENTE
  MapBiomas Colombia, MapBiomas Degradación, colección BETA 1985-2025. https://colombia.mapbiomas.org
  Límites de áreas protegidas: RUNAP, Parques Nacionales Naturales de Colombia (CC BY-SA 4.0).
