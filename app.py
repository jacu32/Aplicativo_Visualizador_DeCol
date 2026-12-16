# -*- coding: utf-8 -*-
"""
app.py — MapBiomas Degradación Colombia: fragmentación, borde y vegetación secundaria (1985–2025)
Correr con:  streamlit run app.py      Los datos salen de data/, que escribe preparar_datos.py
"""
import hmac
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Degradación y fragmentación · Colombia", page_icon="🌳", layout="wide", initial_sidebar_state="expanded")

AQUI = Path(__file__).resolve().parent
DATA = AQUI / "data"

# ============================================================
# MÉTRICAS: nombre que se muestra, unidad y explicación
# ============================================================
METRICAS = {
    "Edge_Area": {"nombre": "Área de borde", "que": "Vegetación natural que está a 1.000 m o menos de un uso antrópico, separada por distancia. Cuanto más cerca, mayor es la exposición al efecto de borde."},
    "Edge_Age": {"nombre": "Edad de Área", "que": "Años seguidos que un área lleva clasificada como borde. Un borde viejo acumula más tiempo de exposición a luz, viento y pérdida de humedad."},
    "Iso_1000ha": {"nombre": "Aislamiento de Áreas Fuente de 1000 ha", "que": "Un área fuente es un parche de 1.000 ha o más. Las otras clases son fragmentos pequeños, separados por su tamaño y por la distancia a la que están de un área fuente."},
    "Morfologia": {"nombre": "Morfología", "que": "Forma y posición de la vegetación dentro del parche: el núcleo no toca zonas antrópicas; borde, rama, corredor, piedra de paso y perforación son formas más expuestas o de conexión."},
    "Tamano_Parche": {"nombre": "Tamaño de Parche", "que": "Área de vegetación natural según el tamaño del parche al que pertenece, en 12 clases. Los parches menores de 100 ha son los más propensos a desaparecer. No incluye parches de menos de 1 ha."},
    "Veg_Secundaria": {"nombre": "Edad de vegetación secundaria", "que": "Años que lleva en pie la vegetación que volvió a crecer después de una intervención. La serie empieza en 1987."},
    "N_Parches": {"nombre": "Número de Parches", "que": "Cantidad de parches de vegetación natural. Más parches no significa más vegetación: suele indicar que los grandes se están dividiendo."},
}
TIEMPO = ("Edge_Age", "Veg_Secundaria")
SANKEY = ("Morfologia", "Tamano_Parche", "Iso_1000ha")

CLASES = {
    "Tamano_Parche": {1: "1 ha", 2: "2 ha", 3: "3–5 ha", 4: "6–10 ha", 5: "11–25 ha", 6: "26–50 ha", 7: "51–100 ha", 8: "101–1.000 ha", 9: "1.001–10.000 ha",
                      10: "10.001–100.000 ha", 11: "100.001–1.000.000 ha", 0: "> 1.000.000 ha"},
    "Edge_Area": {1: "≤ 30 m", 2: "31–60 m", 3: "61–90 m", 4: "91–120 m", 5: "121–150 m", 6: "151–300 m", 7: "301–600 m", 8: "601–1.000 m"},
    "Iso_1000ha": {1: "≤ 100 ha · hasta 5 km", 2: "≤ 50 ha · hasta 5 km", 3: "≤ 25 ha · hasta 5 km", 4: "≤ 100 ha · hasta 10 km", 5: "≤ 50 ha · hasta 10 km", 6: "≤ 25 ha · hasta 10 km",
                   7: "≤ 100 ha · hasta 20 km", 8: "≤ 50 ha · hasta 20 km", 9: "≤ 25 ha · hasta 20 km", 10: "Área fuente"},
    "Morfologia": {1: "Núcleo", 2: "Borde", 3: "Corredor", 4: "Rama", 5: "Piedra de paso", 6: "Perforación"},
}
CLASES["N_Parches"] = CLASES["Tamano_Parche"]
_T = {0: "#B5BFA1", 1: "#7F1D1D", 2: "#B23A1E", 3: "#D9601A", 4: "#EFA22F", 5: "#F7D038", 6: "#FFF07A", 7: "#A5D932", 8: "#74C82C", 9: "#4FBF3B", 10: "#2DB562", 11: "#17914F"}
COLORES = {
    "Tamano_Parche": _T, "N_Parches": _T,
    "Edge_Area": dict(zip(range(1, 9), px.colors.sample_colorscale("YlOrBr_r", np.linspace(0.05, 0.85, 8)))),
    "Iso_1000ha": {1: "#2CA02C", 2: "#86D67B", 3: "#BFE7B9", 4: "#FF7F0E", 5: "#FFB873", 6: "#FFE0BF", 7: "#D62728", 8: "#FF8F8C", 9: "#F9D3DC", 10: "#1F77B4"},
    "Morfologia": {1: "#1B9E5A", 2: "#8FD3B0", 3: "#1F7A8C", 4: "#F2B84B", 5: "#F48FB1", 6: "#8FD0E0"},
}
NV = 99
NV_TXT = {"Tamano_Parche": "Sin vegetación o parche < 1 ha", "Morfologia": "Sin vegetación", "Iso_1000ha": "Fuera de las clases"}

TERR = ["Region", "Departamento", "Municipio", "RAMSAR", "TIS", "ANP_NAL", "ANP_DEPTO"]
TERR_TXT = {"Region": "Región", "Departamento": "Departamento", "Municipio": "Municipio", "RAMSAR": "Sitio Ramsar", "TIS": "Resguardo indígena",
            "ANP_NAL": "Área protegida nacional", "ANP_DEPTO": "Área protegida regional"}
TERR_PL = {"Region": "regiones", "Departamento": "departamentos", "Municipio": "municipios", "RAMSAR": "sitios Ramsar", "TIS": "resguardos indígenas",
           "ANP_NAL": "áreas protegidas nacionales", "ANP_DEPTO": "áreas protegidas regionales"}
ESPECIALES = TERR[3:]

RANGOS = {
    "Edge_Age": ([0, 5, 10, 15, 20, 30, np.inf], ["1–5 años", "6–10 años", "11–15 años", "16–20 años", "21–30 años", "> 30 años"]),
    "Veg_Secundaria": ([0, 5, 10, 20, 32, np.inf], ["1–5 años · temprana", "6–10 años · joven-intermedia", "11–20 años · intermedia", "21–32 años · avanzada", "≥ 33 años · avanzada superior"]),
}
VERDE, ROJO, GRIS, AMBAR = "#1B7F4B", "#A8322D", "#6B7280", "rgba(245,158,11,0.20)"
CONFIG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 3}}


# ============================================================
# DATOS
# ============================================================
@st.cache_data(show_spinner=False)
def meta():
    return json.loads((DATA / "meta.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Cargando la métrica…", max_entries=3)
def cargar(metrica):
    """Tabla de una métrica. Se comparte entre usuarios para ahorrar memoria: nunca se modifica."""
    return pd.read_parquet(DATA / "metricas" / f"{metrica}.parquet")


@st.cache_resource(show_spinner=False)
def geojson(nivel):
    return json.loads((DATA / "mapas" / f"{nivel}.geojson").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def tabla(nombre):
    return pd.read_parquet(DATA / f"{nombre}.parquet")


def unidad(m):
    return "parches" if m == "N_Parches" else "ha"


def eje(m):
    return "Número de parches" if m == "N_Parches" else "Área (ha)"


def nom(m):
    return METRICAS[m]["nombre"]


def etiqueta(m, c):
    if m in TIEMPO:
        return f"{int(c)} año" + ("" if int(c) == 1 else "s")
    return CLASES[m].get(int(c), f"Clase {c}")


def orden_clases(m, cs):
    """Orden lógico: en tamaño de parche, la clase 0 (> 1 Mha) va al final."""
    return sorted(cs, key=lambda c: (c == 0, c)) if m in ("Tamano_Parche", "N_Parches") else sorted(cs)


def num(x, d=None):
    if x is None or pd.isna(x):
        return "—"
    if d is None:
        d = 0 if abs(x) >= 100 or float(x).is_integer() else 2
    s = f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return s.replace("-", "−")


def corto(x):
    """12.300.000 -> 12,3 M"""
    a = abs(x)
    return num(x / 1e6, 2) + " M" if a >= 1e6 else num(x / 1e3, 1) + " mil" if a >= 1e4 else num(x)


def formato(df, enteros=(), pct=()):
    return df.apply(lambda s: s.map(lambda v: num(v, 0) if s.name in enteros else num(v, 2) + " %" if s.name in pct else num(v)) if pd.api.types.is_numeric_dtype(s) else s)


def opciones(s):
    """Territorios presentes en una columna categórica."""
    return sorted(s.cat.categories[np.unique(s.cat.codes[s.cat.codes >= 0])])


def suma(df, por):
    return df.groupby(por, observed=True)["valor"].sum()


# Conteo real de parches (mapas de ID de parche). No se suma entre territorios: un parche que cruza un límite cuenta en los dos lados.
REAL = {"parches": ("Número de parches", "parches"), "media": ("Tamaño medio de parche", "ha")}
NIVEL_REAL = ("Region", "Departamento", "Municipio")


def reales(dim, anio, col, df=None):
    """Valor real por territorio en un año. df limita la lista a los territorios que pasan los filtros."""
    e = tabla("parches_exactos")
    e = e[(e["Nivel"] == TERR_TXT[dim]) & (e["Año"] == anio)]
    if df is not None:
        e = e[e["Territorio"].isin(opciones(df[dim]))]
    s = e.set_index("Territorio")[col].astype(float)
    s.index.name = dim
    return s


def elegir_medida(m, terr, cl, clave):
    """Solo en Número de Parches: conteo real, tamaño medio o conteo por clase. Devuelve None, 'parches' o 'media'."""
    if m != "N_Parches":
        return None
    if cl or any(c in ESPECIALES for c in terr):
        st.caption("Con un filtro de clase, área protegida, resguardo o sitio Ramsar se usa el conteo aproximado del CSV. Quite ese filtro para ver el conteo real y el tamaño medio.")
        return None
    q = st.radio("Qué medir", ["Número de parches (conteo real)", "Tamaño medio de parche (real)", "Número por clase de tamaño (CSV, aproximado)"], horizontal=True, key=f"{clave}_real",
                 help="El conteo real existe para regiones, departamentos y municipios. El CSV permite separar por clase y ver áreas protegidas, resguardos y sitios Ramsar.")
    return "parches" if "conteo real" in q else "media" if "medio" in q else None


def estilo(fig, alto=420, **k):
    fig.update_layout(height=alto, separators=",.", margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white", legend_title_text="", **k)
    fig.update_xaxes(gridcolor="#EEF0F2")
    fig.update_yaxes(gridcolor="#EEF0F2")
    return fig


def ver(fig, clave):
    st.plotly_chart(fig, config=CONFIG, width="stretch", key=clave)


def ayuda(titulo, texto, abierto=False):
    with st.expander(f"ℹ️ Cómo usar: {titulo}", expanded=abierto):
        st.markdown(texto)


# ============================================================
# AVISO BETA: saltos en las series
# ============================================================
def saltos(serie, umbral):
    """Años en que una serie cambia mucho más que de costumbre (mediana y desviación absoluta de los cambios anuales)."""
    s = serie.dropna().sort_index()
    if len(s) < 8 or s.abs().median() == 0:
        return []
    d = s.diff().dropna()
    med = d.median()
    e = max(1.4826 * (d - med).abs().median(), 0.0008 * s.abs().median())
    return [int(a) for a, v in d.items() if abs(v - med) > 5 * e and abs(v - med) > umbral * s.abs().median()]


def anios_beta(m, serie=None, umbral=0.03):
    """2025 siempre; además, los saltos nacionales de la métrica y los de la serie que se está viendo."""
    a = {2025} | set(meta()[m]["saltos_total"])
    if serie is not None:
        a |= set(saltos(serie, umbral))
    return sorted(a)


def aviso_beta(anios, donde=""):
    if not anios:
        return
    t = ", ".join(map(str, sorted(anios)))
    st.warning(f"**Datos BETA en ajuste.** Cambio brusco en **{t}**{donde}. Estos datos son BETA y están en proceso de ajuste por el equipo técnico de "
               "MapBiomas Degradación. No interprete el salto como un cambio real del territorio sin confirmarlo.", icon="⚠️")


def marcar_beta(fig, anios, rango):
    previo = -99
    for a in anios:
        if rango[0] <= a <= rango[1]:
            texto, previo = ("BETA" if a - previo > 3 else ""), a
            fig.add_vrect(x0=a - 0.5, x1=a + 0.5, fillcolor=AMBAR, line_width=0, layer="below", annotation_text=texto, annotation_position="top", annotation_font=dict(size=10, color="#92400E"))
    return fig


# ============================================================
# BARRA LATERAL
# ============================================================
def filtros():
    with st.sidebar:
        st.header("🔎 Filtros")
        m = st.selectbox("Métrica", list(METRICAS), format_func=nom, key="metrica", help="Todo lo que ve a la derecha se calcula con esta métrica.")
        d = cargar(m)
        a0, a1 = int(d["Año"].min()), int(d["Año"].max())
        r = st.slider("Rango de años", a0, a1, (a0, a1), key=f"rango_{a0}")
        mas = pd.Series(True, index=d.index) if r == (a0, a1) else d["Año"].between(*r)
        terr = {}
        sub = d
        if not mas.all():
            sub = d[mas]
        for c in TERR[:3]:
            s = st.multiselect(TERR_TXT[c], opciones(sub[c]), key=f"f_{c}", placeholder="Todos", help="Al elegir una región, la lista de departamentos y municipios se reduce a los de esa región." if c == "Region" else None)
            if s:
                sub = sub[sub[c].isin(s)]
                terr[c] = s
        with st.expander("Territorios especiales"):
            for c in ESPECIALES:
                o = opciones(sub[c])
                if not o:
                    continue
                s = st.multiselect(TERR_TXT[c], o, key=f"f_{c}", placeholder="Todos")
                if s:
                    sub = sub[sub[c].isin(s)]
                    terr[c] = s
        cl = []
        if m not in TIEMPO:
            cl = st.multiselect("Clase", orden_clases(m, sub["Clase"].unique()), format_func=lambda c: etiqueta(m, c), key=f"f_clase_{m}", placeholder="Todas")
        else:
            e0, e1 = int(sub["Clase"].min()) if len(sub) else 1, int(sub["Clase"].max()) if len(sub) else 1
            if e1 > e0:
                e = st.slider("Edad (años)", e0, e1, (e0, e1), key=f"f_edad_{m}_{e1}")
                if e != (e0, e1):
                    cl = list(range(e[0], e[1] + 1))
        base = sub                        # sin filtro de clase: sirve de denominador
        if cl:
            sub = sub[sub["Clase"].isin(cl)]
        st.divider()
        st.caption(f"**{nom(m)}.** {METRICAS[m]['que']}")
    return m, sub, base, terr, cl, r


def donde(terr):
    return " · ".join(f"{TERR_TXT[c]}: {', '.join(v[:4])}{f' y {len(v) - 4} más' if len(v) > 4 else ''}" for c, v in terr.items()) or "Colombia"


def dims(df, real=None):
    return [c for c in (NIVEL_REAL if real else TERR) if (df[c].cat.codes >= 0).any()]


def dim_inicial(terr, ds):
    for c in ["Municipio", "Departamento", *ESPECIALES, "Region"]:
        if c in terr and c in ds:
            return c
    return ds[0]


def elegir_dim(df, terr, clave, texto="Nivel territorial", real=None):
    ds = dims(df, real)
    ini = dim_inicial(terr, ds)
    return st.selectbox(texto, ds, index=ds.index(ini), format_func=TERR_TXT.get, key=f"{clave}_{ini}_{bool(real)}")


def mayores(df, dim, n):
    u = df[df["Año"] == df["Año"].max()]
    return suma(u, dim).sort_values(ascending=False).index.astype(str).tolist()[:n]


# ============================================================
# 1. SERIE TEMPORAL
# ============================================================
def tab_serie(m, df, terr, rango):
    ayuda("serie temporal", f"""
1. En **Ver** elija el total de la selección o compare territorios.
2. En **Mostrar** elija el valor ({unidad(m)}) o el porcentaje de cada clase. El porcentaje permite comparar territorios de distinto tamaño.
3. Ponga el cursor sobre un año para leer los valores. Haga clic en la leyenda para ocultar una clase; doble clic la deja sola.

**Cómo leerla.** Si la franja total baja, se pierde vegetación de esa métrica. Si el total sigue igual pero cambian los colores, la vegetación pasa de una clase a otra.
Una franja naranja con la palabra BETA marca un año con un cambio brusco en los datos.""")
    if m == "N_Parches":
        st.info("Aquí el número de parches se separa por clase de tamaño con el CSV, que es aproximado. La serie real y la del tamaño medio están en **Número y tamaño medio**.", icon="🧮")
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    modo = c1.radio("Ver", ["Total de la selección", "Comparar territorios"], horizontal=True, key="s_modo")
    medida = c2.radio("Mostrar", [eje(m), "% por clase"], horizontal=True, key=f"s_med_{unidad(m)}")
    series = {donde(terr): df}
    if modo == "Comparar territorios":
        with c3:
            dim = elegir_dim(df, terr, "s_dim")
        ops = opciones(df[dim])
        sel = st.multiselect(f"Territorios (máximo 8)", ops, default=[t for t in mayores(df, dim, 4) if t in ops], max_selections=8, key=f"s_sel_{dim}_{m}")
        series = {t: df[df[dim] == t] for t in sel}
    else:
        c3.empty()
    if not series:
        st.info("Elija al menos un territorio.")
        return
    cols = st.columns(1 if len(series) == 1 else 2)
    todos, locales = set(), []
    for i, (t, g) in enumerate(series.items()):
        tot = suma(g, "Año")
        beta = [a for a in anios_beta(m, tot) if rango[0] <= a <= rango[1]]
        todos |= set(beta)
        if m in TIEMPO:
            b, lab = RANGOS[m]
            x = g.groupby(["Año", pd.cut(g["Clase"], b, labels=lab)], observed=True)["valor"].sum().reset_index()
            x.columns = ["Año", "Clase", "valor"]
            x["Clase"] = x["Clase"].astype(str)
            orden = lab
            color = dict(zip(lab, px.colors.sample_colorscale("Viridis_r", np.linspace(0.1, 1, len(lab)))))
        else:
            x = suma(g, ["Año", "Clase"]).reset_index()
            cs = orden_clases(m, x["Clase"].unique())
            x["Clase"] = x["Clase"].map(lambda c: etiqueta(m, c))
            orden = [etiqueta(m, c) for c in cs]
            color = {etiqueta(m, c): COLORES[m][c] for c in cs}
        x["p"] = 100 * x["valor"] / x.groupby("Año")["valor"].transform("sum")
        y = "p" if medida.startswith("%") else "valor"
        fig = px.bar(x, x="Año", y=y, color="Clase", category_orders={"Clase": orden}, color_discrete_map=color, title=f"{t}<br><sup>{nom(m)}</sup>")
        fig.update_traces(hovertemplate="%{y:,.1f}" + (" %" if y == "p" else f" {unidad(m)}"), marker_line_width=0)
        marcar_beta(fig, beta, rango)
        estilo(fig, 520 if len(series) == 1 else 400, hovermode="x unified", bargap=0.08, yaxis_title="%" if y == "p" else eje(m), legend=dict(orientation="h", y=-0.14), xaxis_title="")
        fig.update_yaxes(tickformat=",~f")
        with cols[i % len(cols)]:
            ver(fig, f"serie_{i}")
    aviso_beta(todos)


# ============================================================
# 2. BARRAS
# ============================================================
def tab_barras(m, df, terr, cl):
    ayuda("barras comparativas", f"""
1. Elija el **año** y el **nivel territorial**.
2. Deje los territorios con mayor valor o escriba los que quiera comparar.
3. Active **Separar por clase** para ver de qué está hecho cada total.

**Cómo leerlas.** La barra más larga tiene más {unidad(m)}. Un territorio grande suele tener valores altos solo por su tamaño: para comparar proporciones use **% del total del territorio**.""")
    real = elegir_medida(m, terr, cl, "b")
    c1, c2, c3 = st.columns(3)
    an = sorted(df["Año"].unique(), reverse=True)
    a = c1.selectbox("Año", an, key="b_anio")
    with c2:
        dim = elegir_dim(df, terr, "b_dim", real=real)
    if real:
        v = reales(dim, a, real, df).sort_values(ascending=False)
        ops = v.index.tolist()
        sel = st.multiselect("Territorios", ops, default=([t for t in terr.get(dim, []) if t in ops] or ops)[:12], key=f"b_selr_{dim}_{real}_{a}")
        if not sel:
            st.info("Elija al menos un territorio.")
            return
        v = v[v.index.isin(sel)][::-1]
        ti, u = REAL[real]
        fig = go.Figure(go.Bar(x=v, y=v.index, orientation="h", marker_color="#3FA37C" if real == "parches" else "#C99A3B", text=v.map(corto), textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:,.1f} " + u + "<extra></extra>"))
        fig.update_xaxes(title=f"{ti} ({u})" if u == "ha" else ti, tickformat=",~f")
        ver(estilo(fig, max(320, 90 + 34 * len(sel)), title=f"{ti} · {a}"), "barras_r")
        st.caption("Estos valores no se suman entre territorios: un parche que cruza un límite cuenta en cada lado.")
        if a in anios_beta(m):
            aviso_beta([a])
        return
    medida = c3.radio("Mostrar", [eje(m), "% del total del territorio"], key=f"b_med_{unidad(m)}")
    u = df[df["Año"] == a]
    vals = suma(u, dim).sort_values(ascending=False)
    ops = vals.index.astype(str).tolist()
    sel = st.multiselect("Territorios", ops, default=([t for t in terr.get(dim, []) if t in ops] or ops)[:12], key=f"b_sel_{dim}_{m}_{a}")
    pct = medida.startswith("%")
    sep = st.toggle("Separar por clase", value=pct, disabled=pct, key=f"b_sep_{pct}") or pct
    if not sel:
        st.info("Elija al menos un territorio.")
        return
    x = suma(u[u[dim].isin(sel)], [dim, "Clase"]).reset_index()
    x[dim] = x[dim].astype(str)
    x["p"] = 100 * x["valor"] / x.groupby(dim)["valor"].transform("sum")
    orden_t = [t for t in ops if t in sel][::-1]
    if sep:
        if m in TIEMPO:
            b, lab = RANGOS[m]
            x["k"] = pd.cut(x["Clase"], b, labels=lab).astype(str)
            x = x.groupby([dim, "k"], as_index=False)[["valor", "p"]].sum()
            color = dict(zip(lab, px.colors.sample_colorscale("Viridis_r", np.linspace(0.1, 1, len(lab)))))
            ok = lab
        else:
            cs = orden_clases(m, x["Clase"].unique())
            x["k"] = x["Clase"].map(lambda c: etiqueta(m, c))
            ok, color = [etiqueta(m, c) for c in cs], {etiqueta(m, c): COLORES[m][c] for c in cs}
        fig = px.bar(x, x="p" if pct else "valor", y=dim, color="k", orientation="h", category_orders={"k": ok}, color_discrete_map=color)
        fig.update_traces(hovertemplate="%{y}: %{x:,.1f}" + (" %" if pct else f" {unidad(m)}"))
    else:
        x = x.groupby(dim, as_index=False)["valor"].sum()
        fig = px.bar(x, x="valor", y=dim, orientation="h", color_discrete_sequence=[VERDE], text=x["valor"].map(corto))
        fig.update_traces(hovertemplate="%{y}: %{x:,.0f} " + unidad(m), textposition="outside", cliponaxis=False)
    fig.update_yaxes(categoryorder="array", categoryarray=orden_t, title="")
    fig.update_xaxes(title="% del total del territorio" if pct else eje(m), tickformat=",~f")
    ver(estilo(fig, max(320, 90 + 34 * len(sel)), title=f"{nom(m)} · {a}", legend=dict(orientation="h", y=-0.18)), "barras")
    tot = float(vals[vals.index.isin(sel)].sum())
    st.caption(f"Suma de los {len(sel)} territorios elegidos: **{num(tot, 0)} {unidad(m)}**.")
    if a in anios_beta(m):
        aviso_beta([a])


# ============================================================
# 3. COMPOSICIÓN
# ============================================================
def tab_composicion(m, df, terr):
    ayuda("composición por clase", """
1. Elija el **territorio** y **dos años** para comparar.
2. Las donas muestran qué parte del total tiene cada clase; las barras, cuánto ganó o perdió cada una.

**Cómo leerla.** Si una clase domina, la dona casi no deja ver las demás: use **Ocultar la clase mayor** para ampliar el resto. En las barras, verde es ganancia y rojo es pérdida.""")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dim = elegir_dim(df, terr, "c_dim")
    ops = ["Toda la selección"] + opciones(df[dim])
    t = c2.selectbox("Territorio", ops, key=f"c_t_{dim}")
    an = sorted(df["Año"].unique())
    a0 = c3.selectbox("Año inicial", an, index=0, key="c_a0")
    a1 = c4.selectbox("Año final", an, index=len(an) - 1, key="c_a1")
    g = df if t == "Toda la selección" else df[df[dim] == t]
    x = suma(g[g["Año"].isin([a0, a1])], ["Año", "Clase"]).unstack(0).reindex(columns=[a0, a1]).fillna(0)
    if x.empty or a0 == a1:
        st.info("Elija dos años distintos con datos.")
        return
    if m in TIEMPO:
        b, lab = RANGOS[m]
        x = x.groupby(pd.cut(x.index, b, labels=lab), observed=True).sum()
        nombres, col = list(x.index.astype(str)), px.colors.sample_colorscale("Viridis_r", np.linspace(0.1, 1, len(lab)))[:len(x)]
    else:
        x = x.loc[orden_clases(m, x.index)]
        nombres, col = [etiqueta(m, c) for c in x.index], [COLORES[m][c] for c in x.index]
    y = x.copy()
    y.index = nombres
    col = dict(zip(nombres, col))
    mayor = y[a1].idxmax()
    if st.toggle(f"Ocultar la clase mayor ({mayor})", key="c_oc"):
        y = y.drop(mayor)
    cols = st.columns(2)
    for q, a in zip(cols, (a0, a1)):
        fig = go.Figure(go.Pie(labels=y.index, values=y[a], hole=0.5, sort=False, marker_colors=[col[k] for k in y.index], texttemplate="%{percent:.1%}", hovertemplate="%{label}<br>%{value:,.0f} " + unidad(m) + "<br>%{percent}<extra></extra>"))
        fig.add_annotation(text=f"<b>{a}</b><br>{corto(y[a].sum())}", showarrow=False, font_size=15)
        with q:
            ver(estilo(fig, 380, showlegend=bool(a == a1), legend=dict(font_size=11)), f"dona_{a}")
    d = (y[a1] - y[a0])[::-1]
    p = 100 * d / y[a0][::-1].replace(0, np.nan)
    fig = go.Figure(go.Bar(x=d, y=d.index, orientation="h", marker_color=[VERDE if v >= 0 else ROJO for v in d], cliponaxis=False, textposition="outside",
                           text=[f"{'+' if v > 0 else ''}{corto(v)} ({'+' if w > 0 else ''}{num(w, 1)} %)" if pd.notna(w) else corto(v) for v, w in zip(d, p)], hovertemplate="%{y}: %{x:,.0f} " + unidad(m) + "<extra></extra>"))
    lim = float(d.abs().max()) * 1.45 or 1
    fig.update_xaxes(range=[-lim if d.min() < 0 else -lim * 0.05, lim if d.max() > 0 else lim * 0.05], tickformat=",~f", title=eje(m), zerolinecolor="#9CA3AF")
    ver(estilo(fig, 110 + 34 * len(d), title=f"Cambio por clase, {a0}–{a1}"), "cambio")
    b = [a for a in anios_beta(m) if min(a0, a1) < a <= max(a0, a1)]
    aviso_beta(b, " dentro del periodo que compara")


# ============================================================
# 4. FLUJOS (SANKEY)
# ============================================================
@st.cache_data(show_spinner=False)
def flujos_estimados(m, a0, a1, terr, _df):
    """Redistribución mínima entre clases, por cada combinación de territorios del CSV (municipio, área protegida, resguardo…).
    Lo que se mantiene en la clase es el menor de los dos años; lo que pierde una clase se reparte entre las que ganan."""
    d = _df[_df["Año"].isin([a0, a1])]
    k = d[TERR].apply(lambda s: s.cat.codes)
    u = k.groupby(TERR).ngroup()
    t = pd.DataFrame({"u": u, "a": d["Año"], "c": d["Clase"], "v": d["valor"].astype(float)}).pivot_table(index="u", columns=["a", "c"], values="v", aggfunc="sum", fill_value=0)
    cs = sorted(set(d["Clase"].unique()))
    M = [t.reindex(columns=[(a, c) for c in cs], fill_value=0).to_numpy() for a in (a0, a1)]
    t0, t1 = M[0].sum(1), M[1].sum(1)
    M[0] = np.c_[M[0], np.maximum(t1 - t0, 0)]
    M[1] = np.c_[M[1], np.maximum(t0 - t1, 0)]
    q = np.minimum(M[0], M[1])
    p, g = M[0] - q, M[1] - q
    S = p.sum(1)
    S[S == 0] = 1
    F = (p / S[:, None]).T @ g + np.diag(q.sum(0))
    cs = [int(c) for c in cs] + [NV]
    return pd.DataFrame([(cs[i], cs[j], F[i, j]) for i in range(len(cs)) for j in range(len(cs)) if F[i, j] > 0], columns=["ini", "fin", "ha"])


def tab_sankey(m, base, terr, cl):
    medido = m in meta()["transiciones"]
    solo = set(terr) <= {"Region", "Departamento"}
    ayuda("flujos entre clases (Sankey)", f"""
1. Elija el **año inicial** (izquierda) y el **año final** (derecha).
2. Use la barra lateral para ver una región o un departamento.
3. Active **Ocultar lo que no cambió** para ampliar los cambios: lo que sigue igual suele ocupar casi todo el diagrama.

**Cómo leerlo.** Cada franja une la clase de origen con la de destino, y su grosor es el área. Las franjas que llegan a «{NV_TXT[m]}» son pérdidas; las que salen de ahí, ganancias.

**Medido o estimado.**
- **Medido** (Tamaño de Parche, por región y departamento): compara los mapas de los dos años píxel a píxel. Es el mismo tipo de diagrama del factsheet.
- **Estimado** (Morfología, Aislamiento y filtros por municipio o territorio especial): los CSV traen el área por clase de cada año, pero no qué pasó de una a otra. Se calcula el **cambio mínimo** que explica la diferencia: muestra la dirección del cambio y se queda corto en la cantidad.""")
    if medido:
        t = tabla(f"transiciones_{m}")
        pares = sorted({(int(a), int(b)) for a, b in zip(t["anio_ini"], t["anio_fin"])})
    c1, c2, c3 = st.columns(3)
    an = sorted(int(a) for a in base["Año"].unique())
    ops = []
    if medido and solo:
        ops.append("Medido píxel a píxel")
    ops.append("Estimado con los CSV")
    tipo = c3.radio("Cálculo", ops, key=f"k_tipo_{len(ops)}_{m}")
    if tipo.startswith("Medido"):
        a0 = c1.selectbox("Año inicial", sorted({p[0] for p in pares}), key="k_m0")
        a1 = c2.selectbox("Año final", sorted({p[1] for p in pares if p[0] == a0}, reverse=True), key=f"k_m1_{a0}")
        x = t[(t["anio_ini"] == a0) & (t["anio_fin"] == a1)]
        for c, v in terr.items():
            x = x[x[c].isin(v)]
        x = x.assign(ini=x["clase_ini"].replace({12: NV, 13: NV}), fin=x["clase_fin"].replace({12: NV, 13: NV}))
        x = x.groupby(["ini", "fin"], as_index=False)["ha"].sum()
    else:
        a0 = c1.selectbox("Año inicial", an[:-1], key="k_e0")
        a1 = c2.selectbox("Año final", [a for a in an if a > a0][::-1], key=f"k_e1_{a0}")
        x = flujos_estimados(m, a0, a1, json.dumps([terr, an[0], an[-1]], ensure_ascii=False), base)
    x = x[~((x["ini"] == NV) & (x["fin"] == NV))]
    if x.empty:
        st.info("No hay datos para esta selección.")
        return
    igual = x[(x["ini"] == x["fin"])]["ha"].sum()
    per, gan = x[(x["fin"] == NV)]["ha"].sum(), x[(x["ini"] == NV)]["ha"].sum()
    q = st.columns(4)
    q[0].metric("Siguió en la misma clase", corto(igual) + " ha")
    q[1].metric("Cambió de clase", corto(x["ha"].sum() - igual - per - gan) + " ha")
    q[2].metric(f"Salió ({NV_TXT[m].lower()})", corto(per) + " ha")
    q[3].metric("Entró", corto(gan) + " ha")
    if tipo.startswith("Estimado"):
        st.info("**Diagrama estimado.** Muestra el cambio neto mínimo entre clases, no las transiciones reales. Los cambios que se compensan dentro de un mismo municipio no se ven."
                + (" En el factsheet, 66,76 Mha siguieron en Núcleo entre 1985 y 2025 y 11,72 Mha perdieron la vegetación; aquí el valor estable sale más alto y la pérdida, más baja." if m == "Morfologia" and not terr else ""), icon="🧮")
    oc = st.toggle("Ocultar lo que no cambió", value=True, key="k_oc")
    if oc:
        x = x[x["ini"] != x["fin"]]
    if cl:
        x = x[x["ini"].isin(cl) | x["fin"].isin(cl)]
        st.caption("Solo se muestran los flujos que entran o salen de las clases elegidas en la barra lateral.")
    tot = x["ha"].sum()
    chico = x["ha"] < tot * 0.0005
    x = x[~chico]
    if x.empty:
        st.info("No hubo cambios que mostrar.")
        return
    cs = orden_clases(m, set(x["ini"]) | set(x["fin"]))
    if m == "Tamano_Parche":
        cs = [c for c in (0, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, NV) if c in cs]
    if m == "Iso_1000ha":
        cs = [c for c in (10, 1, 2, 3, 4, 5, 6, 7, 8, 9, NV) if c in cs]
    col = {**COLORES[m], NV: "#8B7D6B"}
    txt = lambda c: NV_TXT[m] if c == NV else etiqueta(m, c)
    ini, fin = [c for c in cs if (x["ini"] == c).any()], [c for c in cs if (x["fin"] == c).any()]
    pos = {("i", c): k for k, c in enumerate(ini)} | {("f", c): k + len(ini) for k, c in enumerate(fin)}
    si, sf = x.groupby("ini")["ha"].sum(), x.groupby("fin")["ha"].sum()

    def rgba(h, al):
        return f"rgba({int(h[1:3], 16)},{int(h[3:5], 16)},{int(h[5:7], 16)},{al})"

    def alturas(cs_, s):
        """Centro de cada nodo, en el orden lógico de las clases."""
        hueco = 0.032
        v = np.array([s[c] for c in cs_]) / tot * (1 - hueco * (max(len(ini), len(fin)) - 1))
        y = np.cumsum(v) - v / 2 + hueco * np.arange(len(cs_))
        return np.clip(y, 0.002, 0.998).tolist()
    fig = go.Figure(go.Sankey(arrangement="fixed", valueformat=",.0f", valuesuffix=" ha", textfont=dict(size=12, color="#111827"),
                              node=dict(label=[f"{txt(c)} · {corto(si[c])}" for c in ini] + [f"{txt(c)} · {corto(sf[c])}" for c in fin], color=[col[c] for c in ini + fin], pad=10, thickness=18, line_width=0,
                                        x=[0.001] * len(ini) + [0.999] * len(fin), y=alturas(ini, si) + alturas(fin, sf), hovertemplate="%{label}<extra></extra>"),
                              link=dict(source=[pos["i", c] for c in x["ini"]], target=[pos["f", c] for c in x["fin"]], value=x["ha"], color=[rgba(col[c], 0.45) for c in x["ini"]],
                                        hovertemplate="%{source.label} → %{target.label}<br><b>%{value}</b><extra></extra>")))
    fig.add_annotation(x=0, y=1.11, text=f"<b>{a0}</b>", showarrow=False, xref="paper", yref="paper", font_size=16)
    fig.add_annotation(x=1, y=1.11, text=f"<b>{a1}</b>", showarrow=False, xref="paper", yref="paper", font_size=16)
    ver(estilo(fig, 640).update_layout(margin=dict(l=10, r=10, t=85, b=30)), "sankey")
    st.caption(f"{nom(m)} · {donde(terr)} · {tipo[0].lower() + tipo[1:]}. Se omiten los flujos menores del 0,05 % del total mostrado."
               + (" «Fuera de las clases» reúne lo que no tiene vegetación y los parches que no cumplen los tamaños y distancias de la métrica." if m == "Iso_1000ha" else ""))
    aviso_beta([a for a in anios_beta(m) if a0 < a <= a1], " dentro del periodo que compara")


# ============================================================
# 5. MAPAS
# ============================================================
def figura_mapa(nivel, s, titulo_barra, escala, cuantiles, div=False, alto=620, textos=None, zona=None):
    gj = geojson(nivel)
    con = {f["id"]: f["properties"] for f in gj["features"]}
    s = s[[i in con for i in s.index]]
    fig = go.Figure()
    if nivel != "Departamento":
        base = geojson("Departamento")
        ids = [f["id"] for f in base["features"]]
        fig.add_trace(go.Choroplethmap(geojson=base, locations=ids, z=[0] * len(ids), colorscale=[[0, "#F1EFEA"], [1, "#F1EFEA"]], showscale=False, marker=dict(line=dict(color="#BDB7AC", width=0.7)), hoverinfo="skip"))
    lit = DATA / "mapas" / "litigio.geojson"
    if lit.exists():
        g2 = geojson("litigio")
        fig.add_trace(go.Choroplethmap(geojson=g2, locations=[f["id"] for f in g2["features"]], z=[0] * len(g2["features"]), colorscale=[[0, "#9CA3AF"], [1, "#9CA3AF"]], showscale=False,
                                       marker=dict(line=dict(color="#4B5563", width=0.8)), hovertemplate="Área en litigio Cauca–Huila<br>Sin departamento ni municipio en los datos<extra></extra>"))
    z = s.rank(pct=True) * 100 if cuantiles else s
    k = {}
    if div:
        v = float(np.nanquantile(s.abs(), 0.98)) or 1
        k = dict(zmin=-v, zmax=v)
    barra = dict(title=dict(text=("Percentil de<br>" if cuantiles else "") + titulo_barra, side="top"), thickness=14, len=0.5, x=0.01, xanchor="left", y=0.03, yanchor="bottom", bgcolor="rgba(255,255,255,.8)")
    if not cuantiles:
        barra["tickformat"] = ",~s" if s.abs().max() > 1e4 else ",~f"
    fig.add_trace(go.Choroplethmap(geojson=gj, locations=s.index, z=z, colorscale=escala, marker=dict(line=dict(color="white", width=0.15 if len(s) > 300 else 0.5), opacity=1), colorbar=barra,
                                   text=textos.reindex(s.index) if textos is not None else None, hovertemplate="%{text}<extra></extra>", **k))
    b = np.array([con[i]["b"] for i in s.index]) if zona else np.array([[-79.1, -4.3, -66.8, 12.6]])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    z0 = min(np.log2(360 * 1.0 / max(x1 - x0, 0.05)), np.log2(170 * alto / 400 / max(y1 - y0, 0.05)))
    fig.update_layout(map=dict(style="white-bg", center=dict(lon=(x0 + x1) / 2, lat=(y0 + y1) / 2), zoom=float(np.clip(z0 + 0.3, 3, 11))))
    return estilo(fig, alto).update_layout(margin=dict(l=0, r=0, t=0, b=0))


def tab_mapas(m, df, base, terr, cl, rango):
    ayuda("mapas y ranking", f"""
1. Elija el **nivel territorial**: regiones, departamentos, municipios, sitios Ramsar, resguardos o áreas protegidas.
2. Elija qué quiere ver:
   - **Valor del año:** {unidad(m)} en ese año.
   - **% del territorio:** qué parte de la métrica está en las clases elegidas. Necesita una clase en la barra lateral; por ejemplo, «≤ 30 m».
   - **Cambio:** diferencia frente al año inicial, en {unidad(m)} o en porcentaje. Azul es ganancia y rojo es pérdida.
3. Mueva el mapa con el ratón y acérquese con la rueda. El ranking de la derecha usa los mismos datos.

**Colores por percentil.** Si unos pocos territorios tienen valores enormes, los demás se ven del mismo color. El percentil ordena los territorios de menor a mayor: 90 significa que supera al 90 % de ellos.

Un territorio en beige no tiene dato o no tiene polígono en la capa. El polígono gris entre Cauca y Huila es un área en litigio: los datos no la asignan a ningún departamento ni municipio.""" + ("""

**Número o tamaño medio.** En **Qué medir** puede pintar el conteo real o el tamaño medio de los parches. Muchos parches y un tamaño medio pequeño indican fragmentación.""" if m == "N_Parches" else ""))
    real = elegir_medida(m, terr, cl, "m")
    c1, c2, c3, c4 = st.columns([1.2, 1.3, 1, 1])
    with c1:
        ds = dims(df, real)
        ini = dim_inicial(terr, ds)
        ini = "Departamento" if ini == "Region" and "Departamento" in ds else ini
        dim = st.selectbox("Nivel territorial", ds, index=ds.index(ini), format_func=TERR_TXT.get, key=f"m_dim_{ini}_{bool(real)}")
    an = sorted((int(a) for a in df["Año"].unique()), reverse=True)
    ops = ["Valor del año"] + (["% del territorio"] if cl else []) + (["Cambio absoluto", "Cambio en %"] if len(an) > 1 else [])
    que = c2.selectbox("Qué mostrar", ops, key=f"m_que_{bool(cl)}_{len(an) > 1}")
    a1 = c3.selectbox("Año", an, key="m_a1")
    a0 = None
    if que.startswith("Cambio"):
        prev = [a for a in an if a < a1][::-1]
        if not prev:
            st.info("Elija un año posterior al primero de la serie.")
            return
        a0 = c4.selectbox("Frente a", prev, key=f"m_a0_{a1}")
    uni = REAL[real][1] if real else unidad(m)
    valor = (lambda a: reales(dim, a, real, df)) if real else (lambda a: suma(df[df["Año"] == a], dim).astype(float))
    s1 = valor(a1)
    if que == "Valor del año":
        s, u, d = s1, uni, None
    elif que == "% del territorio":
        s, u, d = 100 * s1 / suma(base[base["Año"] == a1], dim).astype(float), "%", 2
    else:
        s0 = valor(a0)
        s0, s1 = s0.align(s1, fill_value=0.0)
        s, u, d = (s1 - s0, uni, None) if que == "Cambio absoluto" else (100 * (s1 - s0) / s0.where(s0 > 0), "%", 1)
    s = s.dropna().sort_values(ascending=False)
    s.index = s.index.astype(str)
    if s.empty:
        st.info("No hay datos para esta selección.")
        return
    div = que.startswith("Cambio")
    k1, k2, k3 = st.columns(3)
    cu = k1.toggle("Colores por percentil", value=dim not in ("Region", "Departamento") and not div, disabled=div, key=f"m_cu_{dim}_{div}") and not div
    zona = k2.toggle("Acercar a la selección", value=bool(terr), key=f"m_zona_{bool(terr)}")
    n = k3.slider("Territorios en el ranking", 5, 40, 15, key="m_n")
    rk = pd.Series(np.arange(1, len(s) + 1), index=s.index)
    tx = pd.Series([f"<b>{i}</b><br>{num(v, d)} {u}<br>Puesto {rk[i]} de {len(s)}" for i, v in s.items()], index=s.index)
    izq, der = st.columns([1.5, 1], gap="medium")
    esc = [[0, "#A8322D"], [0.25, "#E3A08F"], [0.5, "#F5F5F2"], [0.75, "#93BFD6"], [1, "#2166AC"]] if div else "YlGnBu"
    with izq:
        st.markdown(f"**{REAL[real][0] if real else nom(m)}{' · ' + ', '.join(etiqueta(m, c) for c in cl[:3]) + ('…' if len(cl) > 3 else '') if cl else ''} · {que.lower()} · {f'{a0}–{a1}' if a0 else a1}**")
        ver(figura_mapa(dim, s, u, esc, cu, div, textos=tx, zona=zona), "mapa")
    with der:
        if div:
            modo = st.radio("Ranking", ["Mayores pérdidas", "Mayores ganancias"], horizontal=True, key="m_rk")
            r = s.sort_values(ascending=modo == "Mayores pérdidas").head(n)
            r = r[r < 0] if modo == "Mayores pérdidas" else r[r > 0]
        else:
            r = s.head(n)
        if r.empty:
            st.info("Ningún territorio en este grupo.")
        else:
            r = r[::-1]
            lim = float(r.abs().max()) * 1.35
            fig = go.Figure(go.Bar(x=r, y=[i if len(i) < 38 else i[:36] + "…" for i in (x.replace("Entidad Territorial Indígena", "ETI").replace("Territorio Indígena", "TI") for x in r.index)], orientation="h", marker_color=[ROJO if v < 0 else ("#2166AC" if div else "#1D6996") for v in r],
                                   text=[(num(v, d) if u == "%" else corto(v)) for v in r], textposition="outside", cliponaxis=False, customdata=list(r.index), hovertemplate="%{customdata}: %{x:,.1f} " + u + "<extra></extra>"))
            fig.update_xaxes(range=[-lim, 0] if r.max() <= 0 else [0, lim], title=u, tickformat=",~s", nticks=5)
            ver(estilo(fig, max(320, 70 + 27 * len(r))), "rank")
    sin = [i for i in s.index if i not in {f["id"] for f in geojson(dim)["features"]}]
    if sin:
        st.caption(f"{len(sin)} de {len(s)} territorios no tienen polígono en la capa y solo salen en el ranking y la tabla.")
    with st.expander("Ver y descargar la tabla completa"):
        t = pd.DataFrame({"Puesto": rk, TERR_TXT[dim]: s.index, f"{que} ({u})": s.values}).reset_index(drop=True)
        st.dataframe(t, hide_index=True, width="stretch", column_config={f"{que} ({u})": st.column_config.NumberColumn(format="localized")})
        st.download_button("Descargar CSV", t.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), f"ranking_{real or m}_{dim}_{a1}.csv", "text/csv")
    b = [a for a in anios_beta(m) if (a0 is None and a == a1) or (a0 is not None and a0 < a <= a1)]
    aviso_beta(b, " dentro del periodo que compara" if a0 else "")

    if st.toggle("Ver las siete métricas juntas, por departamento", key="m_todas"):
        r = tabla("resumen_departamentos")
        cols = st.columns(3)
        lista = [(k, nom(k), unidad(k)) for k in METRICAS] + [("media", "Tamaño medio de parche", "ha")]
        for i, (k, n_, u_) in enumerate(lista):
            if k in ("N_Parches", "media"):
                q = reales("Departamento", a1, "media" if k == "media" else "parches")
            else:
                q = r[(r["metrica"] == k) & (r["Año"] == a1)].set_index("Departamento")["valor"].astype(float)
            if q.empty:
                continue
            with cols[i % 3]:
                st.markdown(f"**{n_}** · {a1}")
                ver(figura_mapa("Departamento", q, u_, "YlGnBu", k == "media", alto=360, textos=pd.Series([f"<b>{x}</b><br>{num(v)} {u_}" for x, v in q.items()], index=q.index)), f"mini_{k}")
        st.caption("Cada mapa tiene su propia escala: compare los territorios dentro de un mapa, no los colores entre mapas. Estos mapas usan todo el país y todas las clases. El de tamaño medio va por percentil, porque en la Amazonia es mucho mayor que en el resto.")


# ============================================================
# 6. NÚMERO Y TAMAÑO MEDIO DE PARCHES
# ============================================================
def tab_parches(terr, rango):
    ayuda("número y tamaño medio", """
1. Elija el **nivel**: país, región, departamento o municipio. En **Comparar con otros** puede añadir hasta seis territorios a las dos series.
2. Mire las dos series juntas: **más parches** y **menor tamaño medio** a la vez indican fragmentación.
3. Compare dos años en las barras y en el diagrama circular.

**Cómo leerlo.** Si bajan los dos, los parches pequeños están desapareciendo: no es recuperación.

**De dónde sale.** Es el conteo real: cada parche de los mapas anuales tiene un número propio y aquí se cuentan esos números. Es el mismo del factsheet. Tamaño medio = área dentro del territorio / número de parches. Un parche que cruza un límite cuenta una vez en cada territorio que toca: por eso la suma de los departamentos es mayor que el total del país.""", True)
    e = tabla("parches_exactos")
    c1, c2, c3, c4 = st.columns(4)
    ini = 3 if "Municipio" in terr else 2 if "Departamento" in terr else 1 if "Region" in terr else 0
    nivel = c1.selectbox("Nivel", ["Nacional", "Región", "Departamento", "Municipio"], index=ini, key=f"p_n_{ini}")
    x = e[e["Nivel"] == nivel]
    ops = sorted(x["Territorio"].unique())
    pre = [t for t in terr.get({"Región": "Region", "Departamento": "Departamento", "Municipio": "Municipio"}.get(nivel, ""), []) if t in ops]
    t = c2.selectbox("Territorio", ops, index=ops.index(pre[0]) if pre else 0, key=f"p_t_{nivel}_{pre[0] if pre else ''}")
    an = list(range(rango[0], rango[1] + 1))
    a0 = c3.selectbox("Comparar", an[:-1] or an, key="p_a0")
    a1 = c4.selectbox("con", [a for a in an if a > a0][::-1] or an, key=f"p_a1_{a0}")
    g = x[(x["Territorio"] == t) & x["Año"].between(*rango)].set_index("Año")
    if not {a0, a1} <= set(g.index):
        st.info("Este territorio no tiene parches en alguno de los dos años. Elija otros.")
        return
    um = 0.10 if nivel == "Municipio" else 0.03
    beta = sorted({2025} | set(saltos(g["parches"], um)) | set(saltos(g["media"], um)))
    otros = st.multiselect("Comparar con otros", [o for o in ops if o != t], default=[o for o in pre[1:] if o != t][:6], max_selections=6, key=f"p_o_{nivel}_{t}") if nivel != "Nacional" else []
    q = st.columns(3)
    n0, n1, m0, m1 = g.loc[a0, "parches"], g.loc[a1, "parches"], g.loc[a0, "media"], g.loc[a1, "media"]
    q[0].metric(f"Parches en {a1}", num(n1, 0), f"{num(n1 - n0, 0)} ({num(100 * (n1 - n0) / n0, 1)} %) desde {a0}".replace("−", "-"), delta_color="off")
    q[1].metric(f"Tamaño medio en {a1}", f"{num(m1, 1)} ha", f"{num(m1 - m0, 1)} ha ({num(100 * (m1 - m0) / m0, 1)} %) desde {a0}".replace("−", "-"), delta_color="off")
    q[2].metric("Ritmo de cambio", f"{num((n1 - n0) / (a1 - a0), 0)} parches/año", f"{num((m1 - m0) / (a1 - a0), 2)} ha/año de tamaño medio".replace("−", "-"), delta_color="off")
    k1, k2 = st.columns(2)
    z = x[x["Territorio"].isin([t, *otros]) & x["Año"].between(*rango)]
    kc = dict(color="Territorio", category_orders={"Territorio": [t, *otros]}, color_discrete_sequence=["#1B7F4B", "#C99A3B", "#1F77B4", "#A8322D", "#7B5EA7", "#E07B39", "#6B7280"])
    fig = px.line(z, x="Año", y="parches", markers=True, title="Número de parches", **kc) if otros else px.line(g.reset_index(), x="Año", y="parches", markers=True, color_discrete_sequence=["#3FA37C"], title=f"Número de parches · {t}")
    fig.update_yaxes(rangemode="tozero", title="", tickformat=",~f")
    with k1:
        ver(marcar_beta(estilo(fig, 360), beta, rango), "p1")
    fig = px.line(z, x="Año", y="media", markers=True, title="Tamaño medio de parche (ha)", **kc) if otros else px.area(g.reset_index(), x="Año", y="media", color_discrete_sequence=["#C99A3B"], title=f"Tamaño medio de parche (ha) · {t}")
    fig.update_yaxes(rangemode="tozero", title="", tickformat=",~f")
    with k2:
        ver(marcar_beta(estilo(fig, 360), beta, rango), "p2")
    aviso_beta([a for a in beta if rango[0] <= a <= rango[1]])
    r = e[(e["Nivel"] == "Región") & e["Año"].isin([a0, a1])].assign(Año=lambda d: d["Año"].astype(str))
    k1, k2 = st.columns(2)
    for col, v, ti, c, q_ in ((k1, "parches", "Número de parches por región", ["#B7E0CC", "#3FA37C"], "r1"), (k2, "media", "Tamaño medio por región (ha)", ["#E8D3A2", "#C99A3B"], "r2")):
        od = r[r["Año"] == str(a0)].sort_values(v, ascending=False)["Territorio"].tolist()
        fig = px.bar(r, y="Territorio", x=v, color="Año", barmode="group", orientation="h", color_discrete_sequence=c, category_orders={"Territorio": od, "Año": [str(a0), str(a1)]}, text=r[v].map(corto), title=ti)
        fig.update_traces(textposition="outside", cliponaxis=False, textangle=0, textfont_size=11, constraintext="none")
        fig.update_xaxes(title="", tickformat=",~f", nticks=5, range=[0, r[v].max() * 1.2])
        fig.update_yaxes(title="")
        with col:
            ver(estilo(fig, 380), q_)
    k1, k2 = st.columns([1, 3])
    med = k1.radio("Diagrama circular", ["Número de parches", "Tamaño medio"], key="p_med")
    v = "parches" if med.startswith("N") else "media"
    k1.caption("Departamentos de mayor a menor. El largo usa raíz cuadrada para que se vean los pequeños; la etiqueta da el valor real.")
    cols = st.columns(2)
    for cc, a in zip(cols, (a0, a1)):
        d = e[(e["Nivel"] == "Departamento") & (e["Año"] == a)].sort_values(v, ascending=False)
        h = np.sqrt(d[v])
        fig = go.Figure(go.Barpolar(r=h, theta=np.arange(len(d)) * 360 / len(d), width=360 / len(d) * 0.85, base=h.max() * 0.45, marker_color="#3FA37C" if v == "parches" else "#C99A3B",
                                    text=d["Territorio"], customdata=d[v], hovertemplate="%{text}: %{customdata:,.0f}<extra></extra>"))
        fig.update_polars(hole=0, bgcolor="white", radialaxis=dict(visible=False, range=[0, h.max() * 1.5]),
                          angularaxis=dict(direction="clockwise", rotation=90, tickvals=np.arange(len(d)) * 360 / len(d), ticktext=[f"{n} {corto(w)}" for n, w in zip(d["Territorio"], d[v])], tickfont_size=10, showgrid=False, showline=False))
        fig.add_annotation(text=f"<b>{a}</b>", showarrow=False, font_size=20)
        with cc:
            ver(estilo(fig, 560).update_layout(margin=dict(l=90, r=90, t=40, b=40)), f"circ_{a}")


# ============================================================
# 7. ESTADÍSTICAS
# ============================================================
def cuantiles(v, w, qs):
    o = np.argsort(v)
    v, w = np.asarray(v, float)[o], np.asarray(w, float)[o]
    if w.sum() <= 0:
        return [np.nan] * len(qs)
    c = np.cumsum(w) / w.sum()
    return [v[min(np.searchsorted(c, q), len(v) - 1)] for q in qs]


def resumen(s):
    return {"n": len(s), "Total": s.sum(), "Mínimo": s.min(), "Q1": s.quantile(.25), "Mediana": s.median(), "Q3": s.quantile(.75), "Máximo": s.max(), "Promedio": s.mean(), "Desv. estándar": s.std()}


def tab_estadisticas(m, df, terr, rango, cl):
    real = elegir_medida(m, terr, cl, "e")
    u = REAL[real][1] if real else unidad(m)
    que = REAL[real][0] if real else eje(m)
    ayuda("estadísticas", f"""
Primero elija qué se compara. Cada **observación** es un territorio (por ejemplo, un municipio) con su total de {u} en el año elegido. Los **grupos** son los conjuntos que se resumen (por ejemplo, regiones).

| Estadístico | Qué dice |
|---|---|
| **n** | Cuántos territorios se usaron |
| **Promedio** | El valor medio. Unos pocos territorios enormes lo suben mucho |
| **Mediana** | El valor del medio: la mitad de los territorios está por debajo. Representa mejor un territorio típico |
| **Q1 y Q3** | El 25 % de los territorios está por debajo de Q1 y el 75 %, por debajo de Q3 |
| **Desviación estándar** | Cuánto se alejan los territorios del promedio. Si es mayor que el promedio, son muy desiguales |
| **Tasa lineal** | (valor final − valor inicial) / años. Dice cuánto se gana o se pierde por año, en promedio |

El detalle de cada gráfica está junto a ella.""")
    ds = dims(df, real)
    c1, c2, c3 = st.columns(3)
    an = sorted((int(a) for a in df["Año"].unique()), reverse=True)
    a = c1.selectbox("Año", an + ["Promedio de todos los años"], key="e_a")
    ob = c2.selectbox("Observaciones", ds, index=ds.index("Municipio") if "Municipio" in ds else 0, format_func=lambda c: TERR_PL[c].capitalize(), key=f"e_ob_{bool(real)}")
    gs = [c for c in ds if c != ob and not (real and NIVEL_REAL.index(c) > NIVEL_REAL.index(ob))]
    gr = c3.selectbox("Grupos", gs, format_func=lambda c: TERR_PL[c].capitalize(), key=f"e_gr_{bool(real)}_{ob}") if gs else None
    d = df if isinstance(a, str) else df[df["Año"] == a]
    k = len(an) if isinstance(a, str) else 1
    if real:
        todos = [a] if not isinstance(a, str) else an
        tot = pd.concat([reales(ob, y, real, df) for y in todos], axis=1).mean(axis=1)
    else:
        tot = (suma(d, ob) / k).astype(float)
    tot = tot[tot > 0]
    if tot.empty:
        st.info("No hay datos para esta selección.")
        return
    por = pd.DataFrame()
    if gr:
        por = (suma(d, [gr, ob]) / k).astype(float).reset_index()
        if real:                       # cada territorio va al grupo donde tiene más parches
            por = por.sort_values("valor").drop_duplicates(ob, keep="last")
            por["valor"] = por[ob].astype(str).map(tot)
            por = por.dropna(subset=["valor"])
        por = por[por["valor"] > 0]
        por[[gr, ob]] = por[[gr, ob]].astype(str)
        go_ = por.groupby(gr)["valor"].sum().sort_values(ascending=False).index.tolist()
        sel = st.multiselect(f"{TERR_PL[gr].capitalize()} que se resumen", go_, default=go_[:7], max_selections=15, key=f"e_sel_{gr}_{m}")
        por = por[por[gr].isin(sel)]

    st.markdown(f"### 1. Resumen por {TERR_PL[ob]} ({u})")
    f = {"Toda la selección": resumen(tot)}
    if gr:
        f |= {t: resumen(por.loc[por[gr] == t, "valor"]) for t in sel}
    f = pd.DataFrame(f).T
    st.dataframe(formato(f.drop(columns="Total") if real else f, enteros=("n",)), width="stretch")
    st.caption(f"Cada dato es el total de un territorio en {a if not isinstance(a, str) else 'un año promedio'}, no una fila del CSV.")
    if a == 2025:
        aviso_beta([2025])

    if m in TIEMPO:
        st.markdown("### Edad ponderada por área")
        ayuda("edad ponderada", "Cada hectárea cuenta según su edad. Una **mediana** de 8 años significa que la mitad del área tiene 8 años o menos. P5 y P95 encierran el 90 % central del área. La edad se cuenta desde el inicio de la serie (1985): la edad máxima significa «esa edad o más».")

        def ed(g):
            v = g.groupby("Clase")["valor"].sum()
            p = cuantiles(v.index, v.values, [.05, .25, .5, .75, .95])
            return dict(zip(["P5", "Q1", "Mediana", "Q3", "P95"], p)) | {"Promedio": np.average(v.index, weights=v.values)}
        f = {"Toda la selección": ed(d)} | ({t: ed(d[d[gr] == t]) for t in sel} if gr else {})
        t = pd.DataFrame(f).T
        fig = go.Figure([go.Box(y=[i], q1=[r["Q1"]], median=[r["Mediana"]], q3=[r["Q3"]], lowerfence=[r["P5"]], upperfence=[r["P95"]], mean=[r["Promedio"]], orientation="h", name=i, marker_color="#3B7A99") for i, r in t.iterrows()][::-1])
        fig.update_xaxes(title="Edad (años) · caja: Q1 a Q3 · bigotes: P5 a P95")
        ver(estilo(fig, 110 + 42 * len(t), showlegend=False), "edad")
        st.dataframe(formato(t), width="stretch")

    st.divider()
    st.markdown("### 2. Tasa de cambio")
    ayuda("tasa de cambio", f"""Fórmula: **(valor final − valor inicial) / años transcurridos**. Un valor negativo es una pérdida.
- **{u}/año:** cantidad media por año. Los territorios grandes tienen tasas mayores.
- **% anual:** la misma tasa frente al valor inicial. Sirve para comparar territorios de distinto tamaño.

Solo usa los dos extremos: si uno cae en un año BETA, la tasa cambia mucho. Pruebe terminar en 2024.""")
    c1, c2, _ = st.columns([1, 1, 2])
    asc = an[::-1]
    if len(asc) < 2:
        st.info("Se necesitan al menos dos años.")
    else:
        a0 = c1.selectbox("Año inicial", asc[:-1], key="t_a0")
        a1 = c2.selectbox("Año final", [x for x in asc if x > a0][::-1], key=f"t_a1_{a0}")
        dim = gr or ob
        if real:
            e = pd.concat({y: reales(dim, y, real, df) for y in (a0, a1)}, axis=1).fillna(0)
        else:
            e = suma(df[df["Año"].isin([a0, a1])], ["Año", dim]).astype(float).unstack(0).reindex(columns=[a0, a1]).fillna(0)
        e.index = e.index.astype(str)
        s2 = suma(df[df["Año"].isin([a0, a1])], "Año").astype(float).reindex([a0, a1]).fillna(0)
        e = e[e.index.isin(sel)] if gr else e.nlargest(15, a1)
        if real:
            q = tabla("parches_exactos")
            s2 = q[(q["Nivel"] == "Nacional")].set_index("Año")[real].astype(float).loc[[a0, a1]]
        e = pd.concat([pd.DataFrame([s2.values], columns=[a0, a1], index=["Colombia" if real else "Toda la selección"]), e])
        ta = (e[a1] - e[a0]) / (a1 - a0)
        tp = 100 * ta / e[a0].replace(0, np.nan)
        e = pd.DataFrame({f"{a0} ({u})": e[a0], f"{a1} ({u})": e[a1], f"Tasa ({u}/año)": ta, "Tasa (% anual)": tp})
        st.dataframe(formato(e, pct=("Tasa (% anual)",)), width="stretch")
        aviso_beta([x for x in anios_beta(m) if a0 < x <= a1], " dentro del periodo que compara")

    st.divider()
    st.markdown("### 3. ¿Dónde se ubica un territorio?")
    ayuda("histograma y diagrama de caja", f"""
1. Elija un territorio en **Ubicar**. Una línea roja marca su posición.
2. El **histograma** cuenta cuántos {TERR_PL[ob]} hay en cada rango de valores. Las líneas grises son Q1, mediana y Q3.
3. La **caja** de abajo resume lo mismo: va de Q1 a Q3, y la línea interior es la mediana. Los puntos sueltos son valores atípicos.

El eje es logarítmico: cada marca vale 10 veces la anterior. Así caben en la misma gráfica territorios de 1 {u} y de un millón.""")
    o = tot.sort_values(ascending=False)
    o.index = o.index.astype(str)
    pre = [t for t in terr.get(ob, []) if t in o.index]
    t = st.selectbox("Ubicar", ["Ninguno"] + o.index.tolist(), index=1 + o.index.get_loc(pre[0]) if pre else 0, key=f"e_ub_{ob}_{pre[0] if pre else ''}")
    lg = np.log10(o)
    y, b = np.histogram(lg, bins=min(40, max(8, int(np.sqrt(len(lg)) * 1.5))))
    fig = go.Figure(go.Bar(x=(b[:-1] + b[1:]) / 2, y=y, width=np.diff(b) * 0.96, marker_color="#8DBFA8", customdata=np.c_[10 ** b[:-1], 10 ** b[1:]], hovertemplate="%{customdata[0]:,.1f} a %{customdata[1]:,.1f} " + u + "<br>%{y} territorios<extra></extra>"))
    fig.add_trace(go.Box(x=lg, yaxis="y2", marker_color="#4B7F68", name="", hoverinfo="skip", line_width=1.5, marker_size=4))
    for q, n, pos in ((.25, "Q1", "top left"), (.5, "Mediana", "top"), (.75, "Q3", "top right")):
        v = lg.quantile(q)
        fig.add_vline(x=v, line=dict(color="#6B7280", dash="dash", width=1.2), annotation_text=f"{n}: {corto(10 ** v)}", annotation_font_size=11, annotation_position=pos)
    if t != "Ninguno":
        fig.add_vline(x=lg[t], line=dict(color=ROJO, width=3))
    tk = np.arange(np.floor(lg.min()), np.ceil(lg.max()) + 1)
    fig.update_xaxes(tickvals=tk, ticktext=[corto(10 ** i) if i >= 0 else num(10 ** i, int(-i)) for i in tk], title=f"{que}{' (ha)' if real == 'media' else ''} (escala logarítmica)")
    estilo(fig, 470, showlegend=False)
    fig.update_layout(yaxis=dict(domain=[0.26, 1], title=f"Número de {TERR_PL[ob]}"), yaxis2=dict(domain=[0, 0.16], visible=False))
    ver(fig, "hist")
    if t != "Ninguno":
        p = 100 * (o < o[t]).mean()
        st.success(f"**{t}**: {num(o[t])} {u}. Ocupa el puesto {o.index.get_loc(t) + 1} de {len(o)} y supera al {num(p, 0)} % de los {TERR_PL[ob]}.")

    if gr and len(por):
        st.divider()
        st.markdown("### 4. Comparación de distribuciones")
        ayuda("violines", f"""Cada violín muestra cómo se reparten los {TERR_PL[ob]} de un grupo. Donde es más ancho hay más territorios con ese valor.
La caja interior va de Q1 a Q3 y la línea es la mediana. Un violín largo indica territorios muy distintos entre sí; uno corto, parecidos. Se omiten los grupos con menos de 5 territorios.""")
        w = por[por.groupby(gr)["valor"].transform("size") >= 5].assign(lg=lambda q: np.log10(q["valor"]))
        if w.empty:
            st.info("Ningún grupo tiene 5 territorios o más.")
        else:
            od = w.groupby(gr)["lg"].median().sort_values(ascending=False).index.tolist()
            fig = px.violin(w, x="lg", y=gr, box=True, points=False, category_orders={gr: od}, color_discrete_sequence=["#6FAE95"])
            fig.update_traces(hoverinfo="skip", hovertemplate=None)
            tk = np.arange(np.floor(w["lg"].min()), np.ceil(w["lg"].max()) + 1)
            fig.update_xaxes(tickvals=tk, ticktext=[corto(10 ** i) if i >= 0 else num(10 ** i, int(-i)) for i in tk], title=f"{que} por {TERR_TXT[ob].lower()} (escala logarítmica)")
            fig.update_yaxes(title="")
            ver(estilo(fig, 120 + 60 * len(od)), "violin")


# ============================================================
# 8. GUÍA
# ============================================================
def tab_guia():
    st.markdown("### Primeros pasos")
    st.markdown("""
1. En la barra de la izquierda elija una **métrica**.
2. Si quiere, limite los **años** y el **territorio**. Sin filtro, ve todo el país.
3. Elija una sección arriba. Cada una abre con un recuadro **ℹ️ Cómo usar**.
4. Para guardar una gráfica, ponga el cursor encima y use la cámara. Para ampliar una zona, arrastre; para volver, doble clic.""")
    st.markdown("### Qué sección usar")
    st.markdown("""
| Si quiere saber… | Use |
|---|---|
| Cómo ha cambiado en el tiempo | Serie temporal |
| Qué territorio tiene más | Barras o Mapas |
| De qué clases está hecho un territorio | Composición |
| De qué clase a qué clase pasó la vegetación | Flujos (Morfología, Tamaño de Parche y Aislamiento) |
| Si la vegetación se está fragmentando | Número y tamaño medio (en Número de Parches). También en Mapas, Barras y Estadísticas, con **Qué medir** |
| Cuánto se gana o pierde por año, o si un territorio es atípico | Estadísticas |""")
    st.markdown("### Las métricas")
    for k, v in METRICAS.items():
        st.markdown(f"- **{v['nombre']}.** {v['que']}")
    st.markdown("### Antes de citar una cifra")
    st.markdown("""
- **Datos BETA.** La colección está en ajuste. La franja naranja y el aviso amarillo señalan cambios bruscos: 2025 en todas las métricas, y otros años que el programa detecta al comparar cada cambio con los cambios usuales de la serie.
- **Número de Parches.** Hay dos conteos. El **real** cuenta los parches de los mapas, es el del factsheet y trae el tamaño medio; existe para el país, las regiones, los departamentos y los municipios. El **aproximado** viene de `N_Parches_Nacional_1985_2025.csv`, que divide el área de cada clase por su tamaño: sirve para separar por clase y para áreas protegidas, resguardos y sitios Ramsar, pero no incluye parches de menos de 1 ha y no coincide con el real.
- **El conteo real no se suma.** Un parche que cruza un límite cuenta en cada territorio que toca.
- **Años distintos, mapas distintos.** En Morfología, los años 2011 a 2024 suman más vegetación que las demás métricas. Compare esos años solo entre sí.
- **Territorios que se cruzan.** Un área protegida puede estar dentro de un resguardo o de un sitio Ramsar. No sume territorios especiales entre sí.
- **Bogotá** está sumada a Cundinamarca.""")
    st.markdown("### Fuente")
    st.markdown("MapBiomas Colombia. MapBiomas Degradación, colección BETA (1985–2025). Los datos y límites son de [MapBiomas Colombia](https://colombia.mapbiomas.org). Los límites de las áreas protegidas son del [RUNAP](https://runap.parquesnacionales.gov.co), de Parques Nacionales Naturales de Colombia (CC BY-SA 4.0), simplificados para el mapa. Cite las fuentes al usar las cifras y los mapas.")


# ============================================================
# CLAVE DE ACCESO (opcional)
# ============================================================
def pedir_clave():
    """Si en Streamlit (App settings > Secrets) hay una línea  clave = "..."  la pide antes de mostrar los datos.
    Sin esa línea, la aplicación abre directamente. No escriba la clave en este archivo."""
    try:
        clave = str(st.secrets["clave"]).strip()
    except Exception:                       # no hay Secrets o no tienen «clave»
        return
    if not clave or st.session_state.get("_acceso"):
        return
    st.title("🌳 Degradación y fragmentación de la vegetación natural · Colombia")
    with st.form("acceso"):
        x = st.text_input("Clave de acceso", type="password")
        if st.form_submit_button("Entrar", type="primary"):
            if hmac.compare_digest(x.strip().encode(), clave.encode()):
                st.session_state["_acceso"] = True
                st.rerun()
            time.sleep(1.5)                 # frena los intentos seguidos
            st.error("La clave no es correcta.")
    st.caption("Pida la clave a la persona que le envió el enlace.")
    st.stop()


# ============================================================
def main():
    pedir_clave()
    st.markdown("""<style>.stApp h1{font-size:1.6rem;padding:0 0 .2rem 0}[data-testid="stMetricValue"]{font-size:1.55rem}.block-container{padding-top:2.5rem}</style>""", unsafe_allow_html=True)
    st.title("🌳 Degradación y fragmentación de la vegetación natural · Colombia")
    if not (DATA / "meta.json").exists():
        st.error("No encuentro la carpeta data. Corra `python preparar_datos.py`.")
        st.stop()
    if "metrica" not in st.session_state:      # enlace directo: ?metrica=Morfologia&seccion=Flujos
        q = st.query_params
        if q.get("metrica") in METRICAS:
            st.session_state["metrica"] = q["metrica"]
        st.session_state["_sec0"] = q.get("seccion", "")
    m, df, base, terr, cl, rango = filtros()
    st.caption(f"MapBiomas Degradación Colombia · colección BETA · {rango[0]}–{rango[1]}")
    if df.empty:
        st.warning("No hay datos con estos filtros. Quite alguno en la barra lateral.")
        st.stop()
    media = None
    ult = int(df["Año"].max())
    pri = int(df["Año"].min())
    s = suma(df[df["Año"].isin([pri, ult])], "Año").astype(float)
    if m == "N_Parches" and not cl and (not terr or (set(terr) <= set(NIVEL_REAL) and len(list(terr.values())[-1]) == 1)):
        e = tabla("parches_exactos")
        niv, t = (TERR_TXT[list(terr)[-1]], list(terr.values())[-1][0]) if terr else ("Nacional", "Colombia")
        e = e[(e["Nivel"] == niv) & (e["Territorio"] == t)].set_index("Año")
        if ult in e.index and pri in e.index:
            s, media = e["parches"].astype(float), e["media"]           # conteo real
    c = st.columns([1.6, 1, 1, 1] + ([1] if media is not None else []))
    c[0].metric("Métrica", nom(m) if len(nom(m)) < 30 else "Aislamiento (1000 ha)", help=nom(m))
    c[1].metric(f"{'Parches' if m == 'N_Parches' else 'Área'} en {ult}{' (aprox.)' if m == 'N_Parches' and media is None else ''}", f"{corto(s[ult])}{'' if unidad(m) == 'parches' else ' ha'}", help="Suma de un solo año, con los filtros de la barra lateral." + (" Para el país o para una sola región, departamento o municipio es el conteo real; con otros filtros es el aproximado del CSV." if m == "N_Parches" else ""))
    c[2].metric(f"Cambio desde {pri}", f"{'+' if s[ult] > s[pri] else ''}{num(100 * (s[ult] / s[pri] - 1), 1)} %" if pri < ult and s[pri] > 0 else "—")
    c[3].metric("Territorio", donde(terr) if len(donde(terr)) < 22 else f"{sum(map(len, terr.values()))} elegidos", help=donde(terr))
    if media is not None:
        c[4].metric(f"Tamaño medio en {ult}", f"{corto(media[ult])} ha", f"{num(100 * (media[ult] / media[pri] - 1), 1)} % desde {pri}".replace("−", "-"), delta_color="off")
    ops = (["🔢 Número y tamaño medio"] if m == "N_Parches" else []) + ["📈 Serie temporal", "📊 Barras", "🧩 Composición"] + (["🔀 Flujos"] if m in SANKEY else []) + ["🗺️ Mapas", "📉 Estadísticas", "📖 Guía"]
    ini = st.session_state.pop("_sec0", "") if "_sec0" in st.session_state else ""
    if st.session_state.get("sec") not in ops:
        st.session_state["sec"] = next((o for o in ops if ini and ini.lower() in o.lower()), ops[0])
    v = st.segmented_control("Sección", ops, key="sec", label_visibility="collapsed") or ops[0]
    if "Número" in v:
        tab_parches(terr, rango)
    elif "Serie" in v:
        tab_serie(m, df, terr, rango)
    elif "Barras" in v:
        tab_barras(m, df, terr, cl)
    elif "Compos" in v:
        tab_composicion(m, df, terr)
    elif "Flujos" in v:
        tab_sankey(m, base, terr, cl)
    elif "Mapas" in v:
        tab_mapas(m, df, base, terr, cl, rango)
    elif "Estad" in v:
        tab_estadisticas(m, df, terr, rango, cl)
    else:
        tab_guia()


main()
