import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MultipleLocator
from shapely.geometry import LineString, Polygon
import io
import zipfile
import numpy as np

# ================= PAGE SETUP & CSS =================
st.set_page_config(page_title="Shiv Ansh Infra CS Engine (Auto-Top)", layout="wide", initial_sidebar_state="expanded")

custom_css = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stToolbar"] {visibility: hidden !important;}
[data-testid="stHeaderActionElements"] {visibility: hidden !important;}
.viewerBadge_container {display: none !important;}
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

if 'ogl_df' not in st.session_state:
    st.session_state.ogl_df = pd.DataFrame()
if 'frl_df' not in st.session_state:
    st.session_state.frl_df = pd.DataFrame()

st.title("Shiv Ansh Infra Earthwork CS Engine (Auto Top-Width)")

# ================= HELPER FUNCTIONS =================
def standardize_df(df):
    """Flexible column matcher to prevent KeyError (handles spaces/case/FRL/RL/Top)."""
    df.columns = [str(c).strip() for c in df.columns]
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if 'chainage' in cl or cl == 'ch':
            col_map[c] = 'Chainage'
        elif 'offset' in cl or cl in ['off', 'dist', 'distance', 'x']:
            col_map[c] = 'Offset'
        elif any(k in cl for k in ['elev', 'frl', 'rl', 'top', 'level', 'z']):
            col_map[c] = 'Elevation'
    df = df.rename(columns=col_map)
    required = {'Chainage', 'Offset', 'Elevation'}
    if not required.issubset(df.columns):
        return None, f"Missing columns! Required: Chainage, Offset, Elevation (or FRL). Found: {list(df.columns)}"
    df = df[['Chainage', 'Offset', 'Elevation']].dropna()
    df['Chainage'] = df['Chainage'].apply(lambda x: f"{float(x):g}" if pd.notnull(x) else str(x))
    df['Offset'] = df['Offset'].astype(float)
    df['Elevation'] = df['Elevation'].astype(float)
    return df, None

def calculate_toe_points(ogl_line, edge_x, edge_y, slope_ratio, is_left, max_toe):
    if slope_ratio == 0:
        vert_line = LineString([(edge_x, edge_y + 100), (edge_x, edge_y - 100)])
        inter = vert_line.intersection(ogl_line)
        ogl_y = inter.y if (not inter.is_empty and inter.geom_type == 'Point') else edge_y - 3
        return [(edge_x, ogl_y), (edge_x, edge_y)] if is_left else [(edge_x, edge_y), (edge_x, ogl_y)]
    
    vert_edge = LineString([(edge_x, edge_y + 100), (edge_x, edge_y - 100)])
    edge_inter = vert_edge.intersection(ogl_line)
    
    if not edge_inter.is_empty:
        ogl_y_at_edge = edge_inter.y if edge_inter.geom_type == 'Point' else (edge_inter.geoms[0].y if edge_inter.geom_type == 'MultiPoint' else edge_y - 1)
    else:
        ogl_y_at_edge = edge_y - 1
        
    is_fill = edge_y >= ogl_y_at_edge
    direction = -1 if is_left else 1
    ext_x = edge_x + direction * 200
    drop = 200 / slope_ratio
    slope_line = LineString([(edge_x, edge_y), (ext_x, edge_y - drop)]) if is_fill else LineString([(edge_x, edge_y), (ext_x, edge_y + drop)])
    
    inter = slope_line.intersection(ogl_line)
    int_x, int_y = None, None
    
    if not inter.is_empty:
        if inter.geom_type == 'Point':
            int_x, int_y = inter.x, inter.y
        elif inter.geom_type == 'MultiPoint':
            pts = list(inter.geoms)
            pts.sort(key=lambda p: abs(p.x - edge_x))
            int_x, int_y = pts[0].x, pts[0].y
            
    exceeds_limit = True if int_x is None else (is_left and int_x < max_toe) or (not is_left and int_x > max_toe)
    
    if exceeds_limit:
        dist = abs(max_toe - edge_x)
        slope_y_at_wall = edge_y - (dist / slope_ratio) if is_fill else edge_y + (dist / slope_ratio)
        vert = LineString([(max_toe, edge_y + 100), (max_toe, edge_y - 100)])
        v_inter = vert.intersection(ogl_line)
        ogl_y_at_wall = v_inter.y if (not v_inter.is_empty and v_inter.geom_type == 'Point') else slope_y_at_wall - 2
        return [(max_toe, ogl_y_at_wall), (max_toe, slope_y_at_wall)] if is_left else [(max_toe, slope_y_at_wall), (max_toe, ogl_y_at_wall)]
        
    return [(int_x, int_y)]

def get_elev(line, target_x):
    vert = LineString([(target_x, -10000), (target_x, 10000)])
    inter = line.intersection(vert)
    if not inter.is_empty:
        if inter.geom_type == 'Point':
            return f"{inter.y:.3f}"
        elif inter.geom_type == 'MultiPoint':
            return f"{inter.geoms[0].y:.3f}"
        elif inter.geom_type == 'LineString':
            return f"{list(inter.coords)[0][1]:.3f}"
        else:
            return f"{inter.bounds[1]:.3f}"
            
    min_x, min_y, max_x, max_y = line.bounds
    if abs(target_x - min_x) <= 0.005:
        return f"{next((p[1] for p in line.coords if p[0] == min_x), line.coords[0][1]):.3f}"
    if abs(target_x - max_x) <= 0.005:
        return f"{next((p[1] for p in line.coords if p[0] == max_x), line.coords[-1][1]):.3f}"
    return "-"

def get_center_elev(points):
    """Returns elevation at Offset 0 (interpolated if needed, or nearest point)."""
    if len(points) == 1:
        return points[0][1]
    line = LineString(points)
    val = get_elev(line, 0.0)
    if val != "-":
        return float(val)
    nearest = min(points, key=lambda p: abs(p[0]))
    return nearest[1]

# ================= SIDEBAR UI =================
st.sidebar.header("📁 File Uploads")

ogl_sample = "Chainage,Offset,Elevation\n10,-15,98.500\n10,-10,98.600\n10,-5,98.700\n10,0,98.800\n10,5,98.700\n10,10,98.600\n10,15,98.500\n20,-15,99.100\n20,-10,99.200\n20,-5,99.400\n20,0,99.500\n20,5,99.300\n20,10,99.200\n20,15,99.100"
frl_sample = "Chainage,Offset,Elevation\n10,-5.0,99.350\n10,-3.5,99.412\n10,0.0,99.500\n10,3.5,99.412\n10,5.0,99.350\n20,-5.0,100.050\n20,-3.5,100.112\n20,0.0,100.200\n20,3.5,100.112\n20,5.0,100.050"

st.sidebar.markdown("<span style='font-size:12px; color:gray;'>Download Sample Formats:</span>", unsafe_allow_html=True)
col_samp1, col_samp2 = st.sidebar.columns(2)
with col_samp1:
    st.download_button(label="📄 OGL Template", data=ogl_sample, file_name="Sample_OGL.csv", mime="text/csv", use_container_width=True)
with col_samp2:
    st.download_button(label="📄 FRL Template", data=frl_sample, file_name="Sample_FRL_Top.csv", mime="text/csv", use_container_width=True)

st.sidebar.markdown("---")

ogl_file = st.sidebar.file_uploader("Upload OGL CSV", type=['csv'])
frl_file = st.sidebar.file_uploader("Upload FRL / Top Profile CSV (Optional)", type=['csv'])

if ogl_file:
    df_o, err_o = standardize_df(pd.read_csv(ogl_file))
    if err_o:
        st.sidebar.error(f"OGL File Error: {err_o}")
    else:
        st.session_state.ogl_df = df_o

if frl_file:
    df_f, err_f = standardize_df(pd.read_csv(frl_file))
    if err_f:
        st.sidebar.error(f"FRL File Error: {err_f}")
    else:
        st.session_state.frl_df = df_f
else:
    if frl_file is None and st.session_state.frl_df.empty:
        st.session_state.frl_df = pd.DataFrame()

st.sidebar.header("📝 Project Details")
show_branding = st.sidebar.checkbox("☑ Show Company Branding", value=True)
dept_name = st.sidebar.text_input("Department Name", "Public Works Department (PWD)")
work_name = st.sidebar.text_input("Name of Work", "Construction of Road Project")

st.sidebar.header("⚙️ Parameters")
title_prefix = st.sidebar.text_input("Plot Title Prefix", "Cross Section at CH: ")

st.sidebar.markdown("**Pavement Crust Layers**")
include_crust = st.sidebar.checkbox("☑ Include Crust Layers", value=True)
crust_thk = {'bc': 0.0, 'dbm': 0.0, 'wmm': 0.0, 'gsb': 0.0, 'subgrade': 0.0}
crust_slope = 0.0

if include_crust:
    crust_slope = st.sidebar.number_input("Crust Side Slope (H:1)", value=1.0, format="%.2f")
    cr_c1, cr_c2 = st.sidebar.columns(2)
    with cr_c1:
        crust_thk['bc'] = st.number_input("BC (mm)", value=40.0)
        crust_thk['wmm'] = st.number_input("WMM (mm)", value=250.0)
        crust_thk['subgrade'] = st.number_input("Subgrade (mm)", value=500.0)
    with cr_c2:
        crust_thk['dbm'] = st.number_input("DBM (mm)", value=75.0)
        crust_thk['gsb'] = st.number_input("GSB (mm)", value=230.0)

st.sidebar.markdown("**Toe Slopes & Limits**")
col1, col2 = st.sidebar.columns(2)
with col1:
    st.markdown("**LEFT SIDE**")
    l_slope = st.number_input("L-Toe Slope (H:1)", value=2.0)
    max_