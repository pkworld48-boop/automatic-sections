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
    max_l_toe = -abs(st.number_input("Max L-Toe", value=30.0))
with col2:
    st.markdown("**RIGHT SIDE**")
    r_slope = st.number_input("R-Toe Slope (H:1)", value=2.0)
    max_r_toe = abs(st.number_input("Max R-Toe", value=30.0))

# ================= MAIN AREA =================
if not st.session_state.ogl_df.empty:
    chainages = st.session_state.ogl_df['Chainage'].unique()
    
    col_sel, col_msg, col_btn = st.columns([2, 4, 4])
    with col_sel:
        ch_sel = st.selectbox("Select Chainage", chainages)
        
    frl_ch_df = st.session_state.frl_df[st.session_state.frl_df['Chainage'] == ch_sel] if not st.session_state.frl_df.empty else pd.DataFrame()
    has_frl = not frl_ch_df.empty
    
    with col_msg:
        st.write("")
        if has_frl:
            pts = sorted(list(zip(frl_ch_df['Offset'].tolist(), frl_ch_df['Elevation'].tolist())), key=lambda p: p[0])
            auto_w = pts[-1][0] - pts[0][0]
            st.success(f"Auto Top Width: {auto_w:.2f}m ({pts[0][0]:g}m to {pts[-1][0]:g}m)")
        else:
            st.warning("FRL Missing: Showing OGL Only")
            
    with col_btn:
        st.write("")
        view_mode = st.radio("View Mode", ["Cross Section", "L-Section"], horizontal=True, label_visibility="collapsed")

    def shift_profile_down(pts, thk, slope):
        """Shifts a top profile down by thk and widens outer edges by thk * slope."""
        if len(pts) == 1:
            x, y = pts[0]
            return [(x - thk * slope, y - thk), (x + thk * slope, y - thk)]
        new_pts = []
        for i, (x, y) in enumerate(pts):
            if i == 0:
                new_pts.append((x - thk * slope, y - thk))
            elif i == len(pts) - 1:
                new_pts.append((x + thk * slope, y - thk))
            else:
                new_pts.append((x, y - thk))
        return new_pts

    def get_geometry(ogl_line, frl_points):
        total_crust_m = sum(crust_thk.values()) / 1000.0 if include_crust else 0.0
        
        if include_crust and total_crust_m > 0:
            core_pts = shift_profile_down(frl_points, total_crust_m, crust_slope)
        else:
            core_pts = list(frl_points)
            
        outer_l_x, outer_l_y = core_pts[0]
        outer_r_x, outer_r_y = core_pts[-1]

        prop_pts = calculate_toe_points(ogl_line, outer_l_x, outer_l_y, l_slope, True, max_l_toe) + \
                   core_pts + \
                   calculate_toe_points(ogl_line, outer_r_x, outer_r_y, r_slope, False, max_r_toe)
                   
        return prop_pts, core_pts

    def draw_cs(current_ch):
        ch_df = st.session_state.ogl_df[st.session_state.ogl_df['Chainage'] == current_ch].copy()
        if ch_df.empty:
            return None
            
        f_df = st.session_state.frl_df[st.session_state.frl_df['Chainage'] == current_ch].copy() if not st.session_state.frl_df.empty else pd.DataFrame()
        is_frl_present = not f_df.empty
        
        ogl_points = sorted(list(zip(ch_df['Offset'].tolist(), ch_df['Elevation'].tolist())), key=lambda pt: pt[0])
        ogl_line = LineString([(-500, ogl_points[0][1])] + ogl_points + [(500, ogl_points[-1][1])])
        
        plot_ogl_x = [pt[0] for pt in ogl_points]
        plot_ogl_y = [pt[1] for pt in ogl_points]
        
        if is_frl_present:
            frl_points = sorted(list(zip(f_df['Offset'].tolist(), f_df['Elevation'].tolist())), key=lambda pt: pt[0])
            frl_x = [pt[0] for pt in frl_points]
            frl_y = [pt[1] for pt in frl_points]
            center_frl = get_center_elev(frl_points)
            
            prop_pts, core_pts = get_geometry(ogl_line, frl_points)
            prop_x, prop_y = [p[0] for p in prop_pts], [p[1] for p in prop_pts]
            prop_line = LineString(prop_pts)
            
            if min(prop_x) < plot_ogl_x[0]:
                plot_ogl_x.insert(0, min(prop_x)); plot_ogl_y.insert(0, plot_ogl_y[0])
            if max(prop_x) > plot_ogl_x[-1]:
                plot_ogl_x.append(max(prop_x)); plot_ogl_y.append(plot_ogl_y[-1])
            
        fig, ax = plt.subplots(figsize=(11, 7.8))
        fig.subplots_adjust(left=0.300, bottom=0.55, right=0.95, top=0.82) 
        
        if show_branding:
            fig.text(0.05, 0.95, "SHIV ANSH INFRA", fontsize=16, fontweight='bold', color='navy')
            fig.text(0.05, 0.91, "DGPS Survey & Infra Solutions", fontsize=10, fontstyle='italic', color='dimgray')
        
        fig.text(0.65, 0.96, dept_name, fontsize=14, fontweight='bold', ha='center', color='black')
        fig.text(0.65, 0.92, work_name, fontsize=11, ha='center', color='dimgray')

        ax.plot(plot_ogl_x, plot_ogl_y, marker='o', color='green', label='OGL', linewidth=2)
        
        layers_legend_handles = []
        
        if is_frl_present:
            ax.plot(prop_x, prop_y, marker='s', color='blue', label='Earthwork / Formation Line', linewidth=2, linestyle='--' if include_crust else '-')
            ax.plot(frl_x, frl_y, color='navy', linewidth=2.5, label='FRL Top Surface')
            ax.plot([0], [center_frl], marker='*', color='red', markersize=10, label=f'Center FRL ({center_frl:.3f}m)')

            if include_crust and sum(crust_thk.values()) > 0:
                curr_pts = list(frl_points)
                layers = [
                    ('BC', crust_thk['bc']/1000.0, 'black', 0.8, ''),
                    ('DBM', crust_thk['dbm']/1000.0, 'dimgray', 0.9, ''),
                    ('WMM', crust_thk['wmm']/1000.0, 'orange', 0.6, '...'),
                    ('GSB', crust_thk['gsb']/1000.0, 'gold', 0.5, 'oo'),
                    ('Subgrade', crust_thk['subgrade']/1000.0, 'saddlebrown', 0.3, 'xx')
                ]
                
                for name, thk, col, alp, htc in layers:
                    if thk > 0:
                        next_pts = shift_profile_down(curr_pts, thk, crust_slope)
                        poly_pts = curr_pts + next_pts[::-1]
                        poly_x = [p[0] for p in poly_pts]
                        poly_y = [p[1] for p in poly_pts]
                        ax.fill(poly_x, poly_y, color=col, alpha=alp, hatch=htc, edgecolor='black', linewidth=0.5)
                        
                        curr_pts = next_pts
                        patch = mpatches.Patch(facecolor=col, alpha=alp, hatch=htc, edgecolor='black', label=f"{name} Layer ({thk*1000:g}mm)")
                        layers_legend_handles.append(patch)

            try:
                ogl_y_center = float(get_elev(ogl_line, 0))
                ax.vlines(x=0, ymin=ogl_y_center, ymax=center_frl, color='red', linestyle=':')
            except:
                pass
            
            cut_area, fill_area = 0.0, 0.0
            try:
                datum_y = min([y for x, y in ogl_points] + [y for x, y in prop_pts]) - 10
                prop_poly = Polygon(prop_pts + [(prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                ogl_poly = Polygon([prop_pts[0]] + [(x, y) for x, y in ogl_points if prop_pts[0][0] < x < prop_pts[-1][0]] + [prop_pts[-1], (prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                cut_area = ogl_poly.difference(prop_poly).area
                fill_area = prop_poly.difference(ogl_poly).area
                
                qty_text = f"Top Width = {frl_points[-1][0] - frl_points[0][0]:.2f} m\nEarthwork Cut = {cut_area:.3f} sq.m\nEarthwork Fill = {fill_area:.3f} sq.m"
                ax.text(0.02, 0.98, qty_text, transform=ax.transAxes, fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
            except:
                pass

            sorted_x = sorted(list(set([round(x, 3) for x in prop_x] + [round(x, 3) for x in frl_x] + [round(x, 3) for x in plot_ogl_x])))
            
            full_top_pts = calculate_toe_points(ogl_line, frl_points[0][0], frl_points[0][1], l_slope, True, max_l_toe) + \
                           frl_points + \
                           calculate_toe_points(ogl_line, frl_points[-1][0], frl_points[-1][1], r_slope, False, max_r_toe)
            full_top_line = LineString(full_top_pts)
            
            table_elevs = [get_elev(full_top_line, x) for x in sorted_x]
            hatch_elevs = [get_elev(prop_line, x) for x in sorted_x]
            
        else:
            sorted_x = sorted(list(set([round(x, 3) for x in plot_ogl_x])))
            table_elevs = ["-" for _ in sorted_x]
            hatch_elevs = ["-" for _ in sorted_x]
            
        cell_text = [table_elevs, [get_elev(ogl_line, x) for x in sorted_x], [f"{x:.3f}" for x in sorted_x]]
        
        if is_frl_present:
            try:
                nan = float('nan')
                y_p = [float(y) if y != "-" else nan for y in hatch_elevs]
                y_o = [float(y) if y != "-" else nan for y in cell_text[1]]
                
                ax.fill_between(sorted_x, y_o, y_p, where=[p >= o for p, o in zip(y_p, y_o)], interpolate=True, facecolor='maroon', edgecolor='maroon', alpha=0.3, hatch='///', label='EW Fill')
                ax.fill_between(sorted_x, y_o, y_p, where=[p < o for p, o in zip(y_p, y_o)], interpolate=True, facecolor='blue', edgecolor='blue', alpha=0.3, hatch='\\\\\\', label='EW Cut')
            except:
                pass

        ax.set_xticks([])
        
        lbl_1 = "Design Top Elev (m)" if include_crust else "Proposed Elev (m)"
        the_table = ax.table(cellText=cell_text, rowLabels=[lbl_1, "OGL Elev (m)", "Offset (m)"], loc='bottom', bbox=[0, -0.75, 1, 0.75])
        the_table.auto_set_font_size(False)
        the_table.set_fontsize(8)
        for (row, col), cell in the_table.get_celld().items():
            if col >= 0:
                cell.get_text().set_rotation(90)
                
        fig.text(0.30, 0.01, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
        fig.text(0.60, 0.01, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
        fig.text(0.90, 0.01, "________________________\n(Seal & Sign)", ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_title(f"{title_prefix} {current_ch}", pad=15)
        ax.set_ylabel("Elevation (m)")
        ax.grid(True, linestyle=':', alpha=0.7)
        
        handles, labels = ax.get_legend_handles_labels()
        if is_frl_present and include_crust and layers_legend_handles:
            for patch in layers_legend_handles:
                handles.append(patch)
                labels.append(patch.get_label())
        
        ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(-0.14, 1), framealpha=1.0, fontsize=8)
        
        x_span = max(sorted_x) - min(sorted_x) if sorted_x else 20
        ax.set_xlim(min(sorted_x) - x_span * 0.05, max(sorted_x) + x_span * 0.20)
        
        y_min, y_max = ax.get_ylim()
        if not is_frl_present:
            y_min, y_max = min(plot_ogl_y), max(plot_ogl_y)
            if y_min == y_max:
                y_min -= 1
                y_max += 1
        ax.set_ylim(y_min - (y_max - y_min)*0.05, y_max + (y_max - y_min) * 0.55)
        
        return fig

    if view_mode == "Cross Section":
        st.subheader("Cross Section Preview")
        fig_cs = draw_cs(ch_sel)
        if fig_cs:
            st.pyplot(fig_cs)
            buf = io.BytesIO()
            fig_cs.savefig(buf, format="pdf", bbox_inches="tight")
            st.download_button(label=f"🖨️ Download C/S CH:{ch_sel} (PDF)", data=buf.getvalue(), file_name=f"CS_{ch_sel}.pdf", mime="application/pdf")

    elif view_mode == "L-Section":
        st.subheader("L-Section Profile")
        ch_list = []
        for c in chainages:
            try:
                ch_list.append((float(c), c))
            except:
                pass
        ch_list.sort(key=lambda x: x[0])
        chainages_num, ogl_elevs, frl_elevs = [], [], []
        for num, c_str in ch_list:
            df_c = st.session_state.ogl_df[st.session_state.ogl_df['Chainage'] == c_str].copy()
            if not df_c.empty:
                center_row = df_c.loc[df_c['Offset'].astype(float).abs().idxmin()]
                chainages_num.append(num)
                ogl_elevs.append(float(center_row['Elevation']))
                
                f_c = st.session_state.frl_df[st.session_state.frl_df['Chainage'] == c_str] if not st.session_state.frl_df.empty else pd.DataFrame()
                if not f_c.empty:
                    f_pts = sorted(list(zip(f_c['Offset'].tolist(), f_c['Elevation'].tolist())), key=lambda pt: pt[0])
                    frl_elevs.append(get_center_elev(f_pts))
                else:
                    frl_elevs.append(None)
                
        if chainages_num:
            fig_l, ax_l = plt.subplots(figsize=(12, 9.5))
            fig_l.subplots_adjust(left=0.300, bottom=0.55, right=0.95, top=0.82)
            
            if show_branding:
                fig_l.text(0.05, 0.95, "SHIV ANSH INFRA", fontsize=16, fontweight='bold', color='navy')
                fig_l.text(0.05, 0.91, "DGPS Survey & Infra Solutions", fontsize=10, fontstyle='italic', color='dimgray')
            
            fig_l.text(0.65, 0.96, dept_name, fontsize=14, fontweight='bold', ha='center', color='black')
            fig_l.text(0.65, 0.92, work_name, fontsize=11, ha='center', color='dimgray')

            ax_l.plot(chainages_num, ogl_elevs, marker='o', color='green', label='Center OGL')
            
            valid_frls = [f for f in frl_elevs if f is not None]
            if valid_frls:
                frl_plot_x = [c for c, f in zip(chainages_num, frl_elevs) if pd.notnull(f)]
                frl_plot_y = [f for f in frl_elevs if pd.notnull(f)]
                
                if frl_plot_x:
                    ax_l.plot(frl_plot_x, frl_plot_y, marker='s', color='red', label='Proposed FRL')
                
                nan = float('nan')
                f_arr = [f if pd.notnull(f) else nan for f in frl_elevs]
                try:
                    ax_l.fill_between(chainages_num, ogl_elevs, f_arr, where=[(f >= o if pd.notnull(f) else False) for f, o in zip(f_arr, ogl_elevs)], color='maroon', alpha=0.3, label='Fill Area')
                    ax_l.fill_between(chainages_num, ogl_elevs, f_arr, where=[(f < o if pd.notnull(f) else False) for f, o in zip(f_arr, ogl_elevs)], color='blue', alpha=0.3, label='Cut Area')
                except:
                    pass
            
            ax_l.set_xticks([])
            row_frl = [f"{v:.3f}" if v is not None else "-" for v in frl_elevs]
            row_ogl = [f"{v:.3f}" for v in ogl_elevs]
            row_ch = [f"{v:g}" for v in chainages_num]
            
            t_table = ax_l.table(cellText=[row_frl, row_ogl, row_ch], rowLabels=["Proposed FRL (m)", "Center OGL (m)", "Chainage (m)"], loc='bottom', bbox=[0, -0.75, 1, 0.70])
            t_table.auto_set_font_size(False)
            t_table.set_fontsize(8)
            for (row, col), cell in t_table.get_celld().items():
                if col >= 0:
                    cell.get_text().set_rotation(90)
            
            ax_l.set_title("Longitudinal Section (L-Section)", fontweight='bold', pad=15)
            ax_l.set_ylabel("Elevation (m)")
            ax_l.yaxis.set_major_locator(MultipleLocator(0.5))  
            ax_l.tick_params(axis='y', labelsize=8) 
            ax_l.grid(True, linestyle=':', alpha=0.7)
            ax_l.legend(loc="upper right", bbox_to_anchor=(-0.14, 1), framealpha=1.0, fontsize=8)
            
            true_y_min = min(ogl_elevs + (valid_frls if valid_frls else []))
            true_y_max = max(ogl_elevs + (valid_frls if valid_frls else []))
            ax_l.set_ylim(true_y_min - 2, true_y_max + 3) 
            x_span = max(chainages_num) - min(chainages_num) if chainages_num else 100
            ax_l.set_xlim(min(chainages_num) - x_span * 0.05, max(chainages_num) + x_span * 0.25)
            
            st.pyplot(fig_l)
            buf_l = io.BytesIO()
            fig_l.savefig(buf_l, format="pdf", bbox_inches="tight")
            st.download_button(label="🖨 Download L-Section (PDF)", data=buf_l.getvalue(), file_name="L_Section.pdf", mime="application/pdf")

    st.markdown("---")
    st.subheader("📦 Advanced QTY & Export (Pro)")
    
    col_x1, col_x2 = st.columns(2)
    with col_x1:
        if st.button("📦 Generate Batch PDF (ZIP)"):
            with st.spinner("Generating all PDFs... Please wait..."):
                zip_buffer = io.BytesIO()
                with zipfile.ZipFile(zip_buffer, "w") as zf:
                    for c in chainages:
                        f = draw_cs(c)
                        if f:
                            b = io.BytesIO()
                            f.savefig(b, format="pdf", bbox_inches="tight")
                            zf.writestr(f"CS_CH_{c}.pdf", b.getvalue())
                            plt.close(f)
                st.success("Batch Generated!")
                st.download_button(label="⬇ Download All PDFs (ZIP)", data=zip_buffer.getvalue(), file_name="All_Cross_Sections.zip", mime="application/zip")

    with col_x2:
        if st.button("📊 Calculate Advanced QTY Sheet"):
            if st.session_state.frl_df.empty:
                st.warning("⚠️ FRL Data is missing. Quantity calculations require FRL.")
            else:
                with st.spinner("Calculating Trapz Volumes & Crust..."):
                    ch_list = []
                    for c in chainages:
                        try:
                            ch_list.append((float(c), c))
                        except:
                            pass
                    ch_list.sort(key=lambda x: x[0])
                    qty_data = []
                    prev_ch, prev_cut, prev_fill = None, 0.0, 0.0
                    cum_cut, cum_fill = 0.0, 0.0
                    
                    for ch_num, ch_str in ch_list:
                        f_c = st.session_state.frl_df[st.session_state.frl_df['Chainage'] == ch_str]
                        if f_c.empty: continue
                        
                        ch_df = st.session_state.ogl_df[st.session_state.ogl_df['Chainage'] == ch_str].copy()
                        ogl_points = sorted(list(zip(ch_df['Offset'].tolist(), ch_df['Elevation'].tolist())), key=lambda pt: pt[0])
                        ogl_line = LineString([(-500, ogl_points[0][1])] + ogl_points + [(500, ogl_points[-1][1])])
                        frl_points = sorted(list(zip(f_c['Offset'].tolist(), f_c['Elevation'].tolist())), key=lambda pt: pt[0])
                        
                        prop_pts, _ = get_geometry(ogl_line, frl_points)
                        
                        cut_area, fill_area = 0.0, 0.0
                        try:
                            datum_y = min([y for x, y in ogl_points] + [y for x, y in prop_pts]) - 10
                            prop_poly = Polygon(prop_pts + [(prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                            ogl_poly = Polygon([prop_pts[0]] + [(x, y) for x, y in ogl_points if prop_pts[0][0] < x < prop_pts[-1][0]] + [prop_pts[-1], (prop_pts[-1][0], datum_y), (prop_pts[0][0], datum_y)])
                            cut_area = ogl_poly.difference(prop_poly).area
                            fill_area = prop_poly.difference(ogl_poly).area
                        except:
                            pass
                            
                        L = ch_num - prev_ch if prev_ch is not None else 0.0
                        c_vol = (L / 2.0) * (prev_cut + cut_area) if prev_ch is not None else 0.0
                        f_vol = (L / 2.0) * (prev_fill + fill_area) if prev_ch is not None else 0.0
                        cum_cut += c_vol
                        cum_fill += f_vol
                        
                        row_data = {
                            "Chainage": ch_str,
                            "Auto Top Width (m)": round(frl_points[-1][0] - frl_points[0][0], 3),
                            "Length (L)": round(L, 3)
                        }
                        
                        if include_crust:
                            curr_pts = list(frl_points)
                            for key in ['bc', 'dbm', 'wmm', 'gsb', 'subgrade']:
                                thk = crust_thk[key] / 1000.0
                                if thk > 0:
                                    top_width = curr_pts[-1][0] - curr_pts[0][0]
                                    next_pts = shift_profile_down(curr_pts, thk, crust_slope)
                                    bot_width = next_pts[-1][0] - next_pts[0][0]
                                    
                                    layer_area = 0.5 * (top_width + bot_width) * thk
                                    row_data[f"{key.upper()} Vol (cum)"] = round(layer_area * L, 3)
                                    curr_pts = next_pts
                                    
                        row_data.update({
                            "EW Cut Area": round(cut_area, 3), "EW Fill Area": round(fill_area, 3), 
                            "EW Cut Vol": round(c_vol, 3), "EW Fill Vol": round(f_vol, 3), 
                            "Cum EW Cut": round(cum_cut, 3), "Cum EW Fill": round(cum_fill, 3)
                        })
                        
                        qty_data.append(row_data)
                        prev_ch, prev_cut, prev_fill = ch_num, cut_area, fill_area
                        
                    if qty_data:
                        df_qty = pd.DataFrame(qty_data)
                        st.dataframe(df_qty)
                        csv = df_qty.to_csv(index=False).encode('utf-8')
                        st.download_button(label="⬇ Download Advanced QTY Sheet (CSV)", data=csv, file_name="Earthwork_Pavement_Qty_Sheet.csv", mime="text/csv")
else:
    st.info("Please upload OGL CSV from the sidebar to begin.")
