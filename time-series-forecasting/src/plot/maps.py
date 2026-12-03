from pathlib import Path

import geopandas as gpd
import plotly.express as px


def plot_regions(file_path: Path, title: str, group_by: list[str] | None):
    
    regions = gpd.read_file(file_path, layer="ADM_ADM_1")
    
    if group_by:
        regions = regions[regions["NAME_1"].isin(group_by)].to_crs(epsg=4326)
    
    minx, miny, maxx, maxy = regions.total_bounds
    center = {"lat": (miny + maxy) / 2, "lon": (minx + maxx) / 2}
    
    fig = px.choropleth_map(
        regions,
        geojson=regions.__geo_interface__,
        locations=regions.index,
        color="NAME_1",  
        color_discrete_sequence=px.colors.qualitative.D3,
        hover_name="NAME_1",
        map_style="carto-positron",
        center=center,
        zoom=6.5,
        opacity=0.7

    )
    
    fig.update_layout(title_text=f"<b>{title}</b>", title_x = 0.5, title_xanchor="center")
    fig.update_traces(marker_line_color="black", marker_line_width=0.8)
    fig.update_layout(width=800, height=900, legend_title_text="Region")
    
    return fig