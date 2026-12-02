from datetime import timedelta

import plotly.graph_objects as go
import streamlit as st

from core.contracts import Status


def draw(figure, height, margin):
    figure.update_layout(height=height, margin=margin,
                         font=dict(family="Inter, Segoe UI, Arial", color="#3F493D", size=13),
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         xaxis=dict(gridcolor="#ECE3D4"), yaxis=dict(gridcolor="#ECE3D4"))
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False}, theme=None)


def distribution(settings, counts):
    statuses = [status for status in Status if counts[status]]
    styles = [settings.status(status) for status in statuses]
    values = [counts[status] for status in statuses]
    figure = go.Figure(go.Pie(labels=[style["label"] for style in styles], values=values,
                              hole=.74, sort=False,
                              marker=dict(colors=[style["color"] for style in styles], line=dict(color="#FFFDF8", width=3)),
                              textinfo="none", showlegend=False,
                              hovertemplate="%{label}: %{value}<extra></extra>"))
    figure.add_annotation(x=.5, y=.5, text=f"<b>{sum(values)}</b><br>tables", showarrow=False)
    draw(figure, 128, dict(l=0, r=0, t=2, b=2))


def occupancy(points):
    figure = go.Figure(go.Scatter(x=[when for when, _ in points],
                                  y=[rate for _, rate in points],
                                  mode="lines+markers",
                                  line=dict(color="#326449", shape="hv", width=3),
                                  marker=dict(size=7, line=dict(color="#FFFDF8", width=1)),
                                  fill="tozeroy", fillcolor="rgba(50,100,73,0.08)",
                                  hovertemplate="%{x|%H:%M:%S} UTC · %{y:.0%}<extra></extra>"))
    figure.update_yaxes(tickformat=".0%", range=[0, 1], dtick=.25)
    start, end = points[0][0], points[-1][0]
    edge = max((end - start) * .035, timedelta(seconds=1))
    figure.update_xaxes(title="Time (UTC)", nticks=6, tickformat="%H:%M", range=[start - edge, end + edge])
    draw(figure, 192, dict(l=45, r=16, t=12, b=42))


def artifact_chart(data, x, y):
    figure = go.Figure(go.Bar(x=data[x], y=data[y], marker_color="#326449"))
    figure.update_xaxes(title=x)
    figure.update_yaxes(title=y)
    draw(figure, 290, dict(l=58, r=16, t=12, b=58))
