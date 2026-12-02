# TableSense design system

## Visual identity

TableSense draws on restaurant service materials. Ivory reads like a reservation sheet, forest green anchors the navigation, and brass accents highlight the active workspace. Georgia gives the headings and figures an editorial feel. Controls and operational text use Inter when it is available, then Segoe UI and Arial.

| Role | Color |
| --- | --- |
| Sidebar and active navigation | `#153226` and `#284A3B` |
| Primary action and brass accent | `#245842` and `#D6B47D` |
| Workspace and card surfaces | `#F7F3EA` and `#FFFDF8` |
| Primary and secondary text | `#222920` and `#5B6255` |
| Border | `#DED4C3` |
| Available | `#326449` on `#E3EDE1` |
| Occupied | `#8A5B16` on `#F4E6C7` |
| Cleaning required | `#9F4538` on `#F5E3DA` |
| Unknown | `#626960` on `#ECECE4` |

Status names accompany color on the floor, alerts and overlays. Overlay and UI status palettes come from `config.json`. Buttons and inputs remain native Streamlit controls.

## Components

- `headers` carries the mode indicator and the Overview’s generated restaurant photograph in `assets/images/dining-room-hero.webp`.
- `metrics` uses a responsive definition list. `status_cards` presents recent service events and an illustrative arrangement of the tracked tables. The arrangement conveys status and persistent identity.
- `media_viewer` pairs source, prepared or sampled media, and overlays in consistent panels. The image page offers a full-width viewer for review.
- `charts` presents the status distribution as a donut and discrete occupancy changes as a step chart. Research charts display mapped numeric data.
- `empty_states` gives users a next step when a panel has no data.

On desktop, analysis controls sit alongside the media. The floor grid and Streamlit columns reflow on narrower screens. Keep CSS scoped to the app’s presentation classes and known Streamlit elements. Recheck desktop and small viewport layouts when upgrading Streamlit.
