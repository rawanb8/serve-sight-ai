import streamlit as st

from services.session_service import remember, save


def pick(label, options, key, **kwargs):
    return st.selectbox(label, options, key=remember(key, options[0]),
                        on_change=save, args=(key,), **kwargs)


def upload(label, suffixes, key, max_mb):
    def capture():
        file = st.session_state.get(widget)
        st.session_state[key] = (file.name, file.getvalue()) if file else None

    generation = st.session_state.get(key + ":generation", 0)
    widget = f"{key}:{generation}"
    st.file_uploader(label, type=suffixes, key=widget, on_change=capture, max_upload_size=max_mb)
    return st.session_state.get(key)


def clear_upload(key):
    st.session_state.pop(key, None)
    st.session_state[key + ":generation"] = st.session_state.get(key + ":generation", 0) + 1
