# Test report

The repository suite is executed with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover configuration, image decoding, alerts, CSV exports, video sampling, pipeline behavior and Streamlit page loading. The suite was rerun after the eight-page integration.
Actual result: 31 tests passed in 18.21 seconds on the completed implementation branch.
