"""napari GUI for the AT2->AT1 pipeline: ``at2at1 gui`` opens it. It is also a napari plugin, so in
a plain napari window it is under Plugins -> AT2->AT1 pipeline. Needs the gui extra
(``pip install -e .[gui]`` in the workstation folder; install_windows.bat does it)."""


def main(results=None) -> int:
    try:
        import napari
    except ImportError as e:
        raise SystemExit(f"the GUI needs napari ({e}). With the at2at1 environment active: "
                         "pip install -e .[gui] in the workstation folder")
    from .widget import TITLE, AT2AT1Widget

    viewer = napari.Viewer(title=TITLE)
    widget = AT2AT1Widget(viewer)
    viewer.window.add_dock_widget(widget, name=TITLE, area="right", add_vertical_stretch=False)
    if results:
        widget.open_results(results)
    napari.run()
    return 0
