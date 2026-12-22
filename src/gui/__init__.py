from .main_window import FitsViewer
from .dialogs.roddiertest import RoddierTestDialog

__all__ = ['FitsViewer', 'RoddierTestResultsWindow', 'RoddierTestDialog']


def __getattr__(name):
    if name == 'RoddierTestResultsWindow':
        from .dialogs.roddiertestresults import RoddierTestResultsWindow
        return RoddierTestResultsWindow
    raise AttributeError(name)
