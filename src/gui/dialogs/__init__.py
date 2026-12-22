from .roddiertest import RoddierTestDialog

__all__ = ['RoddierTestResultsWindow', 'RoddierTestDialog']


def __getattr__(name):
    if name == 'RoddierTestResultsWindow':
        from .roddiertestresults import RoddierTestResultsWindow
        return RoddierTestResultsWindow
    raise AttributeError(name)
